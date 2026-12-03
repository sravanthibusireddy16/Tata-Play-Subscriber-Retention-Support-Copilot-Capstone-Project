import json
import os
import sqlite3
from typing import Literal

import chromadb
from chromadb.utils import embedding_functions
import joblib
from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser
import numpy as np
import pandas as pd
from pydantic import BaseModel

import mock_llm
from features import build_subscriber_features
from llm_client import call_llm
from part_D_copilot_eval import chunk_text

VALID_POLICY_FILES = set(os.listdir(r"data\policies"))

# Load persisted model, segments, priority list, and policy vector store once
CHURN_MODEL = joblib.load(r"outputs\churn_model.joblib")
SEGMENTS_DF = pd.read_csv(r"outputs\segments.csv")
PRIORITY_DF = pd.read_csv(r"outputs\retention_priority.csv")

from chromadb.api.types import EmbeddingFunction, Documents, Embeddings
from sklearn.feature_extraction.text import HashingVectorizer

class LocalSklearnEmbeddingFunction(EmbeddingFunction):
    def __init__(self):
        self.vectorizer = HashingVectorizer(
            n_features=384,
            ngram_range=(1, 2),
            norm="l2",
            alternate_sign=False
        )

    def __call__(self, input: Documents) -> Embeddings:
        return self.vectorizer.transform(input).toarray().tolist()

EMB_FN = LocalSklearnEmbeddingFunction()

CHROMA_CLIENT = chromadb.Client()
try:
    CHROMA_CLIENT.delete_collection("copilot_policies")
except Exception:
    pass
POLICY_COL = CHROMA_CLIENT.create_collection(
    name="copilot_policies",
    metadata={"hnsw:space": "cosine"},
    embedding_function=EMB_FN,
)

ids, docs, metas = [], [], []
for fname in sorted(VALID_POLICY_FILES):
    with open(os.path.join(r"data\policies", fname), "r", encoding="utf-8") as f:
        for idx, c_txt in enumerate(chunk_text(f.read(), size=400, overlap=60)):
            ids.append(f"{fname}::{idx}")
            docs.append(c_txt)
            metas.append({"source": fname, "chunk": idx})
POLICY_COL.add(ids=ids, documents=docs, metadatas=metas)

NUM_FEATURES = [
    "tenure_months",
    "age",
    "add_on_count",
    "monthly_recharge_inr",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
    "n_success_6m",
    "n_failed_6m",
    "recency_days",
]

CAT_FEATURES = ["city", "plan_id", "payment_mode", "auto_renew"]


class RetentionBrief(BaseModel):
    subscriber_id: str
    risk_band: Literal["High", "Medium", "Low"]
    recommended_action: str
    policy_source: str


def build_brief(subscriber_id: str) -> dict:
    """Query SQLite, verify churn score, retrieve policy context, and generate a validated retention brief."""
    conn = sqlite3.connect(r"data\db\tataplay.db")
    try:
        # (i) Read tenure_months and n_failed_6m via SQL, plus subscriber & recharge rows for feature builder
        sql_summary = pd.read_sql_query(
            """
            SELECT s.tenure_months,
                   COALESCE(SUM(CASE WHEN r.status = 'failed' AND r.recharge_date <= '2026-03-31' THEN 1 ELSE 0 END), 0) AS n_failed_6m
            FROM subscribers s
            LEFT JOIN recharges r ON s.subscriber_id = r.subscriber_id
            WHERE s.subscriber_id = ?
            GROUP BY s.subscriber_id
            """,
            conn,
            params=(subscriber_id,),
        )
        sub_row = pd.read_sql_query(
            "SELECT * FROM subscribers WHERE subscriber_id = ?",
            conn,
            params=(subscriber_id,),
        )
        rech_rows = pd.read_sql_query(
            "SELECT * FROM recharges WHERE subscriber_id = ?",
            conn,
            params=(subscriber_id,),
        )
    finally:
        conn.close()

    tenure_months = int(sql_summary.loc[0, "tenure_months"])
    n_failed = int(sql_summary.loc[0, "n_failed_6m"])

    # Convert SQLite Python None to np.nan before passing into the sklearn pipeline
    feat_df = build_subscriber_features(sub_row, rech_rows).replace({None: np.nan})
    X_sub = feat_df[NUM_FEATURES + CAT_FEATURES]

    # (ii) Re-score and verify agreement with Part B test_scores/priority list
    rescored_prob = float(CHURN_MODEL.predict_proba(X_sub)[:, 1][0])
    stored_prob = float(
        PRIORITY_DF.loc[PRIORITY_DF["subscriber_id"] == subscriber_id, "churn_probability"].iloc[0]
    )
    assert round(rescored_prob, 4) == round(stored_prob, 4), (
        f"Score mismatch for {subscriber_id}: {rescored_prob:.6f} vs {stored_prob:.6f}"
    )

    if stored_prob >= 0.40:
        risk_band = "High"
    elif stored_prob >= 0.20:
        risk_band = "Medium"
    else:
        risk_band = "Low"

    # (iii) Read segment name from Part C segments.csv
    segment_name = str(
        SEGMENTS_DF.loc[SEGMENTS_DF["subscriber_id"] == subscriber_id, "segment_name"].iloc[0]
    )

    # (iv) Retrieve top 3 policy chunks
    query = (
        f"retention offer for a {risk_band} risk subscriber with "
        f"{tenure_months} months tenure and {n_failed} failed recharges"
    )
    res = POLICY_COL.query(query_texts=[query], n_results=3)
    policy_blocks = "\n\n".join(
        f"[{meta['source']}]\n{doc}"
        for doc, meta in zip(res["documents"][0], res["metadatas"][0])
    )

    # (v) Construct prompt and validate JSON with retry + consistency checks
    parser = PydanticOutputParser(pydantic_object=RetentionBrief)
    sys_msg = (
        "RETENTION BRIEF. Reply with one JSON object only and use only the policy context.\n"
        f"{parser.get_format_instructions()}"
    )
    user_msg = (
        f"FACTS:\n"
        f"subscriber_id: {subscriber_id}\n"
        f"risk_band: {risk_band}\n"
        f"tenure_months: {tenure_months}\n"
        f"failed_recharges_6m: {n_failed}\n"
        f"segment: {segment_name}\n\n"
        f"POLICY CONTEXT:\n{policy_blocks}"
    )

    messages = [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": user_msg},
    ]

    brief_obj = None
    for attempt in range(1, 4):
        raw = call_llm(messages)
        try:
            candidate = parser.parse(raw)
            if candidate.subscriber_id != subscriber_id:
                raise OutputParserException(
                    f"subscriber_id mismatch: expected {subscriber_id}, got {candidate.subscriber_id}"
                )
            if candidate.risk_band != risk_band:
                raise OutputParserException(
                    f"risk_band mismatch: expected {risk_band}, got {candidate.risk_band}"
                )
            if candidate.policy_source not in VALID_POLICY_FILES:
                raise OutputParserException(
                    f"Invalid policy_source: {candidate.policy_source}"
                )
            brief_obj = candidate
            break
        except OutputParserException as exc:
            messages.append({"role": "assistant", "content": raw})
            messages.append({"role": "user", "content": f"VALIDATION ERROR: {exc}"})

    if brief_obj is None:
        raise RuntimeError(f"Failed to generate valid RetentionBrief for {subscriber_id}")

    return {
        "facts": {
            "subscriber_id": subscriber_id,
            "churn_probability": round(stored_prob, 4),
            "risk_band": risk_band,
            "tenure_months": tenure_months,
            "failed_recharges_6m": n_failed,
            "segment": segment_name,
        },
        "brief": brief_obj.model_dump(),
    }


if __name__ == "__main__":
    mock_llm.reset()
    results = [build_brief(sid) for sid in PRIORITY_DF["subscriber_id"]]

    with open("outputs/retention_briefs.jsonl", "w", encoding="utf-8") as f:
        for row in results:
            f.write(json.dumps(row) + "\n")

    print(f"Generated {len(results)} validated retention briefs -> outputs/retention_briefs.jsonl")
    bands = pd.Series([r["brief"]["risk_band"] for r in results]).value_counts()
    actions = pd.Series([r["brief"]["recommended_action"] for r in results]).value_counts()
    print("\nCounts per risk_band:\n", bands.to_string())
    print("\nCounts per recommended_action:\n", actions.to_string())