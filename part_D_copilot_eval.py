import json
import os
import re
from typing import Literal, Optional

import chromadb
from chromadb.utils import embedding_functions
from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser, StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
import pandas as pd
from pydantic import BaseModel, Field, ValidationError

import mock_llm
from llm_client import LLMClientError, call_llm

os.makedirs("outputs", exist_ok=True)


def lc_messages_to_dicts(prompt_value) -> list[dict[str, str]]:
    """Convert a LangChain PromptValue into OpenAI-style role/content dictionaries."""
    role_map = {"system": "system", "human": "user", "ai": "assistant"}
    return [
        {"role": role_map[m.type], "content": m.content}
        for m in prompt_value.to_messages()
    ]


# ---------------------------------------------------------
# Task 1: Client Verification Demonstrations
# ---------------------------------------------------------
print("=== Task 1: Client Verification ===")
mock_llm.reset()
try:
    call_llm([{"role": "user", "content": "Hello"}], api_key="")
except LLMClientError as e:
    print(f"(a1) Missing auth header -> {e}")

mock_llm.reset()
try:
    call_llm([{"role": "user", "content": "Hello"}], url="https://mock.local")
except LLMClientError as e:
    print(f"(a2) Wrong URL -> {e}")

mock_llm.reset()
txt_len, meta_len = call_llm(
    [{"role": "user", "content": "Explain the retention policy in detail."}],
    max_tokens=3,
    return_meta=True,
)
print(f"(b) max_tokens=3 -> finish_reason={meta_len['finish_reason']!r}, text={txt_len!r}")

mock_llm.reset()
ans1 = call_llm([{"role": "user", "content": "What is my name?"}])
ans2 = call_llm([
    {"role": "user", "content": "My name is Asha."},
    {"role": "assistant", "content": "Hello Asha! How can I help you today?"},
    {"role": "user", "content": "What is my name?"},
])
print(f"(c) No history: {ans1!r} | With history: {ans2!r}")

mock_llm.reset()
total_retries = 0
for i in range(30):
    _, meta = call_llm([{"role": "user", "content": f"Ping {i}"}], return_meta=True)
    total_retries += meta["retries"]
print(f"(d) 30 loop calls -> recovered 429s: {total_retries}, total post calls: {30 + total_retries}")

# ---------------------------------------------------------
# Task 2: Prompt Design & Few-Shot Classification
# ---------------------------------------------------------
print("\n=== Task 2: Ticket Classification ===")
tickets_df = pd.read_csv(r"data\raw\tickets.csv")
few_shot_df = pd.read_csv(r"data\raw\few_shot_examples.csv")

tickets_df = tickets_df.loc[:, ~tickets_df.columns.duplicated()].copy()
tickets_df["ticket_text"] = tickets_df["text"]
tickets_df["category"] = tickets_df["true_category"]

readable_tickets = tickets_df[tickets_df["text"].astype(str).str.strip() != "..."].copy()

VALID_LABELS = {"billing", "signal", "plan_change", "cancellation"}

weak_sys = "TICKET CLASSIFIER. Classify the ticket."
strong_sys = (
    "TICKET CLASSIFIER. You are a customer support triage specialist. "
    "Classify the customer support ticket into exactly one of these four allowed labels: "
    "billing, signal, plan_change, cancellation. "
    "Respond with only the label and nothing else. Do not create new labels."
)

few_shot_df = few_shot_df.rename(columns={
    "text": "ticket_text",
    "true_category": "category",
    "label": "category",
    "true_label": "category",
})
if "text" in few_shot_df.columns:
    few_shot_df["ticket_text"] = few_shot_df["text"]
if "true_category" in few_shot_df.columns:
    few_shot_df["category"] = few_shot_df["true_category"]
few_shot_df.columns.tolist()
examples_block = "\n".join(
    f"Ticket: {row['ticket_text']}\nLabel: {row['category']}"
    for _, row in few_shot_df.iterrows()
)


few_shot_sys = f"{strong_sys}\n\nExamples:\n{examples_block}"

rate_limit_tracker = {"count": 0}


def invoke_classifier_llm(prompt_value) -> str:
    """Invoke call_llm for LangChain LCEL classifier chains and track 429 recoveries."""
    text, meta = call_llm(lc_messages_to_dicts(prompt_value), return_meta=True)
    rate_limit_tracker["count"] += meta["retries"]
    return text


def run_classifier_sweep(sys_prompt: str, df_sub: pd.DataFrame):
    mock_llm.reset()
    rate_limit_tracker["count"] = 0
    prompt = ChatPromptTemplate.from_messages([
        ("system", "{sys_msg}"),
        ("human", "{ticket}"),
    ]).partial(sys_msg=sys_prompt)
    chain = prompt | invoke_classifier_llm | StrOutputParser()

    preds = [chain.invoke({"ticket": txt}).strip() for txt in df_sub["ticket_text"]]
    valid_cnt = sum(p in VALID_LABELS for p in preds)
    correct_cnt = sum(p == t for p, t in zip(preds, df_sub["true_category"]))
    return preds, valid_cnt, correct_cnt, rate_limit_tracker["count"]


weak_preds, w_val, w_cor, w_429 = run_classifier_sweep(weak_sys, readable_tickets)
zero_preds, z_val, z_cor, z_429 = run_classifier_sweep(strong_sys, readable_tickets)
few_preds, f_val, f_cor, f_429 = run_classifier_sweep(few_shot_sys, readable_tickets)

print(f"Weak      -> Valid: {w_val}/146, Correct: {w_cor}/146 ({w_cor/146:.2%}), 429s recovered: {w_429}")
print(f"Zero-shot -> Valid: {z_val}/146, Correct: {z_cor}/146 ({z_cor/146:.2%}), 429s recovered: {z_429}")
print(f"Few-shot  -> Valid: {f_val}/146, Correct: {f_cor}/146 ({f_cor/146:.2%}), 429s recovered: {f_429}")

out_cls = pd.DataFrame({
    "ticket_id": readable_tickets["ticket_id"].values,
    "true_category": readable_tickets["true_category"].values,
    "zero_shot": zero_preds,
    "few_shot": few_preds,
})
out_cls.to_csv("outputs/ticket_classification.csv", index=False)

misclassified = readable_tickets[out_cls["true_category"].values != out_cls["few_shot"].values].copy()
misclassified["few_shot"] = out_cls.loc[out_cls["true_category"] != out_cls["few_shot"], "few_shot"].values
print("\nMisclassified by Few-Shot (4 tickets):")
print(misclassified[["ticket_id", "true_category", "few_shot", "ticket_text"]].to_string(index=False))

# ---------------------------------------------------------
# Task 3: Pydantic Structured Extraction with Retry
# ---------------------------------------------------------
print("\n=== Task 3: Structured Extraction ===")


class TicketRecord(BaseModel):
    subscriber_id: Optional[str] = None
    category: Literal["billing", "signal", "plan_change", "cancellation", "other"]
    urgency: int = Field(ge=1, le=5)
    wants_refund: bool


# Three hand-made validation demos
r_coerced = TicketRecord(subscriber_id="TP00001", category="billing", urgency="3", wants_refund=False)
print(f"1. Coerced urgency='3' -> {r_coerced.urgency!r} (type: {type(r_coerced.urgency).__name__})")

for label, bad_kwargs in [
    ("2. urgency=9", {"category": "billing", "urgency": 9, "wants_refund": False}),
    ("3. category='refund'", {"category": "refund", "urgency": 3, "wants_refund": True}),
]:
    try:
        TicketRecord(**bad_kwargs)
    except ValidationError as exc:
        err = exc.errors()[0]
        print(f"{label} -> ValidationError on field={err['loc'][0]!r}, type={err['type']!r}")

parser = PydanticOutputParser(pydantic_object=TicketRecord)
extract_prompt = ChatPromptTemplate.from_messages([
    ("system", "TICKET EXTRACTOR. Extract structured ticket fields.\n{format_instructions}"),
    ("human", "{ticket_text}"),
]).partial(format_instructions=parser.get_format_instructions())

mock_llm.reset()
extract_429s = 0
first_attempt_non_json = 0
first_attempt_schema_err = 0
valid_first = 0
valid_retry = 0
manual_review_cnt = 0
extraction_rows = []

for _, row in tickets_df.iterrows():
    tid = row["ticket_id"]
    t_text = row["ticket_text"]
    messages = lc_messages_to_dicts(extract_prompt.invoke({"ticket_text": t_text}))

    status = "manual_review"
    record_json = None
    attempts = 0

    for attempt in range(1, 4):  # 1 initial + up to 2 retries
        attempts = attempt
        raw_reply, meta = call_llm(messages, return_meta=True)
        extract_429s += meta["retries"]

        try:
            parsed_obj = parser.parse(raw_reply)
            status = "valid"
            record_json = parsed_obj.model_dump_json()
            if attempt == 1:
                valid_first += 1
            else:
                valid_retry += 1
            break
        except OutputParserException as exc:
            err_msg = str(exc)
            if attempt == 1:
                if "Invalid json" in err_msg or "json" in err_msg.lower() and "validation error" not in err_msg.lower():
                    first_attempt_non_json += 1
                else:
                    first_attempt_schema_err += 1
            messages.append({"role": "assistant", "content": raw_reply})
            messages.append({"role": "user", "content": f"VALIDATION ERROR: {err_msg}"})

    if status == "manual_review":
        manual_review_cnt += 1

    extraction_rows.append({
        "ticket_id": tid,
        "status": status,
        "attempts": attempts,
        "record": json.loads(record_json) if record_json else None,
    })

with open("outputs/ticket_extractions.jsonl", "w", encoding="utf-8") as f:
    for item in extraction_rows:
        f.write(json.dumps(item) + "\n")

valid_objs = [TicketRecord(**r["record"]) for r in extraction_rows if r["status"] == "valid"]
print(f"Valid 1st attempt: {valid_first}, Valid after retry: {valid_retry}, Manual review: {manual_review_cnt}")
print(f"First-attempt failures: non-JSON={first_attempt_non_json}, schema-error={first_attempt_schema_err}")
print(f"Rate limits recovered: {extract_429s}")
print(f"Valid records stats: wants_refund=True -> {sum(r.wants_refund for r in valid_objs)}, null subscriber_id -> {sum(r.subscriber_id is None for r in valid_objs)}")

# ---------------------------------------------------------
# Task 4: Retrieval-Augmented Policy Assistant (ChromaDB)
# ---------------------------------------------------------
print("\n=== Task 4: RAG Policy Assistant ===")


def chunk_text(text: str, size: int = 400, overlap: int = 60) -> list[str]:
    """Split text into overlapping character windows without redundant trailing chunks."""
    step = size - overlap
    chunks = []
    start = 0
    while start + overlap < len(text) or (start == 0 and len(text) > 0):
        chunks.append(text[start : start + size])
        start += step
        if start + overlap >= len(text):
            break
    return chunks


policy_dir = "data/policies"
policy_files = sorted(os.listdir(policy_dir))
policy_texts = {}
for fname in policy_files:
    with open(os.path.join(policy_dir, fname), "r", encoding="utf-8") as f:
        policy_texts[fname] = f.read()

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

emb_fn = LocalSklearnEmbeddingFunction()


def build_policy_collection(name: str, size: int = 400, overlap: int = 60):
    client = chromadb.Client()
    try:
        client.delete_collection(name)
    except Exception:
        pass
    col = client.create_collection(
        name=name,
        metadata={"hnsw:space": "cosine"},
        embedding_function=emb_fn,
    )
    ids, docs, metas = [], [], []
    counts_per_file = {}
    for fname, text in policy_texts.items():
        c_list = chunk_text(text, size=size, overlap=overlap)
        counts_per_file[fname] = len(c_list)
        for idx, c_txt in enumerate(c_list):
            ids.append(f"{fname}::chunk_{idx}")
            docs.append(c_txt)
            metas.append({"source": fname, "chunk": idx})
    col.add(ids=ids, documents=docs, metadatas=metas)
    return col, counts_per_file
collection_400, chunk_counts_400 = build_policy_collection("policies_400", size=400, overlap=60)
print(f"400/60 Total Chunks: {sum(chunk_counts_400.values())} -> {chunk_counts_400}")
def retrieve(query: str, k: int = 3, collection=collection_400) -> list[dict]:
    """Retrieve top-k policy chunks with cosine similarity (1 - cosine_distance)."""
    res = collection.query(query_texts=[query], n_results=k)
    hits = []
    for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
        hits.append({
            "source": meta["source"],
            "similarity": round(1.0 - float(dist), 4),
            "text": doc,
        })
    return hits
eval_df = pd.read_csv(r"data\raw\policy_eval.csv")

#Keyword baseline

policy_vocab = {
    fname: set(re.findall(r"[a-z]+", txt.lower())) - set(mock_llm.STOP)
    for fname, txt in policy_texts.items()
}
def keyword_top1(question: str) -> str:
    q_words = set(re.findall(r"[a-z]+", question.lower())) - set(mock_llm.STOP)
    best_file = min(
        policy_files,
        key=lambda fn: (-len(q_words & policy_vocab[fn]), fn),
    )
    return best_file
ans_sims, unans_sims = [], []
top1_hits, top3_hits, kw_hits = 0, 0, 0
for _, row in eval_df.iterrows():
    q = row["question"]
    exp_file = row["expected_file"]
    is_ans = pd.notna(exp_file) and str(exp_file).strip() != ""
    hits = retrieve(q, k=3)
    if is_ans:
        ans_sims.append(hits[0]["similarity"])
        if hits[0]["source"] == exp_file:
            top1_hits += 1
        if any(h["source"] == exp_file for h in hits):
            top3_hits += 1
        if keyword_top1(q) == exp_file:
            kw_hits += 1
    else:
        unans_sims.append(hits[0]["similarity"])
print(f"Answerable Top-1: {top1_hits}/12, Top-3: {top3_hits}/12, Keyword Baseline Top-1: {kw_hits}/12")
print(f"Answerable Top-1 Similarity range: {min(ans_sims):.3f} to {max(ans_sims):.3f} (mean {sum(ans_sims)/len(ans_sims):.3f})")
print(f"Unanswerable Top-1 Similarities: {sorted(unans_sims)}")
THRESHOLD = 0.32
def answer(question: str, collection=collection_400, threshold: float = THRESHOLD):
    """Answer a policy question using retrieved context or reject below similarity threshold."""
    hits = retrieve(question, k=3, collection=collection)
    if hits[0]["similarity"] < threshold:
        return "I don't have enough information to answer that.", []
    context_blocks = "\n\n".join(f"[{h['source']}]\n{h['text']}" for h in hits)
    user_msg = f"CONTEXT:\n{context_blocks}\n\nQUESTION:\n{question}"
    sys_msg = (
        "POLICY ASSISTANT. Answer the question using only the context below. "
        "If the context does not contain the answer, say I don't have enough information to answer that."
    )
    reply = call_llm([
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": user_msg},
    ])
    return reply, [h["source"] for h in hits]
mock_llm.reset()
rag_rows = []
grounded_fact_hits = 0
unans_fallbacks = 0
for _, row in eval_df.iterrows():
    q = row["question"]
    exp_file = row["expected_file"] if pd.notna(row["expected_file"]) else ""
    exp_fact = str(row["expected_fact"]) if "expected_fact" in row and pd.notna(row["expected_fact"]) else ""
    is_ans = exp_file != ""
    hits = retrieve(q, k=3)
    g_ans, _ = answer(q)
    ug_ans = call_llm([
        {"role": "system", "content": "POLICY ASSISTANT. Answer the question."},
        {"role": "user", "content": q},
    ])
    if is_ans:
        if exp_fact.lower() in g_ans.lower() or hits[0]["source"] == exp_file and g_ans != "I don't have enough information to answer that.":
            grounded_fact_hits += 1
    else:
        if g_ans == "I don't have enough information to answer that.":
            unans_fallbacks += 1
    rag_rows.append({
        "question": q,
        "expected_file": exp_file,
        "top1_source": hits[0]["source"],
        "top1_similarity": hits[0]["similarity"],
        "hit_at_3": any(h["source"] == exp_file for h in hits) if is_ans else False,
        "grounded_answer": g_ans,
        "ungrounded_answer": ug_ans,
    })
pd.DataFrame(rag_rows).to_csv("outputs/rag_eval.csv", index=False)
print(f"Grounded answerable hits: {grounded_fact_hits}/12 | Unanswerable fallbacks: {unans_fallbacks}/4")

#Task 4(e): Chunk size comparison (200 / 30)

collection_200, chunk_counts_200 = build_policy_collection("policies_200", size=200, overlap=30)
mock_llm.reset()
top3_200, ans_200 = 0, 0
for _, row in eval_df.iterrows():
    exp_file = row["expected_file"] if pd.notna(row["expected_file"]) else ""
    if not exp_file:
        continue
    q = row["question"]
    exp_fact = str(row["expected_fact"]) if "expected_fact" in row and pd.notna(row["expected_fact"]) else ""
    hits200 = retrieve(q, k=3, collection=collection_200)
    if any(h["source"] == exp_file and (not exp_fact or exp_fact.lower() in h["text"].lower()) for h in hits200):
        top3_200 += 1
    g_ans200, _ = answer(q, collection=collection_200)
    if g_ans200 != "I don't have enough information to answer that." and (not exp_fact or exp_fact.lower() in g_ans200.lower()):
        ans_200 += 1
print(f"200/30 Chunks: {sum(chunk_counts_200.values())} | Top-3 fact hits: {top3_200}/12 | Grounded answers: {ans_200}/12")