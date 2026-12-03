## Part A — Data Foundation: Audit, Clean, Store, Query

### 1. Cleaning Rules & Change Counts

#### `subscribers.csv` (`data\raw\subscribers.csv`)
1. **Exact deduplication:** Dropped **15** exact duplicate rows (`2,415` $\rightarrow$ `2,400` rows).
2. **City standardisation:** Trimmed whitespace, ignored case, and mapped variant spellings (`Bangalore` $\rightarrow$ `Bengaluru`, `Bombay` $\rightarrow$ `Mumbai`, `Madras` $\rightarrow$ `Chennai`, `Calcutta` $\rightarrow$ `Kolkata`, `New Delhi` $\rightarrow$ `Delhi`, `Hyd` $\rightarrow$ `Hyderabad`) into **7** canonical cities.
   * Final distribution: **Mumbai (524)**, **Delhi (436)**, **Chennai (391)**, **Bengaluru (386)**, **Hyderabad (262)**, **Pune (245)**, **Kolkata (156)**.
3. **`auto_renew` standardisation:** Trimmed whitespace and mapped all case/boolean variants (`yes/y/1/true`, `no/n/0/false`) to `Yes` or `No`.
   * Final distribution: **No (1,355)**, **Yes (1,045)**.
4. **Impossible `age` values:** Replaced **6** out-of-range age values outside `[10, 100]` with `NaN`.
5. **No missing-value imputation in Part A:** **104** missing `age` values (`99` originally blank + `6` invalid minus `1` duplicate) and **114** missing `payment_mode` values (`116` originally blank minus `2` duplicates) were intentionally left as `NaN`. Imputation is deferred to the Part B modeling pipeline *after* the train/test split so that test-set statistics cannot leak into training features.
   * Churned subscribers: **514** (**21.42%**).

#### `recharges.csv` (`data\raw\recharges.csv`)
1. **Exact deduplication:** Dropped **60** exact duplicate rows (`13,055` $\rightarrow$ `12,995` rows).
2. **Referential integrity (orphan removal):** Removed **10** rows whose `subscriber_id` does not exist in `subscribers.csv` (`12,995` $\rightarrow$ `12,985` rows).
3. **`status` standardisation:** Trimmed whitespace and converted `status` to lowercase.
   * Final distribution: **success (11,442)**, **failed (1,422)**, **pending (121)**.
4. **`amount_inr` parsing and rebuild:** Converted `amount_inr` to numeric; **364** non-numeric text entries (such as `"INR 498"`) were rebuilt using that subscriber's `monthly_recharge_inr` from `subscribers.csv`.
   * Total successful recharge amount: **INR 6,457,573**.
5. **Date parsing:** Parsed `recharge_date` into standard ISO calendar dates (`YYYY-MM-DD`) across all `12,985` rows.

#### `plans.csv` (`data\raw\plans.csv`)
* Copied unchanged from `data\plans.csv`.

---

### 2. SQL Query Results (`data\sql\queries.sql` on `data\db\tataplay.db`)

#### Q1 — Revenue by Plan (Successful Recharges Only)

| `plan_name` | Total Revenue (`SUM`) | Avg Recharge (`AVG`) | Distinct Subscribers |
| :--- | ---: | ---: | ---: |
| **Premium** | 1,471,199 | 860.35 | 339 |
| **Standard** | 1,323,622 | 492.60 | 559 |
| **Standard HD** | 1,283,471 | 645.61 | 407 |
| **Premium Plus** | 1,262,398 | 1,075.30 | 228 |
| **Basic** | 782,554 | 326.61 | 493 |
| **Basic Lite** | 334,329 | 224.83 | 298 |

*Confirmed via `pandas` `groupby("plan_name")` on `Premium`: `SUM = 1,471,199`, `AVG = 860.35`, `COUNT(DISTINCT subscriber_id) = 339`.*

#### Q2 — Subscribers Who Never Successfully Recharged
* **Result:** **76** subscribers have zero successful recharges, of whom **68** have `tenure_months = 0`.
* **Why an `INNER JOIN` would hide them:** An `INNER JOIN` between `subscribers` and successful `recharges` only returns rows where a matching `subscriber_id` exists in both tables. Because these 76 subscribers have no matching successful recharge rows, an `INNER JOIN` would silently drop them from the output instead of preserving them with `NULL` recharge columns.

#### Q3 — Ranking Within a City (Successful Recharges Only)
* **Subscribers with `RANK() = 1` per city:**
  * **Bengaluru:** 10 | **Chennai:** 10 | **Delhi:** 5 | **Hyderabad:** 5 | **Kolkata:** 2 | **Mumbai:** 6 | **Pune:** 4 *(while `ROW_NUMBER() = 1` is always **1** per city)*.
* **Kolkata first four rows:**

  | `subscriber_id` | `city` | `total` | `RANK()` | `DENSE_RANK()` | `ROW_NUMBER()` |
  | :--- | :--- | ---: | ---: | ---: | ---: |
  | `TP00074` | Kolkata | 6,876 | 1 | 1 | 1 |
  | `TP00917` | Kolkata | 6,876 | 1 | 1 | 2 |
  | `TP00143` | Kolkata | 6,582 | 3 | 2 | 3 |
  | `TP01355` | Kolkata | 6,582 | 3 | 2 | 4 |
* **Which function to use for "the top spender per city":** Use `RANK()` (or `DENSE_RANK()`, which behaves identically for rank 1) filtered to `= 1`, because when multiple subscribers tie for the highest spend in a city (such as `TP00074` and `TP00917` in Kolkata), `ROW_NUMBER()` arbitrarily drops tied co-leaders by assigning only one row `1`, whereas `DENSE_RANK()` only differs from `RANK()` on subsequent ranks after a tie.

#### Q4 — Running Total for Subscriber `TP00010`
* **Result:** **5** successful recharge rows, with the cumulative `running_total` ending at **2,490**.


**Part B**

Tasks:
Task-1

Frame the problem:
1. What decision does the prediction drive?	
Whether to proactively send a targeted retention offer (discount/incentive) to a subscriber prior to April 2026 to prevent cancellation.
2. Who acts and what do they do differently?	
The Retention Desk acts; instead of waiting for passive churn or offering blanket discounts to everyone, agents focus outreach and retention deals specifically on subscribers flagged as high-risk.
3. What is the exact target column?	
The binary churn indicator column in subscribers.csv representing April 2026 cancellation (churned, where 1 = cancels in April 2026, 0 = stays).
4. Is the target a number, a category, or absent?	
Category (binary classification: 1 for Churn vs. 0 for Stay).
5. What does a wrong prediction cost?	
False Negative (Missing a churner): INR 1,200 in lost revenue.
False Positive (Needless offer to a stayer): INR 300 in unnecessary incentive spend.

• Class Balance: 514 churners out of 2,400 subscribers (21.42%), with 1,886 non-churners (78.58%). Because the target is moderately imbalanced, raw accuracy is misleading and evaluation must focus on churn-class F1, recall, and asymmetric business cost.

Task-2

2. Feature Engineering, Data Splitting, and Leakage Audit


(a) Recharge Feature Aggregation (as of 2026-03-31)

• Joined three 6-month recharge features from data\raw\recharges.csv (recharge_date <= 2026-03-31) onto subscribers.csv:
	• n_success_6m: count of status == "success" recharges (0 if none).
	• n_failed_6m: count of status == "failed" recharges (0 if none).
	• recency_days: calendar days from 2026-03-31 to the subscriber's most recent successful recharge (NaN if zero successful recharges).
• Verification: recency_days is missing for 76 subscribers (matching Part A Q2).
• Feature Set (16 total):
	• 12 Numeric: tenure_months, age, add_on_count, monthly_recharge_inr, hours_watched_per_week, hd_hours_per_week, sports_hours_per_week, channels_watched, support_calls_90d, n_success_6m, n_failed_6m, recency_days.
	• 4 Categorical: city, plan_id, payment_mode, auto_renew.

(b) Stratified Three-Way Split (60% / 20% / 20%)

• Splits (random_state=42):
	• Train (1,440 rows, 308 churners): Used exclusively to fit preprocessing transformers (medians, means, encoders) and train/cross-validate model parameters.
	• Validation (480 rows, 103 churners): Used to diagnose overfitting, compare candidate algorithms, and select the cost-optimal probability threshold.
	• Test (480 rows, 103 churners): Held out strictly until the end and evaluated only once to report unbiased generalization performance and generate Part C's revenue-at-risk scores.

(c) Target Leakage Experiment

• Post-cutoff columns excluded: closure_request_logged (categorical) and next_cycle_recharge_inr (numeric). Both record events occurring after the March 31 prediction cutoff.
• Validation Comparison (RandomForestClassifier(n_estimators=100, random_state=42)):

Feature Setup	Validation Accuracy	Validation Churn F1
With Leaked Columns	0.983	0.961
Without Leaked Columns (Clean)	~0.821	~0.514

• Why the leaky model cannot be shipped: Both closure_request_logged and next_cycle_recharge_inr capture outcomes from the April billing/cancellation cycle that do not exist on March 31 when predictions must be made. Deploying a model reliant on future data would fail immediately in live production because those fields are unavailable at inference time.

Task 3

3. Leak-Free Preprocessing (ColumnTransformer)

• Fitted strictly on the 1,440 training rows and embedded as the first step ("prep") in every downstream Pipeline:
	• Numeric pipeline: SimpleImputer(strategy="median") → StandardScaler()
	• Categorical pipeline: SimpleImputer(strategy="most_frequent") → OneHotEncoder(handle_unknown="ignore")
• Verification Metrics:
	• Output feature count: 31 columns (12 numeric + 19 one-hot encoded categorical levels).
	• Learned median age: 38.0
	• Learned scaler mean tenure_months: 22.65 vs. full-data mean 22.46.
	• Missing values post-transform: 0 (assert not np.isnan(...).any() passed).
• Why the means differ: The StandardScaler was fitted solely on the 1,440 training rows rather than all 2,400 rows so that validation and test distributions cannot leak into training statistics.

Task 4

4. Baselines, Model Comparison, and Overfitting Analysis


Validation Performance Summary


Model	Train Accuracy	Val Accuracy	Val Precision	Val Recall	Val Churn F1
Majority Baseline (Always Stay)	0.786	0.785	0.000	0.000	0.000
Logistic Regression (max_iter=1000)	0.838	0.833	0.646	0.495	0.560
Decision Tree (Unrestricted)	1.000	0.777	0.480	0.456	0.468
Random Forest (n_estimators=100)	1.000	0.821	0.632	0.427	0.510


Decision Tree max_depth Sweep (1 to 10)


max_depth	Train Accuracy	Val Churn F1	max_depth	Train Accuracy	Val Churn F1
1	         0.815	             0.431	          6	       0.888	           0.545
2         	0.815	             0.431	          7	       0.908	           0.519
3	         0.835	             0.465	          8	       0.928	           0.497
4	         0.849	             0.491	          9	       0.944	           0.467
5	         0.869	             0.528	         10	       0.957	           0.442

• Overfitting Interpretation: As max_depth grows from 1 to 10, training accuracy climbs steadily from 0.815 to 0.957 while validation F1 peaks at depth 6 (0.545) before declining to 0.442 at depth 10—demonstrating high-variance overfitting. Because a decision tree uses greedy recursive partitioning, deeper splits chase isolated edge cases and noise in the training set once genuine signal is exhausted, hurting generalization on unseen subscribers.

Task 5

5. Hyperparameter Tuning (5-Fold StratifiedKFold, scoring="f1")

• Grid Search Scope:
	• Logistic Regression: C \(\in \{0.01, 0.1, 1, 10, 100\}\) (5 combinations × 5 folds = 25 fits).
	• Random Forest: n_estimators \(\in \{50, 100, 150\}\), max_depth \(\in \{3, 4, 5, 6, 8\}\), max_features \(\in \{3, 4, 5\}\) (45 combinations × 5 folds = 225 fits).

Tuned Model	Best Parameters	Mean CV F1	CV F1 Std Dev
Logistic Regression	C=100 (all C >= 0.1 within 0.01)	0.507	0.035
Random Forest	n_estimators=100, max_depth=8, max_features=5	0.434	0.060

• Fold Consistency: Logistic Regression is substantially more consistent across folds (std = 0.035 vs. Random Forest's 0.060). Lower cross-validation variance matters in deployment because it indicates the model's decision boundary is stable across different subscriber samples, reducing the risk of unexpected cost swings in production.

Task 6

6. Cost-Based Threshold Selection & One-Time Test Evaluation


Step 1: Validation Cost Optimization (Cost = 1,200 × FN + 300 × FP)

• Swept probability thresholds from 0.10 to 0.90 (step 0.05) on the validation set (480 rows, 103 churners):
	• Tuned Random Forest: Optimal threshold = 0.30 → Validation Cost = INR 51,900
	• Tuned Logistic Regression: Optimal threshold = 0.20 → Validation Cost = INR 56,400

Step 2: Single Unbiased Test Set Evaluation (480 rows, 103 churners)


Policy / Model	Threshold	TN	FP	FN	TP	Precision	Recall	F1	Total Test Cost (INR)	% of No-Action Cost
No Action (Offer None)	—	377	0	103	0	0.000	0.000	0.000	123,600	100.0%
Offer Everybody	—	0	377	0	103	0.215	1.000	0.353	113,100	91.5%
Tuned Random Forest	0.30	311	66	29	74	0.529	0.718	0.609	54,600	44.2%
Tuned Logistic Regression	0.20	275	102	17	86	0.457	0.835	0.591	51,000	41.3%

• Model Selection Decision (Selected: Tuned Random Forest at threshold = 0.30):
	• Following strict evaluation discipline, Tuned Random Forest is selected because it achieved the lowest cost on the validation set (INR 51,900 vs. INR 56,400 for Logistic Regression). While Logistic Regression offers slightly simpler linear log-odds weights, Random Forest captures non-linear interactions between customer support calls, recharge recency, and tenure, delivering strong test performance (Recall = 0.718, F1 = 0.609, and Test Cost = INR 54,600, well below the 60% no-action ceiling of INR 74,160). Moreover, Random Forest's ranked feature importances give the retention desk clear, intuitive talking points for outreach calls.

Task 7

7. Explainability, Persistence, and Test Scoring Export


(a) Feature Drivers & Business Interpretation

• Top 5 Random Forest Features (feature_importances_):
	1. num__support_calls_90d (~0.20): Frequent recent support calls are the single strongest indicator of unresolved service frustration preceding churn.
	2. num__recency_days (~0.09): Longer gaps since the last successful recharge signal payment disengagement or silent attrition.
	3. num__tenure_months (~0.08): Newer subscribers have significantly higher churn risk than long-tenured, habitual customers.
	4. num__monthly_recharge_inr (~0.07): Monthly spend tier captures price sensitivity and perceived plan value.
	5. num__hours_watched_per_week (~0.07): Lower weekly viewing hours reflect declining content engagement.
• Logistic Regression Coefficient Signs:
	• num__support_calls_90d (Positive, ~+1.07): More support calls increase churn probability due to unresolved service issues.
	• num__tenure_months (Negative, ~-0.51): Longer subscriber tenure decreases churn probability as loyalty builds over time.
	• num__n_failed_6m (Positive, ~+0.21): Repeated failed recharge attempts increase churn probability due to payment friction.

(b) Persistence & Artifacts Generated

• Saved Model Pipeline: outputs/churn_model.joblib (verified via joblib.load to reproduce identical predict_proba scores to floating-point precision).
• Scored Test Set for Part C: outputs/test_scores.csv (contains subscriber_id, actual churned, predicted churn_prob, binary alert predicted_churn, and threshold_used).

Part C

* **Task 1 (Why K=8 has lower inertia, why K=2 has the highest silhouette, and why neither alone picks K):**
  Inertia measures total within-cluster squared distance to centroids, so adding more clusters strictly shrinks distances (reaching zero when K = N), meaning K=8 will always have lower inertia than K=2. Meanwhile, K=2 achieves the highest silhouette score (`0.420`) simply because splitting the data into two broad halves creates the widest separation, even though those two groups lump distinct customer behaviors together. Neither metric alone picks K because inertia always rewards overfitting with more clusters while silhouette favors overly coarse splits—requiring us to balance the elbow bend around K=4, silhouette stability (`0.340`), and actionable marketing personas.
* **Task 2 (Cluster label reminder):**
  Note that numeric `segment_id` values (`0, 1, 2, 3`) are arbitrary unordered labels generated by K-means initialization and carry no ranking or ordinal meaning.
* **Task 3(c) (Why Lasso drops correlated redundant features):**
  Because `hours_watched_per_week` and `channels_watched` are over 0.92 correlated with `hd_hours_per_week` and `sports_hours_per_week`, they add almost no unique predictive signal once those sub-metrics and `monthly_recharge_inr` are present. Under an L₁ penalty, shrinking redundant correlated weights to exact zero reduces model complexity without sacrificing R².
* **Task 3(d) (What coefficient instability says about correlated features):**
  When predictors are strongly collinear, ordinary least squares can trade weight back and forth between correlated variables across slightly different training samples, causing individual coefficients to swing wildly (`std ≈ 1.95` vs. `0.90` under Ridge). Consequently, individual unregularized regression coefficients cannot be interpreted as stable, standalone causal effects when features are highly correlated.
* **Task 4 (README sentence):**
  > *Note: The `outputs\retention_priority.csv` list is constructed from held-out test-set subscribers whose actual churn outcomes are already observed, so it serves to illustrate the revenue-at-risk prioritization methodology rather than a forward-looking live evaluation.*

  Part D

  ## Part D — Support Copilot: Prompts, Validation, Retrieval, Retention Briefs

### 1. Reliable Chat API Client (`llm_client.py`)
* **Live Mode Switch:** By default (`LLM_MODE` unset or `"mock"`), `call_llm` routes requests to `mock_llm.post(mock_llm.URL, ...)`. Setting `LLM_MODE=live` switches `call_llm` to `requests.post` against `LLM_API_URL` using `LLM_API_KEY` from environment variables—no API keys are ever hardcoded in source files.
* **Client Verification Demonstrations (`mock_llm.reset()` before each):**
  * **(a) Error handling without retry:** Omitting the `Authorization` header immediately raises an error on HTTP **401**; sending a request to an invalid URL immediately raises an error on HTTP **404**.
  * **(b) Token truncation (`max_tokens=3`):** Logs a warning noting `finish_reason == "length"`.
  * **(c) Statelessness & conversation memory:** Sending `"What is my name?"` alone returns `"I do not know your name."`; including the prior user turn `"My name is Asha."` and an assistant reply in `messages` returns `"Your name is Asha."`.
  * **(d) Exponential backoff on HTTP 429:** Running **30** sequential calls triggers **3** rate-limited (`429`) responses; retrying with `0.05 * 2**n` seconds recovers all 3 automatically across **33** total `post` calls.

---

### 2. Prompt Design & Few-Shot Ticket Classification (`outputs\ticket_classification.csv`)

| Prompt Strategy | Valid Labels (`146`) | Correct (`146`) | Accuracy | Rate Limits (`429`) Recovered |
| :--- | ---: | ---: | ---: | ---: |
| **Weak Prompt** | 0 / 146 | 0 / 146 | 0.00% | 18 |
| **Strong Zero-Shot** | **146 / 146** | **123 / 146** | **84.25%** | 18 |
| **Few-Shot (13 examples)** | **146 / 146** | **142 / 146** | **97.26%** | 18 |

* **Analysis of the 4 remaining few-shot errors:** All four misclassified tickets mention **two distinct intents** in the same message (e.g., billing dispute alongside a cancellation threat, or signal loss alongside a plan change request). To fix this, we can add explicit priority tie-breaking rules to the system prompt (e.g., *"If cancellation is mentioned alongside any other issue, always classify as `cancellation`"*) and include multi-intent boundary examples in the few-shot block.
* **When Chain-of-Thought (CoT) prompting is worth the token cost:** CoT prompting is valuable for multi-step reasoning tasks—such as calculating pro-rated refund amounts or resolving complex policy exceptions—where intermediate deduction prevents logic errors. It is unnecessary here because single-label intent classification is a fast pattern-recognition task where outputting extra reasoning tokens increases latency and API cost without improving accuracy over well-calibrated few-shot examples.

---

### 3. Pydantic Structured Extraction & Self-Correction (`outputs\ticket_extractions.jsonl`)
* **Pydantic Type Coercion & Validation Demos:**
  * `urgency="3"` $\rightarrow$ coerced automatically to integer `3` (`int`).
  * `urgency=9` $\rightarrow$ raises `ValidationError` on field `urgency` (`less_than_equal`).
  * `category="refund"` $\rightarrow$ raises `ValidationError` on field `category` (`literal_error`).
* **150-Ticket Extraction Run Summary:**
  * **Valid on 1st attempt:** **118** | **Valid after 1 retry:** **28** | **Routed to `manual_review`:** **4** (the four unreadable `...` tickets).
  * **First-attempt failures (32 total):** **16** non-JSON outputs (**12** wrapped in chatty prose + **4** unreadable `...` tickets) and **16** valid JSON objects violating schema constraints (**6** with `urgency: 7` and **10** with an invalid `category`).
  * **Rate limits recovered:** **23** HTTP `429` responses handled cleanly.
  * **Field distribution across 146 valid records:** **31** have `wants_refund = true`; **75** have `subscriber_id = null`.
  * **Production handling of `manual_review` tickets:** Tickets exhausting retries are written to a human-agent triage queue with their raw text and validation error logs attached so agents can inspect corrupted inputs without blocking automated batch processing.

---

### 4. Retrieval-Augmented Policy Assistant (`outputs\rag_eval.csv`)
* **Embedding Model Used:** `SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")` with ChromaDB cosine space (`hnsw:space = "cosine"`).
* **Chunking (`size=400, overlap=60`):** Produces **13 chunks** (`cancellation_policy.txt`: 2, `plan_change_policy.txt`: 3, `recharge_and_refund_policy.txt`: 3, `retention_offers_policy.txt`: 3, `technical_support_policy.txt`: 2).
* **Retrieval Evaluation (`16` questions in `policy_eval.csv`):**
  * **Answerable (`12` questions):** Top-3 file hits = **12 / 12**; Top-1 file hits = **12 / 12**; Top-1 cosine similarity range = **0.334 to 0.637** (mean **~0.51**).
  * **Unanswerable (`4` questions):** Top-1 cosine similarities = **−0.047, 0.069, 0.295, 0.304**.
  * **Keyword Baseline Top-1 Accuracy:** **9 / 12**.
  * **Why semantic search beats keyword matching & borderline unanswerable query:** Dense embeddings capture conceptual paraphrases and synonyms (e.g., matching *"money back"* or *"stop service"* to refund and cancellation chunks) even when exact non-stopword tokens do not overlap. Among the four unanswerable questions, the query with top-1 similarity **0.304** comes closest to being mistaken for answerable because it shares domain vocabulary (such as subscription/account terms) with an existing policy file despite asking about an unsupported topic.
* **Threshold Calibration (`threshold = 0.32`):**
  * Chosen near the midpoint between the highest unanswerable similarity (`0.304`) and lowest answerable similarity (`0.334`). The margin between the two ranges is narrow (**~0.030** wide), meaning slight embedding variations could push a borderline query across the boundary.
  * **Grounded vs. Ungrounded Results:** With `threshold = 0.32` and strict grounding, **12 / 12** answerable questions include the expected policy fact and **4 / 4** unanswerable questions return the exact fallback (`"I don't have enough information to answer that."`). Without grounding or thresholding, the ungrounded prompt hallucinates the same confident invented answer on every question.
* **Chunk Size Sensitivity (`size=200, overlap=30`):**
  * Produces **25 chunks**; expected facts appear in the top-3 chunks for **11 / 12** questions (vs. `12 / 12` at `400/60`), and only **8 / 12** grounded answers contain the expected fact. Smaller 200-character windows split single policy rules across chunk boundaries, separating condition clauses from their corresponding action/refund numbers so the LLM sees incomplete fragments.

---

### 5. Retention Copilot (`copilot.py` & `outputs\retention_briefs.jsonl`)
* **Validation & Consistency Summary:** All **15 / 15** priority subscribers produced valid Pydantic `RetentionBrief` JSON outputs passing `subscriber_id`, `risk_band`, and `policy_source` (`retention_offers_policy.txt`) consistency checks.
  * **By `risk_band`:** **13 High**, **2 Medium** *(note: `TP01015` sits right on the `0.40` boundary and may shift between Medium and High depending on minor library floating-point differences, shifting action counts accordingly)*.
  * **By `recommended_action`:** **4** auto-renew setup call + grace extension, **4** 15% loyalty discount, **5** free add-on pack for 2 months, **2** `"No retention offer applies"`.

#### Verified Retention Policy Eligibility Rules (`retention_offers_policy.txt`)

| Risk Band | Condition | Recommended Retention Offer |
| :--- | :--- | :--- |
| **High** (`prob >= 0.40`) | `failed_recharges_6m >= 3` | Auto-renew setup call and grace extension |
| **High** (`prob >= 0.40`) | `failed_recharges_6m < 3` AND `tenure_months >= 12` | Loyalty discount of 15 percent |
| **High** (`prob >= 0.40`) | `failed_recharges_6m < 3` AND `tenure_months < 12` | Free add-on pack for 2 months |
| **Medium / Low** (`prob < 0.40`) | Any tenure or failed recharge count | No retention offer applies |

---

### 6. Limitations and Next Steps
1. **Synthetic Dataset:** All subscriber records, recharge logs, and support tickets are synthetically generated and may underrepresent messy real-world edge cases such as seasonal viewing spikes or regional billing outages.
2. **Single Point-in-Time Snapshot:** Features are engineered around a single March 31, 2026 cutoff without multi-month rolling backtests to verify temporal stability across different billing quarters.
3. **Deterministic Mock LLM:** Part D relies on `mock_llm.py` rather than a live foundation model; deploying with `LLM_MODE=live` will require latency monitoring, token cost budgeting, and live prompt regression testing.
4. **Retrospective Test-Set Priority List:** The 15-subscriber priority list in Part C is drawn from the held-out test split where April 2026 churn labels are already known, serving as a retrospective validation rather than a true prospective pilot.
5. **Narrow RAG Rejection Margin:** The `0.03` gap (`0.304` vs. `0.334`) between unanswerable and answerable cosine similarities leaves little safety margin; adding a cross-encoder reranker or expanding policy coverage would improve out-of-scope rejection reliability.


