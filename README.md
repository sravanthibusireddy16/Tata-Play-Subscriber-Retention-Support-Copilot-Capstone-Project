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
