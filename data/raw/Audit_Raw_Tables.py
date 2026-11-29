import pandas as pd

subscribers_path = "data\\raw\\subscribers.csv"
recharges_path = "data\raw\recharges.csv"

sub = pd.read_csv(subscribers_path, keep_default_na=True)
rec = pd.read_csv(recharges_path, keep_default_na=True)


def print_table_overview(df: pd.DataFrame, name: str) -> None:
    print("=" * 60)
    print(f"TABLE AUDIT: {name}")
    print("=" * 60)
    print(f"Shape: {df.shape[0]:,} rows x {df.shape[1]} columns\n")

    summary = pd.DataFrame({
        "dtype": df.dtypes.astype(str),
        "missing_count": df.isna().sum(),
        "missing_pct": (df.isna().mean() * 100).round(2)
    })
    print("Column Data Types & Missing Values:")
    print(summary.to_string())
    print()


# 1. Shape, data types, and missing-value count & percentage
print_table_overview(sub, "subscribers.csv")
print_table_overview(rec, "recharges.csv")

# 2. Specific data-quality figures for subscribers.csv
sub_rows = len(sub)
sub_exact_dups = int(sub.duplicated().sum())
sub_distinct_ids = int(sub["subscriber_id"].nunique(dropna=True))
sub_blank_age = int(sub["age"].isna().sum())

age_num = pd.to_numeric(sub["age"], errors="coerce")
sub_age_outside_range = int(((age_num < 10) | (age_num > 100)).sum())

sub_blank_payment = int(sub["payment_mode"].isna().sum())
sub_distinct_cities = int(sub["city"].dropna().nunique())
sub_distinct_auto_renew = int(sub["auto_renew"].dropna().nunique())
sub_blank_next_cycle = int(sub["next_cycle_recharge_inr"].isna().sum())

print("=" * 60)
print("SPECIFIC AUDIT FIGURES: subscribers.csv")
print("=" * 60)
print(f"Total rows: {sub_rows:,}")
print(f"Exact duplicate rows: {sub_exact_dups:,}")
print(f"Distinct subscriber_id: {sub_distinct_ids:,}")
print(f"Blank age: {sub_blank_age:,}")
print(f"Age values outside 10-100: {sub_age_outside_range:,}")
print(f"Blank payment_mode: {sub_blank_payment:,}")
print(f"Distinct raw city spellings: {sub_distinct_cities:,}")
print(f"Distinct raw auto_renew spellings: {sub_distinct_auto_renew:,}")
print(f"Blank next_cycle_recharge_inr: {sub_blank_next_cycle:,}\n")

# 3. Specific data-quality figures for recharges.csv
rec_rows = len(rec)
rec_exact_dups = int(rec.duplicated().sum())
rec_distinct_ids = int(rec["recharge_id"].nunique(dropna=True))


amount_str = rec["amount_inr"].dropna().astype(str).str.strip()
amount_num = pd.to_numeric(amount_str, errors="coerce")
rec_non_plain_amount = int(amount_num.isna().sum() + rec["amount_inr"].isna().sum())

rec_distinct_status = int(rec["status"].dropna().nunique())
rec_orphan_subscribers = int((~rec["subscriber_id"].isin(sub["subscriber_id"])).sum())

print("=" * 60)
print("SPECIFIC AUDIT FIGURES: recharges.csv")
print("=" * 60)
print(f"Total rows: {rec_rows:,}")
print(f"Exact duplicate rows: {rec_exact_dups:,}")
print(f"Distinct recharge_id: {rec_distinct_ids:,}")
print(f"amount_inr values not plain numbers: {rec_non_plain_amount:,}")
print(f"Distinct raw status spellings: {rec_distinct_status:,}")
print(f"Rows with subscriber_id not in subscribers.csv: {rec_orphan_subscribers:,}")
