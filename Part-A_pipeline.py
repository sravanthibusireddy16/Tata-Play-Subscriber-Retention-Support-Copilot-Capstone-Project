import os
import shutil
import sqlite3
import pandas as pd
import numpy as np


def audit_raw_tables(sub_raw: pd.DataFrame, rec_raw: pd.DataFrame) -> None:
    print("=" * 70)
    print("TASK 2: RAW TABLE AUDIT")
    print("=" * 70)

    for name, df in [("subscribers.csv", sub_raw), ("recharges.csv", rec_raw)]:
        print(f"\n--- {name} ---")
        print(f"Shape: {df.shape[0]:,} rows x {df.shape[1]} columns")
        overview = pd.DataFrame({
            "dtype": df.dtypes.astype(str),
            "missing_count": df.isna().sum(),
            "missing_pct": (df.isna().mean() * 100).round(2)
        })
        print(overview.to_string())

    # Subscribers specific audit figures
    age_num = pd.to_numeric(sub_raw["age"], errors="coerce")
    outside_age = int(((age_num < 10) | (age_num > 100)).sum())

    print("\n--- subscribers.csv Reference Metrics ---")
    print(f"Rows: {len(sub_raw):,}")
    print(f"Exact duplicate rows: {sub_raw.duplicated().sum():,}")
    print(f"Distinct subscriber_id: {sub_raw['subscriber_id'].nunique(dropna=True):,}")
    print(f"Blank age: {sub_raw['age'].isna().sum():,}")
    print(f"Age outside 10-100: {outside_age:,}")
    print(f"Blank payment_mode: {sub_raw['payment_mode'].isna().sum():,}")
    print(f"Distinct raw city spellings: {sub_raw['city'].dropna().nunique():,}")
    print(f"Distinct raw auto_renew spellings: {sub_raw['auto_renew'].dropna().nunique():,}")
    print(f"Blank next_cycle_recharge_inr: {sub_raw['next_cycle_recharge_inr'].isna().sum():,}")

    # Recharges specific audit figures
    amt_str = rec_raw["amount_inr"].dropna().astype(str).str.strip()
    amt_num = pd.to_numeric(amt_str, errors="coerce")
    non_plain_amt = int(amt_num.isna().sum() + rec_raw["amount_inr"].isna().sum())
    orphan_subs = int((~rec_raw["subscriber_id"].isin(sub_raw["subscriber_id"])).sum())

    print("\n--- recharges.csv Reference Metrics ---")
    print(f"Rows: {len(rec_raw):,}")
    print(f"Exact duplicate rows: {rec_raw.duplicated().sum():,}")
    print(f"Distinct recharge_id: {rec_raw['recharge_id'].nunique(dropna=True):,}")
    print(f"amount_inr not plain numbers: {non_plain_amt:,}")
    print(f"Distinct raw status spellings: {rec_raw['status'].dropna().nunique():,}")
    print(f"Rows with subscriber_id not in subscribers.csv: {orphan_subs:,}")


def clean_subscribers(sub_raw: pd.DataFrame) -> pd.DataFrame:
    print("\n" + "=" * 70)
    print("TASK 3: CLEAN SUBSCRIBERS")
    print("=" * 70)

    df = sub_raw.copy()

    # 1. Remove exact duplicate rows
    before_dups = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    print(f"Removed exact duplicate rows: {before_dups - len(df)} (Remaining: {len(df):,})")

    # 2. Standardise city to seven canonical names
    city_map = {
        "bangalore": "Bengaluru",
        "bengaluru": "Bengaluru",
        "bombay": "Mumbai",
        "mumbai": "Mumbai",
        "madras": "Chennai",
        "chennai": "Chennai",
        "calcutta": "Kolkata",
        "kolkata": "Kolkata",
        "new delhi": "Delhi",
        "delhi": "Delhi",
        "hyd": "Hyderabad",
        "hyderabad": "Hyderabad",
        "pune": "Pune",
    }
    raw_city = df["city"].astype(str).str.strip().str.lower()
    mapped_city = raw_city.map(city_map)
    city_changed = int((df["city"] != mapped_city).sum())
    df["city"] = mapped_city
    print(f"Standardised city values changed: {city_changed:,}")

    # 3. Map auto_renew to Yes / No
    auto_map = {
        "yes": "Yes", "y": "Yes", "1": "Yes", "true": "Yes",
        "no": "No", "n": "No", "0": "No", "false": "No",
    }
    raw_auto = df["auto_renew"].astype(str).str.strip().str.lower()
    mapped_auto = raw_auto.map(auto_map)
    auto_changed = int((df["auto_renew"] != mapped_auto).sum())
    df["auto_renew"] = mapped_auto
    print(f"Mapped auto_renew values changed: {auto_changed:,}")

    # 4. Turn every age outside 10-100 into missing (NaN); do not fill missing values
    age_num = pd.to_numeric(df["age"], errors="coerce")
    invalid_age_mask = (age_num < 10) | (age_num > 100)
    invalid_age_count = int(invalid_age_mask.sum())
    age_num[invalid_age_mask] = np.nan
    df["age"] = age_num
    print(f"Out-of-range age values set to NaN: {invalid_age_count}")

    # Verification prints
    print("\nCity distribution:\n", df["city"].value_counts().to_string())
    print("\nauto_renew distribution:\n", df["auto_renew"].value_counts().to_string())
    print(f"\nRemaining missing age: {df['age'].isna().sum()}")
    print(f"Remaining missing payment_mode: {df['payment_mode'].isna().sum()}")
    churned_count = int((df["churned"].astype(str).str.strip().str.lower().isin(["1", "true", "yes"])).sum())
    print(f"Churned subscribers: {churned_count} ({churned_count / len(df) * 100:.2f}%)")

    return df


def clean_recharges(rec_raw: pd.DataFrame, sub_clean: pd.DataFrame) -> pd.DataFrame:
    print("\n" + "=" * 70)
    print("TASK 4: CLEAN RECHARGES")
    print("=" * 70)

    df = rec_raw.copy()

    # 1. Remove exact duplicate rows
    before_dups = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    print(f"Removed exact duplicate rows: {before_dups - len(df)} (Remaining: {len(df):,})")

    # 2. Remove orphan rows whose subscriber_id does not exist in subscribers
    before_orphans = len(df)
    df = df[df["subscriber_id"].isin(sub_clean["subscriber_id"])].reset_index(drop=True)
    print(f"Removed orphan subscriber rows: {before_orphans - len(df)} (Remaining: {len(df):,})")

    # 3. Lower-case (and trim) status
    raw_status = df["status"].copy()
    df["status"] = df["status"].astype(str).str.strip().str.lower()
    status_changed = int((raw_status != df["status"]).sum())
    print(f"Lower-cased status values changed: {status_changed:,}")

    # 4. Convert amount_inr to numbers; rebuild unparseable values from subscriber monthly_recharge_inr
    amt_numeric = pd.to_numeric(df["amount_inr"].astype(str).str.strip(), errors="coerce")
    non_numeric_mask = amt_numeric.isna()
    rebuilt_count = int(non_numeric_mask.sum())

    sub_monthly_lookup = sub_clean.set_index("subscriber_id")["monthly_recharge_inr"]
    amt_numeric.loc[non_numeric_mask] = df.loc[non_numeric_mask, "subscriber_id"].map(sub_monthly_lookup)
    df["amount_inr"] = amt_numeric
    print(f"Non-numeric amount_inr rebuilt from monthly_recharge_inr: {rebuilt_count:,}")

    # 5. Parse recharge_date as ISO date string (YYYY-MM-DD)
    parsed_dates = pd.to_datetime(df["recharge_date"])
    df["recharge_date"] = parsed_dates.dt.strftime("%Y-%m-%d")
    print(f"Parsed recharge_date rows: {len(df):,}")

    # Verification prints
    print("\nStatus distribution:\n", df["status"].value_counts().to_string())
    total_success_amt = df.loc[df["status"] == "success", "amount_inr"].sum()
    print(f"Total successful recharge amount: INR {total_success_amt:,.0f}")

    return df


def store_and_query(sub_clean: pd.DataFrame, rec_clean: pd.DataFrame, plans_df: pd.DataFrame) -> None:
    print("\n" + "=" * 70)
    print("TASK 5: STORE IN SQLITE & RUN SQL QUERIES")
    print("=" * 70)

    db_path = r"data\db\tataplay.db"
    if os.path.exists(db_path):
        os.remove(db_path)

    with sqlite3.connect(db_path) as conn:
        sub_clean.to_sql("subscribers", conn, if_exists="replace", index=False)
        rec_clean.to_sql("recharges", conn, if_exists="replace", index=False)
        plans_df.to_sql("plans", conn, if_exists="replace", index=False)

        with open(r"data\sql\queries.sql", "r", encoding="utf-8") as f:
            raw_sql = f.read()

        queries = [q.strip() for q in raw_sql.split(";") if q.strip()]

        # Q1
        q1_df = pd.read_sql_query(queries[0], conn)
        print("\n--- Q1: Revenue by Plan ---")
        print(q1_df.to_string(index=False))

        # Confirm one row of Q1 with pandas groupby
        merged = (
            rec_clean[rec_clean["status"] == "success"]
            .merge(sub_clean, on="subscriber_id")
            .merge(plans_df, on="plan_id")
        )
        pd_check = (
            merged.groupby("plan_name")
            .agg(
                total_revenue=("amount_inr", "sum"),
                avg_recharge=("amount_inr", "mean"),
                distinct_subscribers=("subscriber_id", "nunique"),
            )
            .loc["Premium"]
        )
        print(
            f"\nPandas verification (Premium): "
            f"SUM={pd_check['total_revenue']:,.0f}, "
            f"AVG={pd_check['avg_recharge']:.2f}, "
            f"DISTINCT={int(pd_check['distinct_subscribers'])}"
        )

        # Q2
        q2_df = pd.read_sql_query(queries[1], conn)
        tenure_zero = int((q2_df["tenure_months"] == 0).sum())
        print("\n--- Q2: Subscribers Who Never Successfully Recharged ---")
        print(f"Total subscribers with no successful recharge: {len(q2_df)}")
        print(f"Of whom tenure_months = 0: {tenure_zero}")

        # Q3
        q3_df = pd.read_sql_query(queries[2], conn)
        rank1_counts = q3_df[q3_df["rnk"] == 1].groupby("city")["subscriber_id"].count()
        kolkata_top4 = q3_df[q3_df["city"] == "Kolkata"].head(4)
        print("\n--- Q3: Subscribers with RANK() = 1 per City ---")
        print(rank1_counts.to_string())
        print("\n--- Q3: Kolkata First Four Rows ---")
        print(kolkata_top4.to_string(index=False))

        # Q4
        q4_df = pd.read_sql_query(queries[3], conn)
        print("\n--- Q4: Running Total for Subscriber TP00010 ---")
        print(q4_df.to_string(index=False))


def main() -> None:
    sub_raw = pd.read_csv(r"data\raw\subscribers.csv")
    rec_raw = pd.read_csv(r"data\raw\recharges.csv")
    plans_raw = pd.read_csv(r"data\raw\plans.csv")

    audit_raw_tables(sub_raw, rec_raw)

    sub_clean = clean_subscribers(sub_raw)
    rec_clean = clean_recharges(rec_raw, sub_clean)

    os.makedirs("data/clean", exist_ok=True)
    sub_clean.to_csv("data/clean/subscribers.csv", index=False)
