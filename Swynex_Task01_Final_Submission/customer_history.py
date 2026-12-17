"""Prepare customer history - reusable pipeline (synthetic practice data only).

Steps: load -> inspect missing values -> validate/clean (no imputation) ->
GROUPED train/test split on customer_id (GroupShuffleSplit: a customer_id never
appears in both partitions) -> one-hot encode `contract` with sklearn's
OneHotEncoder fitted on the TRAIN partition only -> write outputs.
`churn` is the target; `customer_id` / `row_id` are identifiers and are never features.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import joblib
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import OneHotEncoder

REQUIRED_COLUMNS = ["customer_id", "tenure_months", "monthly_charge", "tickets", "contract", "churn"]
ALLOWED_CONTRACTS = ["Monthly", "Quarterly", "Annual"]   # canonical order
INT_COLUMNS = ["tenure_months", "tickets"]
MISSING_TOKENS = {"", "na", "n/a", "nan", "null", "none"}  # compared after strip + lower
ID_PATTERN = re.compile(r"^CUSTOMER-\d+$")
SEED = 42
TEST_SIZE = 0.20
GROUP_COL = "customer_id"                       # split unit: all rows of one ID stay together
TARGET = "churn"
NUMERIC_FEATURES = ["tenure_months", "monthly_charge", "tickets"]
CATEGORICAL_FEATURES = ["contract"]             # one-hot encoded (train-fitted)
# customer_id, row_id, source_line are identifiers/bookkeeping: never model features


class SchemaError(ValueError):
    pass


class EmptyInputError(ValueError):
    pass


class LeakageError(ValueError):
    pass


class GroupLeakageError(ValueError):
    """The same customer_id appears in both train and test."""


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    h.update(Path(path).read_bytes())
    return h.hexdigest()


# ---------------------------------------------------------------- load / inspect
def load_raw(path) -> pd.DataFrame:
    """Read every field as text so nothing is silently coerced or dropped."""
    raw = pd.read_csv(path, dtype=str, keep_default_na=False)
    if list(raw.columns) != REQUIRED_COLUMNS:
        raise SchemaError(f"Expected columns {REQUIRED_COLUMNS}, found {list(raw.columns)}")
    if len(raw) == 0:
        raise EmptyInputError("Input has no data rows")
    return raw


def mark_missing(raw: pd.DataFrame) -> pd.DataFrame:
    """Strip whitespace; turn blank / NA-like tokens into NaN (flagged, never filled)."""
    d = raw.apply(lambda s: s.str.strip())
    mask = d.apply(lambda s: s.str.lower().isin(MISSING_TOKENS))
    return d.mask(mask)


def missing_report(marked: pd.DataFrame) -> pd.DataFrame:
    n = len(marked)
    rep = pd.DataFrame({
        "field": marked.columns,
        "n_rows": n,
        "n_missing": [int(marked[c].isna().sum()) for c in marked.columns],
    })
    rep["pct_missing"] = (rep["n_missing"] / n * 100).round(2)
    return rep


# ---------------------------------------------------------------- validate / clean
def clean(marked: pd.DataFrame):
    """Return (clean_df, rejected_df). Rows that break a rule are quarantined with
    reasons - they are never repaired, imputed or dropped silently."""
    d = marked.copy()
    d.insert(0, "row_id", [f"R{i + 1:04d}" for i in range(len(d))])
    d.insert(1, "source_line", [i + 2 for i in range(len(d))])  # +1 header, +1 for 1-based
    canon = {c.lower(): c for c in ALLOWED_CONTRACTS}
    reasons, parsed = [], []
    for _, r in d.iterrows():
        why, p = [], {}
        for col in REQUIRED_COLUMNS:
            if pd.isna(r[col]):
                why.append(f"missing:{col}")
        cid = r["customer_id"]
        if pd.notna(cid) and not ID_PATTERN.match(cid):
            why.append("invalid_customer_id")
        for col in INT_COLUMNS + ["monthly_charge", "churn"]:
            v = r[col]
            if pd.isna(v):
                continue
            x = pd.to_numeric(v, errors="coerce")
            if pd.isna(x):
                why.append(f"not_numeric:{col}")
                continue
            if col in INT_COLUMNS + ["churn"] and float(x) != int(x):
                why.append(f"not_integer:{col}")
                continue
            if x < 0:
                why.append(f"negative:{col}")
            if col == "churn" and int(x) not in (0, 1):
                why.append("invalid_churn")
            p[col] = x
        c = r["contract"]
        if pd.notna(c):
            if c.lower() in canon:
                p["contract"] = canon[c.lower()]
            else:
                why.append(f"invalid_contract:{c}")
        reasons.append(";".join(why))
        parsed.append(p)
    d["reject_reason"] = reasons
    ok = d["reject_reason"] == ""
    rejected = d.loc[~ok].copy()
    good = d.loc[ok].drop(columns="reject_reason").copy()
    p_good = [parsed[i] for i in good.index]
    good["contract"] = [p["contract"] for p in p_good]
    for col in INT_COLUMNS + ["churn"]:
        good[col] = [int(p[col]) for p in p_good]
    good["monthly_charge"] = [float(p["monthly_charge"]) for p in p_good]
    if (good["monthly_charge"] % 1 == 0).all():
        good["monthly_charge"] = good["monthly_charge"].astype(int)
    good = good[["row_id", "source_line"] + REQUIRED_COLUMNS].reset_index(drop=True)
    return good, rejected.reset_index(drop=True)


# ---------------------------------------------------------------- split
def assert_no_group_overlap(df: pd.DataFrame, group_col=GROUP_COL) -> None:
    """Raise GroupLeakageError if any group value is in both train and test."""
    shared = set(df.loc[df["split"] == "train", group_col]) & set(df.loc[df["split"] == "test", group_col])
    if shared:
        raise GroupLeakageError(f"{len(shared)} {group_col} value(s) in both train and test: {sorted(shared)}")


def split_data(clean_df: pd.DataFrame, test_size=TEST_SIZE, seed=SEED, group_col=GROUP_COL) -> pd.DataFrame:
    """Grouped split (sklearn GroupShuffleSplit) on `customer_id`; adds a `split` column.

    IDs are NOT assumed unique: every row of an ID goes to the same side. Note the test
    size is applied to GROUPS (ceil(test_size * n_groups)), not rows, and the split cannot
    be stratified on churn - both are reported in split_plan.md."""
    if clean_df[group_col].nunique() < 2:
        raise ValueError(f"Need at least 2 distinct {group_col} values for a grouped split")
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    _, test_idx = next(gss.split(clean_df, groups=clean_df[group_col]))
    out = clean_df.copy()
    out["split"] = "train"
    out.iloc[test_idx, out.columns.get_loc("split")] = "test"
    assert_no_group_overlap(out, group_col)
    return out


# ---------------------------------------------------------------- encode (no leakage)
def fit_encoder(train_df: pd.DataFrame) -> OneHotEncoder:
    """Fit sklearn OneHotEncoder on `contract` of TRAIN rows only. Refuses anything else.
    Unseen categories at transform time become an all-zero row (handle_unknown='ignore')."""
    if "split" in train_df.columns and set(train_df["split"].unique()) != {"train"}:
        raise LeakageError("fit_encoder received non-train rows; fit on the train partition only")
    enc = OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=int)
    enc.fit(train_df[CATEGORICAL_FEATURES])
    return enc


def encoder_info(enc: OneHotEncoder, train_df: pd.DataFrame) -> dict:
    return {"column": "contract", "encoder": "sklearn.preprocessing.OneHotEncoder",
            "categories": [str(c) for c in enc.categories_[0]],
            "feature_names_out": [f"contract_{c}" for c in enc.categories_[0]],
            "fitted_on_rows": int(len(train_df)), "fitted_on_split": "train",
            "unseen_policy": "handle_unknown='ignore' -> all-zero indicator row"}


def transform(df: pd.DataFrame, enc: OneHotEncoder):
    """Build the FEATURE matrix: numeric features + one-hot contract. No identifiers, no target.
    Returns (X, n_unseen_contract_rows)."""
    names = [f"contract_{c}" for c in enc.categories_[0]]
    onehot = pd.DataFrame(enc.transform(df[CATEGORICAL_FEATURES]), columns=names)
    X = pd.concat([df[NUMERIC_FEATURES].reset_index(drop=True), onehot], axis=1)
    n_unseen = int((~df["contract"].isin(enc.categories_[0])).sum())
    return X, n_unseen


# ---------------------------------------------------------------- orchestration
def data_quality_tables(clean_df: pd.DataFrame):
    g = clean_df.groupby("customer_id").agg(
        n_rows=("row_id", "size"),
        n_distinct_contracts=("contract", "nunique"),
        n_distinct_churn=("churn", "nunique"),
        n_distinct_tenure=("tenure_months", "nunique"),
        churn_rate=("churn", "mean"),
    ).reset_index()
    return g


def run(input_path, out_dir, seed=SEED, test_size=TEST_SIZE) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    raw = load_raw(input_path)
    marked = mark_missing(raw)
    miss = missing_report(marked)
    good, rejected = clean(marked)
    if len(good) == 0:
        raise EmptyInputError("No valid rows remain after cleaning")
    split_df = split_data(good, test_size, seed)          # grouped by customer_id, before any fitting
    train = split_df[split_df["split"] == "train"]
    test = split_df[split_df["split"] == "test"]
    enc = fit_encoder(train)                              # TRAIN rows only
    X_train, unseen_train = transform(train, enc)
    X_test, unseen_test = transform(test, enc)
    y_train = train[[TARGET]].reset_index(drop=True)
    y_test = test[[TARGET]].reset_index(drop=True)
    info = encoder_info(enc, train)
    dq = data_quality_tables(good)
    ids_train, ids_test = sorted(set(train[GROUP_COL])), sorted(set(test[GROUP_COL]))

    miss.to_csv(out_dir / "missing_value_report.csv", index=False)
    good.drop(columns="source_line").to_csv(out_dir / "clean_table.csv", index=False)
    rejected.to_csv(out_dir / "rejected_rows.csv", index=False)
    split_df[["row_id", "customer_id", "churn", "split"]].to_csv(out_dir / "split_plan.csv", index=False)
    grp = split_df.groupby(["customer_id", "split"]).agg(n_rows=("row_id", "size"), churn_rate=("churn", "mean")).reset_index()
    grp.to_csv(out_dir / "split_plan_by_customer.csv", index=False)
    # model-ready files: features only (no customer_id / row_id / churn); rows align with
    # split_plan.csv filtered to split == train / test, in file order
    X_train.to_csv(out_dir / "X_train.csv", index=False)
    X_test.to_csv(out_dir / "X_test.csv", index=False)
    y_train.to_csv(out_dir / "y_train.csv", index=False)
    y_test.to_csv(out_dir / "y_test.csv", index=False)
    dq.to_csv(out_dir / "customer_id_profile.csv", index=False)
    (out_dir / "encoder_categories.json").write_text(json.dumps(info, indent=2))
    joblib.dump(enc, out_dir / "contract_encoder.joblib")

    summary = {
        "input_file": Path(input_path).name, "input_sha256": sha256(Path(input_path)),
        "seed": seed, "test_size": test_size, "split_method": "GroupShuffleSplit(group=customer_id)",
        "rows_in": int(len(raw)), "rows_clean": int(len(good)), "rows_rejected": int(len(rejected)),
        "missing_cells_total": int(miss["n_missing"].sum()),
        "n_train": int(len(train)), "n_test": int(len(test)),
        "unique_customer_ids": int(good["customer_id"].nunique()),
        "n_train_customer_ids": len(ids_train), "n_test_customer_ids": len(ids_test),
        "train_customer_ids": ids_train, "test_customer_ids": ids_test,
        "ids_in_both_train_and_test": len(set(ids_train) & set(ids_test)),
        "churn_rate_all": round(float(good["churn"].mean()), 4),
        "churn_rate_train": round(float(train["churn"].mean()), 4),
        "churn_rate_test": round(float(test["churn"].mean()), 4),
        "churn_counts_train": {str(k): int(v) for k, v in train["churn"].value_counts().sort_index().items()},
        "churn_counts_test": {str(k): int(v) for k, v in test["churn"].value_counts().sort_index().items()},
        "train_has_both_churn_classes": bool(train["churn"].nunique() == 2),
        "test_has_both_churn_classes": bool(test["churn"].nunique() == 2),
        "encoder_categories": info["categories"],
        "feature_columns": list(X_train.columns), "target_column": TARGET,
        "unseen_contract_rows_train": unseen_train, "unseen_contract_rows_test": unseen_test,
        "ids_with_multiple_contracts": int((dq["n_distinct_contracts"] > 1).sum()),
    }
    (out_dir / "run_summary.json").write_text(json.dumps(summary, indent=2))
    write_split_plan_md(out_dir / "split_plan.md", summary, info, good, grp)
    return summary


def write_split_plan_md(path: Path, s: dict, enc: dict, good: pd.DataFrame, grp: pd.DataFrame):
    ct = pd.crosstab(good["contract"], good["churn"])
    gtab = grp.copy()
    gtab["churn_rate"] = gtab["churn_rate"].round(2)
    text = f"""# Train/Test Split Plan (generated by `run_pipeline.py`)

All numbers below are produced by the pipeline run on `{s['input_file']}` (synthetic practice data).

| Item | Value |
|---|---|
| Rows read / clean / rejected | {s['rows_in']} / {s['rows_clean']} / {s['rows_rejected']} |
| Split method | **Grouped** split: `sklearn.model_selection.GroupShuffleSplit(n_splits=1)`, group = `customer_id` |
| Requested test fraction | {s['test_size']:.0%} (applied to customer_id GROUPS, rounded up) |
| Random seed | {s['seed']} (fixed -> reproducible) |
| Distinct customer_ids | {s['unique_customer_ids']} |
| Train | {s['n_train']} rows / {s['n_train_customer_ids']} IDs: {', '.join(s['train_customer_ids'])} |
| Test | {s['n_test']} rows / {s['n_test_customer_ids']} IDs: {', '.join(s['test_customer_ids'])} |
| **customer_ids in both train and test** | **{s['ids_in_both_train_and_test']}** (checked by `assert_no_group_overlap`, which raises if > 0) |
| Train churn counts (0 / 1) | {s['churn_counts_train'].get('0', 0)} / {s['churn_counts_train'].get('1', 0)} |
| Test churn counts (0 / 1) | {s['churn_counts_test'].get('0', 0)} / {s['churn_counts_test'].get('1', 0)} |
| Churn rate all / train / test | {s['churn_rate_all']:.1%} / {s['churn_rate_train']:.1%} / {s['churn_rate_test']:.1%} |
| Both churn classes in train / test | {s['train_has_both_churn_classes']} / {s['test_has_both_churn_classes']} |

## Leakage-safe order of operations
1. Inspect missing values and validate rules on the full table (row-wise checks only, nothing learned, nothing imputed).
2. Split by `customer_id` with `GroupShuffleSplit` **before** any learned transformation.
3. Fit `OneHotEncoder` on the `contract` column of **train rows only** -> categories {enc['categories']} (fitted on {enc['fitted_on_rows']} train rows).
4. Apply the same fitted encoder to train and test (`handle_unknown='ignore'`: a contract unseen in train becomes an all-zero row; unseen rows in test this run: {s['unseen_contract_rows_test']}).
5. Target = `{s['target_column']}`. Model features = {s['feature_columns']}. `customer_id`, `row_id` and `churn` are **not** in `X_train.csv` / `X_test.csv`.

## Per-customer assignment
```
{gtab.to_string(index=False)}
```

## Contract x churn counts (all clean rows)
```
{ct.to_string()}
```

## Why a grouped split, and what it costs
`customer_id` is repeated ({s['rows_clean']} rows, {s['unique_customer_ids']} distinct IDs), so rows are NOT independent customers.
If rows of one ID were split across train and test, a model could memorise the ID's behaviour and the test score would be optimistic
(leakage). Treating each ID as one customer and keeping all its rows on one side avoids that. Costs:
* With only {s['unique_customer_ids']} groups, `test_size={s['test_size']}` means {s['n_test_customer_ids']} test IDs, so the test share is {s['n_test'] / s['rows_clean']:.1%} of rows, not exactly {s['test_size']:.0%}.
* `GroupShuffleSplit` cannot stratify on churn, so train/test churn rates differ (see table); any test metric rests on {s['n_test_customer_ids']} customers and will be very noisy.
* Within an ID, contract/tenure/charge/churn vary between rows (`customer_id_profile.csv`), so the data do not look like one row per customer; whether IDs are real customers or an artefact of the synthetic generator cannot be proven from this file. The grouped split is the conservative choice: it is leakage-safe under either interpretation.
"""
    path.write_text(text)
