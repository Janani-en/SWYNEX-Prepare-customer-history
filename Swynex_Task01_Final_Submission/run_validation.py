"""Validation suite. Every PASS/FAIL is computed from observed results - nothing is hard-coded.
Run from the project root:  python run_pipeline.py && python run_validation.py
"""
import csv
import io
import json
import re
import shutil
from pathlib import Path

import joblib
import pandas as pd

import customer_history as ch

ROOT = Path(__file__).parent
ORIG = ROOT / "original_inputs"
VAL = ROOT / "validation"
EVD = VAL / "evidence"
SYN = VAL / "synthetic_inputs"
RUNS = VAL / "runs"
for d in (EVD, SYN, RUNS):
    d.mkdir(parents=True, exist_ok=True)

results = []


def record(tid, case, expected, observed, passed, evidence_lines):
    safe = re.sub(r"[^a-z0-9_-]", "", case.lower().replace(" ", "_").replace("/", "_"))
    ev = EVD / f"{tid}_{safe}.txt"
    ev.write_text("\n".join(str(x) for x in evidence_lines) + "\n")
    results.append({"test_id": tid, "test_case": case, "expected": expected, "observed": observed,
                    "pass_fail": "PASS" if passed else "FAIL", "evidence": str(ev.relative_to(ROOT))})


def synthetic_valid_rows(n=30):
    """Deterministic SYNTHETIC rows (no randomness): 24 churn=0, 6 churn=1, all 3 contracts."""
    rows = []
    for i in range(n):
        rows.append([f"CUSTOMER-9{i:02d}", 1 + (i * 7) % 60, 100 + (i * 37) % 800, i % 9,
                     ch.ALLOWED_CONTRACTS[i % 3], 1 if i % 5 == 0 else 0])
    return rows


def write_syn(name, rows):
    p = SYN / name
    with open(p, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(ch.REQUIRED_COLUMNS)
        w.writerows(rows)
    return p


# ---- hash originals BEFORE doing anything; baseline = SHA256SUMS.txt (taken from the originally uploaded ZIP)
baseline = {}
for line in (ORIG / "SHA256SUMS.txt").read_text().splitlines():
    digest, name = line.split(None, 1)
    baseline[name.strip()] = digest
orig_files = sorted(baseline)
hash_before = {f: ch.sha256(ORIG / f) for f in orig_files}

# =============================================================== T01 normal input
out01 = RUNS / "T01"
shutil.rmtree(out01, ignore_errors=True)
s = ch.run(ORIG / "practice-data.csv", out01)
tr = pd.read_csv(out01 / "X_train.csv")
te = pd.read_csv(out01 / "X_test.csv")
ohe = [c for c in tr.columns if c.startswith("contract_")]
checks = {
    "rows_in==160": s["rows_in"] == 160,
    "rows_clean==160": s["rows_clean"] == 160,
    "rows_rejected==0": s["rows_rejected"] == 0,
    "8 distinct customer_ids": s["unique_customer_ids"] == 8,
    "2 test IDs (ceil(0.2*8)) / 6 train IDs": (s["n_test_customer_ids"], s["n_train_customer_ids"]) == (2, 6),
    "train=120, test=40 rows": (len(tr), len(te)) == (120, 40),
    "no customer_id in both train and test": s["ids_in_both_train_and_test"] == 0,
    "no NaN in feature matrices": int(tr.isna().sum().sum() + te.isna().sum().sum()) == 0,
    "one-hot rows sum to 1 (train)": bool((tr[ohe].sum(axis=1) == 1).all()),
    "one-hot rows sum to 1 (test)": bool((te[ohe].sum(axis=1) == 1).all()),
    "3 contract indicator columns": len(ohe) == 3,
}
record("T01", "Normal input",
       "Real practice-data.csv: 160 rows in, 160 clean, 0 rejected, 8 customer_ids; grouped split with ceil(0.2*8)=2 test IDs gives 120 train + 40 test rows; "
       "0 customer_ids in both partitions; no NaN; each row has exactly one contract indicator = 1",
       f"rows_in={s['rows_in']}, clean={s['rows_clean']}, rejected={s['rows_rejected']}, train={len(tr)} rows/{s['n_train_customer_ids']} IDs, "
       f"test={len(te)} rows/{s['n_test_customer_ids']} IDs, ids_in_both={s['ids_in_both_train_and_test']}, "
       f"indicators={ohe}, failed_checks={[k for k, v in checks.items() if not v]}",
       all(checks.values()),
       ["T01 evidence - pipeline run on original_inputs/practice-data.csv", json.dumps(s, indent=2),
        "Checks:"] + [f"  {'OK ' if v else 'BAD'} {k}" for k, v in checks.items()] +
       ["X_train.csv head:", tr.head(5).to_string(index=False)])

# =============================================================== T02 missing / empty input
base = synthetic_valid_rows()
bad = [
    ["CUSTOMER-950", "", 300, 2, "Monthly", 0],        # blank tenure
    ["CUSTOMER-951", 12, 250, 1, "", 1],               # blank contract
    ["CUSTOMER-952", 20, 400, 3, "Annual", "NA"],      # NA token in target
    ["CUSTOMER-953", 8, "   ", 0, "Quarterly", 0],     # whitespace-only charge
    ["CUSTOMER-954", 30, 500, "", "Monthly", 1],       # blank tickets
]
p02 = write_syn("SYNTHETIC_T02_missing_values.csv", base + bad)
out02 = RUNS / "T02"
shutil.rmtree(out02, ignore_errors=True)
s02 = ch.run(p02, out02)
mr = pd.read_csv(out02 / "missing_value_report.csv").set_index("field")["n_missing"].to_dict()
rej = pd.read_csv(out02 / "rejected_rows.csv", dtype=str)
cl = pd.read_csv(out02 / "clean_table.csv")
exp_miss = {"customer_id": 0, "tenure_months": 1, "monthly_charge": 1, "tickets": 1, "contract": 1, "churn": 1}
exp_reasons = {"CUSTOMER-950": "missing:tenure_months", "CUSTOMER-951": "missing:contract",
               "CUSTOMER-952": "missing:churn", "CUSTOMER-953": "missing:monthly_charge",
               "CUSTOMER-954": "missing:tickets"}
got_reasons = dict(zip(rej["customer_id"], rej["reject_reason"]))
bad_in_clean = set(cl["customer_id"]) & set(exp_reasons)
# empty input (header only)
p02b = SYN / "SYNTHETIC_T02b_header_only.csv"
p02b.write_text(",".join(ch.REQUIRED_COLUMNS) + "\n")
try:
    ch.run(p02b, RUNS / "T02b")
    empty_obs = "no error raised"
    empty_ok = False
except ch.EmptyInputError as e:
    empty_obs = f"EmptyInputError: {e}"
    empty_ok = "no data rows" in str(e)
ok02 = (mr == exp_miss and got_reasons == exp_reasons and not bad_in_clean
        and s02["rows_clean"] == 30 and s02["rows_rejected"] == 5 and empty_ok)
record("T02", "Missing or empty input",
       "Synthetic file with 5 injected blanks (1 each in tenure_months, contract, churn[NA], monthly_charge[whitespace], tickets): "
       "missing report counts 1 per affected field; 5 rows quarantined with missing:<field>; none in clean table (no imputation); "
       "30 valid rows kept. Header-only file raises EmptyInputError 'no data rows'.",
       f"missing_report={mr}; rejected={s02['rows_rejected']}; clean={s02['rows_clean']}; reasons={got_reasons}; "
       f"bad rows in clean table={sorted(bad_in_clean)}; header-only -> {empty_obs}",
       ok02,
       ["T02 evidence - input: " + str(p02.relative_to(ROOT)) + " (SYNTHETIC)", "missing_value_report.csv:",
        pd.read_csv(out02 / "missing_value_report.csv").to_string(index=False), "rejected_rows.csv:",
        rej.to_string(index=False), "clean_table.csv rows: " + str(len(cl)),
        "Header-only input " + str(p02b.relative_to(ROOT)) + " -> " + empty_obs])

# =============================================================== T03 constraint violation
cv = [
    ["CUSTOMER-960", -5, 300, 2, "Monthly", 0],         # negative tenure
    ["CUSTOMER-961", 12, 250, 1, "Annual", 2],          # churn not 0/1
    ["CUSTOMER-962", 20, 400, 3, "Biennial", 0],        # unknown contract
    ["CUSTOMER-963", 8, 150, 3.5, "Quarterly", 0],      # non-integer tickets
    ["CUSTOMER-964", 30, "abc", 1, "Monthly", 1],       # non-numeric charge
    ["BAD-965", 30, 500, 1, "Monthly", 1],              # malformed ID
    ["CUSTOMER-966", 14, 220, 1, " monthly ", 0],       # positive control: case/space variant must be ACCEPTED
]
p03 = write_syn("SYNTHETIC_T03_constraint_violations.csv", base + cv)
out03 = RUNS / "T03"
shutil.rmtree(out03, ignore_errors=True)
s03 = ch.run(p03, out03)
rej3 = pd.read_csv(out03 / "rejected_rows.csv", dtype=str)
cl3 = pd.read_csv(out03 / "clean_table.csv")
exp3 = {"CUSTOMER-960": "negative:tenure_months", "CUSTOMER-961": "invalid_churn",
        "CUSTOMER-962": "invalid_contract:Biennial", "CUSTOMER-963": "not_integer:tickets",
        "CUSTOMER-964": "not_numeric:monthly_charge", "BAD-965": "invalid_customer_id"}
got3 = dict(zip(rej3["customer_id"], rej3["reject_reason"]))
ctrl = cl3[cl3["customer_id"] == "CUSTOMER-966"]
ctrl_ok = len(ctrl) == 1 and ctrl["contract"].iloc[0] == "Monthly"
ok03 = got3 == exp3 and ctrl_ok and s03["rows_clean"] == 31 and s03["rows_rejected"] == 6
record("T03", "Constraint violation",
       "Six synthetic rows each break one documented rule (tenure<0, churn=2, contract='Biennial', tickets=3.5, charge='abc', ID='BAD-965') "
       "-> all 6 quarantined with the matching reason; control row ' monthly ' accepted and normalised to 'Monthly'; 31 clean rows.",
       f"rejected={s03['rows_rejected']}, clean={s03['rows_clean']}, reasons={got3}, "
       f"control row normalised to {ctrl['contract'].tolist()}",
       ok03,
       ["T03 evidence - input: " + str(p03.relative_to(ROOT)) + " (SYNTHETIC)", "rejected_rows.csv:",
        rej3.to_string(index=False), "control row in clean_table.csv:", ctrl.to_string(index=False)])

# =============================================================== T04 leakage-free contract encoding
train_real = pd.read_csv(out01 / "clean_table.csv").merge(
    pd.read_csv(out01 / "split_plan.csv")[["row_id", "split"]], on="row_id")
enc_real = joblib.load(out01 / "contract_encoder.joblib")
enc_info = json.loads((out01 / "encoder_categories.json").read_text())
# (a) guard refuses mixed train+test input
try:
    ch.fit_encoder(train_real)
    guard_obs, guard_ok = "no error raised", False
except ch.LeakageError as e:
    guard_obs, guard_ok = f"LeakageError: {e}", True
# (b) category that exists only in test must NOT be learned; becomes an all-zero row
syn_tr = pd.DataFrame({"row_id": ["a", "b", "c"], "tenure_months": 1, "monthly_charge": 1, "tickets": 1,
                       "contract": ["Monthly", "Annual", "Monthly"], "split": "train"})
syn_te = pd.DataFrame({"row_id": ["d", "e"], "tenure_months": 1, "monthly_charge": 1, "tickets": 1,
                       "contract": ["Quarterly", "Monthly"], "split": "test"})
enc_syn = ch.fit_encoder(syn_tr)
te_enc, n_unseen = ch.transform(syn_te, enc_syn)
syn_cats = list(enc_syn.categories_[0])
no_leak_col = "contract_Quarterly" not in te_enc.columns
unseen_row = te_enc.iloc[[0]][[c for c in te_enc.columns if c.startswith("contract_")]].values.tolist()
# (b2) negative control: an encoder fitted on train+test WOULD learn the test-only category (proves the check is sensitive)
enc_leaky = ch.OneHotEncoder(handle_unknown="ignore").fit(pd.concat([syn_tr, syn_te])[["contract"]])
leaky_cats = list(enc_leaky.categories_[0])
b_ok = (isinstance(enc_syn, ch.OneHotEncoder) and syn_cats == ["Annual", "Monthly"] and no_leak_col
        and n_unseen == 1 and unseen_row == [[0, 0]] and "Quarterly" in leaky_cats)
# (c) real run: persisted encoder was fitted on train rows only
train_only = train_real[train_real["split"] == "train"]
real_cats = list(enc_real.categories_[0])
c_ok = (isinstance(enc_real, ch.OneHotEncoder) and set(real_cats) == set(train_only["contract"])
        and enc_info["fitted_on_rows"] == len(train_only) == 120 and enc_info["fitted_on_split"] == "train"
        and list(enc_real.feature_names_in_) == ["contract"])
cols_same = list(tr.columns) == list(te.columns)
ok04 = guard_ok and b_ok and c_ok and cols_same
record("T04", "Leakage-free contract encoding",
       "sklearn OneHotEncoder; fit_encoder refuses rows from the test split; a contract seen only in test (synthetic 'Quarterly') is NOT learned and becomes an all-zero row "
       "(negative control: an encoder fitted on train+test would learn it); on real data the encoder is fitted on the 120 train rows and train/test feature files share identical columns.",
       f"guard -> {guard_obs}; synthetic categories={syn_cats}, contract_Quarterly column present={not no_leak_col}, unseen_count={n_unseen}, "
       f"unseen row indicators={unseen_row}; negative-control leaky categories={leaky_cats}; real fitted_on_rows={enc_info['fitted_on_rows']}, "
       f"real categories={real_cats}, train/test columns identical={cols_same}",
       ok04,
       ["T04 evidence", "(a) guard: " + guard_obs, "(b) synthetic train contracts=" + str(syn_tr.contract.tolist()),
        "    synthetic test contracts=" + str(syn_te.contract.tolist()), "    train-fitted categories=" + str(syn_cats),
        "    transformed test (row 'd' has unseen 'Quarterly'):", te_enc.to_string(index=False), f"    unseen rows={n_unseen}",
        "(b2) negative control, encoder fitted on train+test categories=" + str(leaky_cats),
        "(c) real encoder_categories.json:", json.dumps(enc_info, indent=2),
        "    loaded contract_encoder.joblib categories_=" + str(real_cats),
        "    train columns: " + str(list(tr.columns)), "    test columns:  " + str(list(te.columns))])

# =============================================================== T05 grouped split integrity
plan = pd.read_csv(out01 / "split_plan.csv")
tr_ids = set(plan[plan.split == "train"].customer_id)
te_ids = set(plan[plan.split == "test"].customer_id)
tr_rows, te_rows = set(plan[plan.split == "train"].row_id), set(plan[plan.split == "test"].row_id)
out05 = RUNS / "T05_rerun"
shutil.rmtree(out05, ignore_errors=True)
ch.run(ORIG / "practice-data.csv", out05)
plan2 = pd.read_csv(out05 / "split_plan.csv")
out05b = RUNS / "T05_seed7"
shutil.rmtree(out05b, ignore_errors=True)
s7 = ch.run(ORIG / "practice-data.csv", out05b, seed=7)
plan3 = pd.read_csv(out05b / "split_plan.csv")
# negative control: a row-level split of the same data DOES share customer_ids, and the guard catches it
from sklearn.model_selection import train_test_split
clean1 = pd.read_csv(out01 / "clean_table.csv")
rl_train, rl_test = train_test_split(clean1, test_size=0.2, random_state=42, stratify=clean1["churn"])
rl = pd.concat([rl_train.assign(split="train"), rl_test.assign(split="test")])
rl_shared = len(set(rl_train.customer_id) & set(rl_test.customer_id))
try:
    ch.assert_no_group_overlap(rl)
    rl_guard = "no error raised"
except ch.GroupLeakageError as e:
    rl_guard = f"GroupLeakageError: {e}"
# single-group input cannot be split
try:
    ch.split_data(clean1.assign(customer_id="CUSTOMER-001"))
    one_group = "no error raised"
except ValueError as e:
    one_group = f"ValueError: {e}"
rate = plan.groupby("split")["churn"].mean().round(4).to_dict()
c5 = {
    "no customer_id in both train and test": not (tr_ids & te_ids),
    "row ids disjoint and union covers all 160": not (tr_rows & te_rows) and len(tr_rows | te_rows) == 160,
    "every customer_id has all 20 rows on one side": bool((plan.groupby("customer_id")["split"].nunique() == 1).all()),
    "train==120 rows/6 IDs, test==40 rows/2 IDs": (len(tr_rows), len(te_rows), len(tr_ids), len(te_ids)) == (120, 40, 6, 2),
    "same seed reproduces identical split": plan.equals(plan2),
    "different seed (7) changes the test IDs": set(s7["test_customer_ids"]) != set(te_ids),
    "seed-7 run also has 0 overlapping IDs": s7["ids_in_both_train_and_test"] == 0,
    "negative control: row-level split shares IDs": rl_shared > 0,
    "negative control: guard raises on row-level split": rl_guard.startswith("GroupLeakageError"),
    "single-ID input rejected": one_group.startswith("ValueError"),
}
record("T05", "Grouped split integrity and reproducibility",
       "GroupShuffleSplit on customer_id: train/test customer_ids disjoint; each ID's 20 rows on one side; 120 train rows (6 IDs) + 40 test rows (2 IDs); "
       "same seed gives identical split, seed 7 gives different test IDs; negative control: a row-level split of the same data shares IDs and the guard raises.",
       f"train={len(tr_rows)} rows/{len(tr_ids)} IDs, test={len(te_rows)} rows/{len(te_ids)} IDs, shared_ids={len(tr_ids & te_ids)}, "
       f"test_ids={sorted(te_ids)}, seed7_test_ids={s7['test_customer_ids']}, churn_rate={rate}, "
       f"row-level control shared_ids={rl_shared}, control guard='{rl_guard[:60]}...', failed_checks={[k for k, v in c5.items() if not v]}",
       all(c5.values()),
       ["T05 evidence", "churn rate by split: " + str(rate),
        "churn counts by split:", pd.crosstab(plan.split, plan.churn).to_string(),
        "split_plan_by_customer.csv:", pd.read_csv(out01 / "split_plan_by_customer.csv").to_string(index=False),
        "seed 7 test IDs: " + str(s7["test_customer_ids"]),
        "negative control (row-level stratified split): shared customer_ids = " + str(rl_shared), "  guard: " + rl_guard,
        "single-ID input: " + one_group] +
       [f"  {'OK ' if v else 'BAD'} {k}" for k, v in c5.items()])

# =============================================================== T06 originals preserved
hash_after = {f: ch.sha256(ORIG / f) for f in orig_files}
vs_baseline = {f: hash_after[f] == baseline[f] for f in orig_files}
ok06 = hash_before == hash_after and all(vs_baseline.values()) and len(orig_files) == 6
record("T06", "Original input files preserved",
       "SHA-256 of all 6 files in original_inputs/ (3 CSV + 3 PDF) equals SHA256SUMS.txt (recorded from the originally uploaded ZIP) both before and after the pipeline/validation runs.",
       f"unchanged_during_run={hash_before == hash_after}; matches_baseline={vs_baseline}",
       ok06,
       ["T06 evidence - SHA-256 (baseline == before == after)"] +
       [f"{f}  baseline={baseline[f]}  before={hash_before[f]}  after={hash_after[f]}" for f in orig_files])

# =============================================================== T07 missing-value inspection cross-check
with open(ORIG / "practice-data.csv", newline="") as f:
    rdr = list(csv.reader(f))
hdr, body = rdr[0], rdr[1:]
indep = {h: sum(1 for r in body if r[i].strip() == "") for i, h in enumerate(hdr)}
pipe = pd.read_csv(out01 / "missing_value_report.csv").set_index("field")["n_missing"].to_dict()
ok07 = indep == pipe and sum(indep.values()) == 0 and len(body) == 160
record("T07", "Missing-value inspection cross-check",
       "Independent count using the csv module equals the pipeline's missing_value_report: 0 missing cells in all 6 fields, 160 data rows.",
       f"csv-module counts={indep}; pipeline counts={pipe}; data rows={len(body)}",
       ok07,
       ["T07 evidence", "independent (csv module): " + str(indep), "pipeline report:", pd.read_csv(out01 / "missing_value_report.csv").to_string(index=False)])

# =============================================================== T08 repeated customer_id handled, not dropped
prof = pd.read_csv(out01 / "customer_id_profile.csv")
cl1 = pd.read_csv(out01 / "clean_table.csv")
ok08 = (len(cl1) == 160 and cl1.customer_id.nunique() == 8 and bool((prof.n_rows == 20).all())
        and int((prof.n_distinct_contracts > 1).sum()) == 8 and s["rows_rejected"] == 0)
record("T08", "Repeated customer_id profiled, rows retained",
       "Pipeline reports that customer_id is not unique (8 IDs x 20 rows, each ID with >1 contract) and keeps all 160 rows instead of de-duplicating.",
       f"clean rows={len(cl1)}, unique ids={cl1.customer_id.nunique()}, rows per id={sorted(prof.n_rows.unique().tolist())}, "
       f"ids with >1 contract={int((prof.n_distinct_contracts > 1).sum())}, exact duplicate rows={int(cl1.drop(columns='row_id').duplicated().sum())}",
       ok08,
       ["T08 evidence - customer_id_profile.csv", prof.to_string(index=False)])

# =============================================================== T09 features/target separation
Xtr, Xte = pd.read_csv(out01 / "X_train.csv"), pd.read_csv(out01 / "X_test.csv")
ytr, yte = pd.read_csv(out01 / "y_train.csv"), pd.read_csv(out01 / "y_test.csv")
forbidden = {"customer_id", "row_id", "source_line", "churn", "split"}
clean_full = pd.read_csv(out01 / "clean_table.csv")
plan_tr, plan_te = plan[plan.split == "train"], plan[plan.split == "test"]
# rows in X/y files follow split_plan.csv order; verify against the clean table values
lk = clean_full.set_index("row_id")
align_tr = bool((lk.loc[plan_tr.row_id, "tenure_months"].values == Xtr["tenure_months"].values).all()
                and (lk.loc[plan_tr.row_id, "churn"].values == ytr["churn"].values).all())
align_te = bool((lk.loc[plan_te.row_id, "tenure_months"].values == Xte["tenure_months"].values).all()
                and (lk.loc[plan_te.row_id, "churn"].values == yte["churn"].values).all())
c9 = {
    "no identifier/target columns in X_train/X_test": not (forbidden & (set(Xtr.columns) | set(Xte.columns))),
    "y files contain only the churn column": list(ytr.columns) == ["churn"] == list(yte.columns),
    "X/y row counts match (120/40)": (len(Xtr), len(ytr), len(Xte), len(yte)) == (120, 120, 40, 40),
    "X/y rows align with split_plan.csv and clean_table.csv": align_tr and align_te,
    "feature set = 3 numeric + 3 contract indicators": list(Xtr.columns) == ["tenure_months", "monthly_charge", "tickets"] + ohe,
    "original column names preserved in clean_table.csv": list(clean_full.columns) == ["row_id"] + ch.REQUIRED_COLUMNS,
}
record("T09", "Target and feature separation",
       "churn is the target (y_*.csv only); customer_id/row_id are excluded from X_train/X_test; X, y and split_plan.csv rows align; clean_table.csv keeps the 6 original column names (+ row_id).",
       f"X_train cols={list(Xtr.columns)}; y cols={list(ytr.columns)}; rows X/y train={len(Xtr)}/{len(ytr)}, test={len(Xte)}/{len(yte)}; "
       f"failed_checks={[k for k, v in c9.items() if not v]}",
       all(c9.values()),
       ["T09 evidence", "X_train columns: " + str(list(Xtr.columns)), "y_train columns: " + str(list(ytr.columns)),
        "clean_table.csv columns: " + str(list(clean_full.columns))] + [f"  {'OK ' if v else 'BAD'} {k}" for k, v in c9.items()])

# =============================================================== write results (template columns)
df = pd.DataFrame(results).sort_values("test_id")
df.to_csv(VAL / "validation_results.csv", index=False, quoting=csv.QUOTE_ALL)
print(df[["test_id", "test_case", "pass_fail"]].to_string(index=False))
print("\nPassed:", (df.pass_fail == "PASS").sum(), "of", len(df))
if (df.pass_fail != "PASS").any():
    raise SystemExit(1)
