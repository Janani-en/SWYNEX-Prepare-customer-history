# Swynex Data Science Internship - Task 01: Prepare Customer History

> **All data is synthetic / fictional practice data** (`practice-data.csv`, supplied with the task) plus clearly named synthetic
> test files (`validation/synthetic_inputs/SYNTHETIC_*.csv`). No real customer records, credentials or confidential files are included.

**Responsibility (task brief):** inspect missing values and encode contract type without leakage.
**Deliverables:** clean table, split plan, validation evidence, README, original-to-output workflow.

## 1. Headline results (every number below was produced by running the code - see `logs/execution_log.txt`)

| Finding | Result |
|---|---|
| Input | `practice-data.csv`: 160 rows x 6 fields (`customer_id, tenure_months, monthly_charge, tickets, contract, churn`) |
| Missing values | **0 missing cells** in every field (verified two independent ways, test T07). Policy for other files: report + quarantine, never impute |
| Rows cleaned / rejected | 160 / 0. No original record was deleted or altered |
| **Repeated `customer_id`** | **Only 8 distinct IDs; each appears exactly 20 times** (so IDs are *not* unique keys) |
| **Split** | **`GroupShuffleSplit`, group = `customer_id`, seed 42: 120 train rows (6 IDs) / 40 test rows (2 IDs). 0 IDs in both partitions** |
| Test IDs | CUSTOMER-002, CUSTOMER-006 |
| Churn rate (all / train / test) | 20.0% / 19.2% / 22.5% (not stratified - see section 6) |
| Contract encoding | sklearn `OneHotEncoder`, fitted on the 120 train rows only: `contract_Annual`, `contract_Monthly`, `contract_Quarterly` |
| Target / features | Target `churn`; features = `tenure_months, monthly_charge, tickets` + 3 contract indicators. `customer_id` and `row_id` are excluded |
| Validation | **9 of 9 tests PASS** (T01-T09), plus a mutation check showing the leakage checks can fail |

## 2. Why repeated customer IDs matter (and what changed vs. the earlier version)

The first version of this project split **rows** at random (stratified on churn). Because every one of the 8 IDs has 20 rows, that split put
**all 8 IDs into both train and test**. If an ID represents one customer, the model could learn that customer's pattern from the training rows and
be scored on the same customer's other rows, which makes test performance look better than it would be for genuinely new customers (leakage).

This version therefore:

* does **not** assume IDs are unique - it profiles them (`outputs/customer_id_profile.csv`) and keeps every row (no de-duplication);
* treats `customer_id` as the customer (group) and uses `GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)`, so **all rows of an ID are on one side only**;
* enforces this in code: `assert_no_group_overlap` raises `GroupLeakageError` if any ID is in both partitions.

Honest caveat about the data: within one ID the `contract`, `tenure_months`, `monthly_charge` and `churn` values all vary (each ID has all 3 contract types
and both churn values), so the file does not look like "one row per customer". It may be repeated snapshots of a customer, or just an artefact of how the
synthetic data was generated; **this cannot be determined from the file alone**. The grouped split is the conservative choice: it is leakage-safe under either interpretation.

Consequences of having only 8 groups:

* `test_size=0.2` applies to **groups** (`ceil(0.2 x 8) = 2` test IDs), so the test set is 40 rows = **25%** of the data, not exactly 20%.
* `GroupShuffleSplit` cannot stratify on churn, so train/test churn rates differ slightly (19.2% vs 22.5%).
* Any later test metric rests on just **2 customers** and will be extremely noisy.
* The result depends on the seed (a different seed picks different test IDs; test T05). The seed 42 was fixed in advance and not tuned.

## 3. Original-to-output workflow

```
original_inputs/practice-data.csv   (never modified; SHA-256 verified in T06 against SHA256SUMS.txt)
        |  load_raw: read every field as text (nothing silently coerced)
        v
mark_missing: trim whitespace; blank / NA / N/A / null / none -> flagged missing (never imputed)
        |--> outputs/missing_value_report.csv
        v
clean: rule checks (type, integer, non-negative, churn in {0,1}, contract in allowed list, ID pattern)
        |--> outputs/rejected_rows.csv  (violating rows quarantined with reasons, not repaired)
        v
outputs/clean_table.csv   (160 rows; the 6 original columns with original names + row_id)
        |  split_data: GroupShuffleSplit on customer_id, seed 42 --> outputs/split_plan.csv, split_plan_by_customer.csv, split_plan.md
        |  assert_no_group_overlap (raises if an ID is on both sides)
        v
   TRAIN rows ---- fit_encoder: OneHotEncoder fitted on `contract` of TRAIN only --> contract_encoder.joblib, encoder_categories.json
        |                              |
        v                              v
 X_train.csv / y_train.csv     transform(TEST rows with the same fitted encoder) --> X_test.csv / y_test.csv
```

## 4. Folder contents

| Path | Purpose |
|---|---|
| `original_inputs/` | Untouched originals: `practice-data.csv`, `data-dictionary.csv`, `validation-template.csv`, and the 3 PDFs (task brief, learning guide, submission checklist). `SHA256SUMS.txt` holds their hashes |
| `customer_history.py` | Pipeline module (load, missing-value inspection, cleaning, grouped split, encoder) |
| `run_pipeline.py` | Runs the pipeline on the original input and writes `outputs/` |
| `run_validation.py` | Runs validation tests T01-T09, writes `validation/` |
| `run_mutation_check.py` | Shows the leakage check detects a row-level split (in memory only) |
| `run_all.py` | Runs all three and writes `logs/execution_log.txt` |
| `requirements.txt` | Python dependencies |
| `outputs/clean_table.csv` | **Clean customer dataset** (160 rows; `contract` kept as readable text; `row_id` added) |
| `outputs/split_plan.md`, `split_plan.csv`, `split_plan_by_customer.csv` | **Split plan** (method, parameters, per-ID and per-row train/test assignment) |
| `outputs/X_train.csv`, `X_test.csv`, `y_train.csv`, `y_test.csv` | Model-ready features / target. Rows follow `split_plan.csv` order (filter `split == train` / `test`) |
| `outputs/contract_encoder.joblib`, `encoder_categories.json` | The fitted encoder and what it learned (`fitted_on_rows` = 120, `fitted_on_split` = train) |
| `outputs/missing_value_report.csv`, `rejected_rows.csv`, `customer_id_profile.csv`, `run_summary.json` | Missing counts, quarantined rows (none for the real data), per-ID profile, run summary incl. input SHA-256 |
| `validation/validation_results.csv` | **Validation results** (same columns as `validation-template.csv`, extended to T09) |
| `validation/evidence/` | One evidence text file per test (actual printed output) + the mutation-check evidence |
| `validation/synthetic_inputs/` | Synthetic test inputs labeled `SYNTHETIC_*` |
| `validation/runs/` | Full pipeline outputs produced by each validation run |
| `logs/execution_log.txt` | Timestamped log of the final run: versions, exit codes, all printed results |

## 5. Setup and how to reproduce

Tested with Python 3.13, pandas 3.0.5, scikit-learn 1.9.1 (Linux). `requirements.txt` lists minimum versions. No network, accounts or credentials needed.

```bash
pip install -r requirements.txt
python run_all.py          # runs everything, writes logs/execution_log.txt; exit code 0 = all succeeded
# or individually:
python run_pipeline.py     # creates outputs/
python run_validation.py   # creates validation/validation_results.csv and evidence/ (exit code 1 if any test fails)
python run_mutation_check.py
```
Run from the project root. The split is reproducible: fixed seed 42, and T05 shows a re-run gives an identical split while seed 7 gives different test IDs.

## 6. Steps, decisions and assumptions

1. **Inspect missing values.** All fields are read as text, whitespace is trimmed, blank/`NA`-style tokens are flagged. The real file has none. For other inputs, rows with missing values are **reported and quarantined, never silently imputed** (learning-guide rule).
2. **Clean.** Documented constraints: `customer_id` matches `CUSTOMER-<digits>`; `tenure_months` and `tickets` are non-negative integers; `monthly_charge` is numeric and non-negative; `churn` is 0 or 1; `contract` is Monthly, Quarterly or Annual (case/space variants normalised, e.g. ` monthly ` -> `Monthly`). Every real row passed, so the clean table has the same values as the input.
3. **Split before any learned step**, grouped by `customer_id` (section 2).
4. **Encode `contract`.** It is nominal (no natural order) so it is one-hot encoded with sklearn `OneHotEncoder(handle_unknown="ignore")`, **fitted on train rows only**; `fit_encoder` raises `LeakageError` if it is given any test rows. A contract unseen in train becomes an all-zero indicator row rather than creating a column from test data (shown in T04 with a synthetic example; unseen rows in the real test set: 0).
5. **Target and features.** `churn` is the target (`y_*.csv`). `customer_id`, `row_id` and `churn` are never in `X_*.csv`.
6. **No scaling or other fitted transforms** were applied; the task does not require them and each would need the same train-only treatment.

## 7. Validation summary

Results are computed from observed output, not hard-coded; the full expected / observed / pass-fail / evidence text is in `validation/validation_results.csv`.

| ID | Case | Result | Evidence |
|---|---|---|---|
| T01 | Normal input (real data) | PASS | `validation/evidence/T01_normal_input.txt` |
| T02 | Missing or empty input (synthetic file with 5 blanks; header-only file) | PASS | `.../T02_missing_or_empty_input.txt` |
| T03 | Constraint violation (6 synthetic rule-breaking rows + 1 control) | PASS | `.../T03_constraint_violation.txt` |
| T04 | Leakage-free contract encoding | PASS | `.../T04_leakage-free_contract_encoding.txt` |
| T05 | Grouped split integrity and reproducibility (incl. row-level negative control) | PASS | `.../T05_grouped_split_integrity_and_reproducibility.txt` |
| T06 | Original input files preserved | PASS | `.../T06_original_input_files_preserved.txt` |
| T07 | Missing-value inspection cross-check | PASS | `.../T07_missing-value_inspection_cross-check.txt` |
| T08 | Repeated customer_id profiled, rows retained | PASS | `.../T08_repeated_customer_id_profiled_rows_retained.txt` |
| T09 | Target and feature separation | PASS | `.../T09_target_and_feature_separation.txt` |

The three cases required by the template are T01 (normal), T02 (missing/empty) and T03 (constraint violation); T04-T09 are additional checks.
**Do the tests actually test anything?** `run_mutation_check.py` swaps the grouped split for the original row-level split in memory: all 8 of 8 IDs then appear in both partitions and the check reports it
(`validation/evidence/MUT_row_level_split_detected.txt`). While revising the project I also ran the full validation suite once against that row-level mutant: T01, T04, T05 and T09 failed, as they should; the code was then restored and all 9 passed.

## 8. Limitations

* **Tiny group count:** 8 customer IDs -> 2 test customers. Test metrics will be very noisy; train/test churn rates are not balanced by design (no stratification).
* **Test share is 25%, not 20%,** because the fraction is applied to groups.
* **ID semantics unknown:** whether `customer_id` is one real customer cannot be proven from the data; I assumed yes (conservative). If IDs were meaningless labels, a row-level split would be acceptable but the grouped split is still valid.
* **One-hot columns are fully expanded** (3 columns); a linear model should drop one to avoid collinearity.
* `data-dictionary.csv` gives one example per field and describes units only as "fictional practice value", so no unit conversions were applied.
* Synthetic test files are small hand-built examples for validation only, not part of the analysis dataset.
* The validation suite is a custom script, not pytest. No model was trained (not part of this task).
* Hosting / repository links (checklist item) depend on where you upload this folder - not something the code can do.

## 9. Submission checklist self-check (original checklist PDF)

| Checklist item | Status |
|---|---|
| Clean table and split plan present | Yes: `outputs/clean_table.csv`, `outputs/split_plan.md` |
| Working files open; inputs/outputs identifiable | Yes: all CSV/JSON/MD/TXT files load; `original_inputs/` vs `outputs/` vs `validation/` |
| README describes tools, steps, assumptions, limitations | Yes (this file) |
| Missing values inspected; contract encoded without leakage | Yes (T01, T04, T07) |
| At least three validation cases with expected / observed / evidence | Yes (9 cases) |
| Inputs, assumptions, setup, limitations documented | Yes (sections 5, 6, 8) |
| No passwords, API keys, real customer records | Yes; all data synthetic |
| Repository / shared links work | **To do by you** after uploading |
| Logs readable; sample data labeled synthetic | Yes: `logs/execution_log.txt`, `validation/evidence/`, `SYNTHETIC_*` file names |
