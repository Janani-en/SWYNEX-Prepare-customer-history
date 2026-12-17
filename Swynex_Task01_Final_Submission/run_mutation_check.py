"""Sensitivity check: prove the leakage checks can FAIL. Temporarily swaps the grouped split for a
row-level split (the original design) in memory only (no source file is changed) and shows the
pipeline summary reports shared customer_ids. Writes validation/evidence/MUT_row_level_split_detected.txt"""
import json
import tempfile
from pathlib import Path

import pandas as pd
from sklearn.model_selection import ShuffleSplit

import customer_history as ch

ROOT = Path(__file__).parent


def row_level_split(clean_df, test_size=ch.TEST_SIZE, seed=ch.SEED, group_col=ch.GROUP_COL):
    _, te = next(ShuffleSplit(n_splits=1, test_size=test_size, random_state=seed).split(clean_df))
    out = clean_df.copy()
    out["split"] = "train"
    out.iloc[te, out.columns.get_loc("split")] = "test"
    return out                                     # no group guard: this is the bug being simulated


good = ch.split_data
ch.split_data = row_level_split
with tempfile.TemporaryDirectory() as tmp:
    s = ch.run(ROOT / "original_inputs" / "practice-data.csv", tmp)
ch.split_data = good
detected = s["ids_in_both_train_and_test"] > 0
lines = ["MUTATION CHECK (in-memory only): grouped split replaced by row-level ShuffleSplit",
         f"customer_ids in both train and test under the mutant: {s['ids_in_both_train_and_test']} of {s['unique_customer_ids']}",
         f"leakage detected by pipeline summary: {detected}",
         "Restored grouped split on the same data: ids_in_both_train_and_test = "
         + str(ch.run(ROOT / 'original_inputs' / 'practice-data.csv', tempfile.mkdtemp())["ids_in_both_train_and_test"])]
(ROOT / "validation" / "evidence" / "MUT_row_level_split_detected.txt").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
raise SystemExit(0 if detected else 1)
