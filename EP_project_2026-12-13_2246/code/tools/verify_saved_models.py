"""Check the saved Phase 1 networks without PyTorch.

Rebuilds the predictions of the five trained networks for the 499 held-out Brazilian women from
results/phase1_models.pt (NumPy forward passes in np_models.py) and compares the test metrics with
results/phase1_test_results.csv from the Colab run. Also checks the Phase 1 logistic regression.

Run from anywhere:  python code/tools/verify_saved_models.py
Needs numpy, pandas, scipy, scikit-learn and openpyxl; no PyTorch and no GPU.
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path[:0] = [HERE, os.path.join(ROOT, "code")]
import np_models  # noqa: E402
import pt_reader  # noqa: E402
from ep_study import INCONCLUSIVE_TVUS, SHARED_CAT, load_brazil, metrics  # noqa: E402

br = load_brazil(os.path.join(ROOT, "data", "brazil_ectopic.xlsx"))
dev, test = train_test_split(br, test_size=0.2, stratify=br.ectopic, random_state=2026)
y = test.ectopic.to_numpy()
inc = test.tvus.isin(INCONCLUSIVE_TVUS).to_numpy()
xc = test[SHARED_CAT].to_numpy()

state = pt_reader.load(os.path.join(ROOT, "results", "phase1_models.pt"))
configs = json.load(open(os.path.join(ROOT, "results", "phase1_best_configs.json")))
reported = pd.read_csv(os.path.join(ROOT, "results", "phase1_test_results.csv")).set_index("model")
cols = ["auroc", "brier", "o_e", "cal_slope", "cal_intercept", "auroc_inconclusive"]

lr = make_pipeline(ColumnTransformer([("oh", OneHotEncoder(handle_unknown="ignore"), SHARED_CAT)]),
                   LogisticRegression(C=1.0, max_iter=5000)).fit(dev[SHARED_CAT], dev.ectopic)
preds = {arch: np_models.predict(arch, xc, state[arch], configs[arch]) for arch in configs}
preds["Logistic regression"] = lr.predict_proba(test[SHARED_CAT])[:, 1]

print(f"{len(test)} held-out women, {y.sum()} with ectopic pregnancy\n")
# Both sides are rounded to 4 decimals. The run used float32 on a GPU and this check uses float64, so a
# value lying on a rounding boundary can differ by 1 in the last digit.
worst = 0.0
for name, p in preds.items():
    got = metrics(y, p, inc)
    rep = reported.loc[name, cols]
    diff = max(abs(got[c] - rep[c]) for c in cols)
    worst = max(worst, diff)
    verdict = ("identical to 4 decimals" if diff < 1e-9 else
               "within 0.0001 (last-digit rounding)" if diff <= 1.01e-4 else "DIFFERS from the Colab run")
    print(f"{name:20s} " + "  ".join(f"{c} {got[c]:.4f}" for c in cols) + f"   {verdict}")
print("\nAll six models reproduce the reported test results" + (f" (largest difference {worst:.4f})." if worst <= 1.01e-4
      else "? No: some results differ."))
