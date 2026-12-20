"""Build demo_assets.json, everything the live demo needs, from the outputs of the Colab run.

  weights      the five trained networks (results/phase1_models.pt), float32, base64
  configs      their tuned settings (results/phase1_best_configs.json)
  lr           the Phase 1 logistic regression, refitted exactly as in the main notebook
  counts       women in the 2,495 Brazilian records with each exact first-visit pattern: [n, n with EP]

Run inside the project folder: python demo/source/export_demo_assets.py   (no PyTorch needed)
Then build_phase2_assets.py (the Phase 2 material) and build_demo.py (the page).
"""
import base64
import json
import os
import sys

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path[:0] = [os.path.join(ROOT, "code", "tools"), os.path.join(ROOT, "code")]
import pt_reader  # noqa: E402
from ep_study import SHARED_CAT, load_brazil  # noqa: E402

br = load_brazil(os.path.join(ROOT, "data", "brazil_ectopic.xlsx"))
dev, _ = train_test_split(br, test_size=0.2, stratify=br.ectopic, random_state=2026)

# trained networks
state = pt_reader.load(os.path.join(ROOT, "results", "phase1_models.pt"))
weights = {arch: {k: [list(v.shape), base64.b64encode(np.ascontiguousarray(v, dtype="<f4").tobytes()).decode()]
                  for k, v in sd.items() if v.dtype.kind == "f"}
           for arch, sd in state.items()}
configs = json.load(open(os.path.join(ROOT, "results", "phase1_best_configs.json")))

# logistic regression, as in the main notebook
lr = make_pipeline(ColumnTransformer([("oh", OneHotEncoder(handle_unknown="ignore"), SHARED_CAT)]),
                   LogisticRegression(C=1.0, max_iter=5000)).fit(dev[SHARED_CAT], dev.ectopic)
coef = lr[-1].coef_[0]
sizes = [len(c) for c in lr[0].named_transformers_["oh"].categories_]
assert sizes == [2, 4, 7, 3], sizes
parts = np.split(coef, np.cumsum(sizes)[:-1])
lr_out = {"intercept": float(lr[-1].intercept_[0]),
          "coef": {name: [float(v) for v in part] for name, part in zip(["risk", "symptoms", "tvus", "hcg"], parts)}}

# observed counts per pattern
g = br.groupby(SHARED_CAT).ectopic.agg(["count", "sum"])
counts = {"-".join(str(int(v)) for v in idx): [int(r["count"]), int(r["sum"])] for idx, r in g.iterrows()}

assets = {"weights": weights, "configs": configs, "lr": lr_out, "counts": counts}
out = os.path.join(HERE, "demo_assets.json")
json.dump(assets, open(out, "w"), separators=(",", ":"))
print(f"wrote {out}: {os.path.getsize(out) / 1048576:.2f} MB")
