"""Phase 2 material for the live demo, written to phase2_builtin.json:

  oracle     what the true risk of a synthetic Afghan woman needs: P(first-visit pattern | outcome) among
             the 499 held-out Brazilian women (all four findings, and without the risk factor), log M and
             the published log adjusted odds ratios
  cohorts    the four synthetic Afghan cohorts of the Colab run (test A and B, 50,000 women each; local
             record pools A and B, 20,000 each), packed four bytes per woman
  lr_local, lr_update
             the two Step C logistic regressions, fitted exactly as in the main notebook on its first
             1,200-record local sample (pool A, repeat 0)
  reference  metrics computed here, against which the page's JavaScript is tested

Run inside the project folder: python demo/source/build_phase2_assets.py
(it reads results/, data/brazil_ectopic.xlsx and code/; other locations can be given as arguments:
 <results folder> <brazil_ectopic.xlsx> <code folder>). Needs no PyTorch.
"""
import base64
import json
import os
import sys
import types

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
RES = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "results")
XLSX = sys.argv[2] if len(sys.argv) > 2 else os.path.join(ROOT, "data", "brazil_ectopic.xlsx")
CODE = sys.argv[3] if len(sys.argv) > 3 else os.path.join(ROOT, "code")
sys.path.insert(0, CODE)
import ep_synth as S  # noqa: E402
from ep_study import (HIST_CAT, HIST_NUM, INCONCLUSIVE_TVUS, SHARED_CAT, history_constants, load_brazil,  # noqa: E402
                      logit_of, metrics, oracle_logit, oracle_prob, pattern_tables)

COLS = SHARED_CAT + HIST_NUM + HIST_CAT + ["ectopic"]
br = load_brazil(XLSX)
br_dev, br_test = train_test_split(br, test_size=0.2, stratify=br.ectopic, random_state=2026)
br_dev, br_test = br_dev.reset_index(drop=True), br_test.reset_index(drop=True)
SYN = types.SimpleNamespace(_sample_cases=S._sample_cases, _sample_controls=S._sample_controls, risk_score=S.risk_score)
TABLES = pattern_tables(br_test)
CONSTS = history_constants(SYN)
print("log M", CONSTS["log_m"], "q1", CONSTS["q1"], "q0", CONSTS["q0"])

# ---- oracle tables, indexed like the page: pattern4 = ((risk*4+symptoms)*7+tvus)*3+hcg, pattern3 = (symptoms*7+tvus)*3+hcg
p4 = [[0.0] * 168 for _ in range(2)]
p3 = [[0.0] * 84 for _ in range(2)]
for y in (0, 1):
    for (r, s, t, h), v in TABLES["prob4"][y].items():
        p4[y][((r * 4 + s) * 7 + t) * 3 + h] = float(v)
    for (s, t, h), v in TABLES["prob3"][y].items():
        p3[y][(s * 7 + t) * 3 + h] = float(v)
oracle = {"p4": p4, "p3": p3, "log_m": float(CONSTS["log_m"]), "q1": float(CONSTS["q1"]), "q0": float(CONSTS["q0"]),
          "beta": {k: float(v) for k, v in S.BETA.items()}}

# ---- cohorts, packed: bit 0 risk, 1-2 symptoms, 3-5 tvus, 6-7 hcg, 8-13 age-17, 14-18 gravidity, 19-23 parity,
#      24 abortion, 25 surgery, 26 previous EP, 27 residence, 28-29 occupation, 30 ectopic
SHIFTS = [("risk", 0, 1), ("symptoms", 1, 2), ("tvus", 3, 3), ("hcg", 6, 2), ("age", 8, 6), ("gravidity", 14, 5),
          ("parity", 19, 5), ("abortion_hx", 24, 1), ("surgery_hx", 25, 1), ("prior_ep", 26, 1), ("residence", 27, 1),
          ("occupation", 28, 2), ("ectopic", 30, 1)]
cohorts, frames = {}, {}
for key, prev in (("A_test", 0.085), ("B_test", 0.15), ("A_pool", 0.085), ("B_pool", 0.15)):
    d = pd.read_csv(os.path.join(RES, f"synthetic_afghan_{key}.csv"))[COLS]
    frames[key] = d
    word = np.zeros(len(d), dtype=np.uint32)
    for col, shift, bits in SHIFTS:
        v = d[col].to_numpy().astype(np.int64) - (17 if col == "age" else 0)
        assert v.min() >= 0 and v.max() < 2 ** bits, (key, col)
        word |= (v.astype(np.uint32) << shift)
    cohorts[key] = {"prev": prev, "n": int(len(d)), "b64": base64.b64encode(word.astype("<u4").tobytes()).decode()}

# ---- Step C logistic regressions on the first local sample (pool A, 1,200 records, repeat 0)
ALL_CAT = SHARED_CAT + HIST_CAT
local = frames["A_pool"].sample(1200, random_state=0).reset_index(drop=True)
lr_coef = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "demo_assets.json")))["lr"]

def p1_lr_logit(d):
    c = lr_coef["coef"]
    z = (lr_coef["intercept"] + np.take(c["risk"], d.risk) + np.take(c["symptoms"], d.symptoms)
         + np.take(c["tvus"], d.tvus) + np.take(c["hcg"], d.hcg))
    return logit_of(1 / (1 + np.exp(-z)))                       # as the notebook: probability, clipped, back to logit

def export_lr(pipe, num, cats, with_p1):
    ct, lr = pipe[0], pipe[-1]
    coef = lr.coef_[0]
    sc = ct.named_transformers_["num"]
    oh = ct.named_transformers_["oh"]
    out = {"intercept": float(lr.intercept_[0]),
           "num": {"vars": num, "mean": sc.mean_.tolist(), "scale": sc.scale_.tolist(), "coef": coef[:len(num)].tolist()},
           "cat": [], "p1": None}
    k = len(num)
    for var, cats_v in zip(cats, oh.categories_):
        out["cat"].append({"var": var, "cats": [int(c) for c in cats_v], "coef": coef[k:k + len(cats_v)].tolist()})
        k += len(cats_v)
    if with_p1:
        out["p1"] = float(coef[k])
        k += 1
    assert k == len(coef)
    return out

ct_l = ColumnTransformer([("num", StandardScaler(), HIST_NUM), ("oh", OneHotEncoder(handle_unknown="ignore"), ALL_CAT)])
m_local = make_pipeline(ct_l, LogisticRegression(C=1.0, max_iter=5000)).fit(local[HIST_NUM + ALL_CAT], local.ectopic)
Xu = local[HIST_NUM + HIST_CAT].assign(p1_logit=p1_lr_logit(local))
ct_u = ColumnTransformer([("num", StandardScaler(), HIST_NUM), ("oh", OneHotEncoder(handle_unknown="ignore"), HIST_CAT),
                          ("p1", "passthrough", ["p1_logit"])])
m_update = make_pipeline(ct_u, LogisticRegression(C=1.0, max_iter=5000)).fit(Xu, local.ectopic)
lr_local = export_lr(m_local, HIST_NUM, ALL_CAT, False)
lr_update = export_lr(m_update, HIST_NUM, HIST_CAT, True)

# ---- reference metrics on the two test cohorts
ref = {}
for key, prev in (("A_test", 0.085), ("B_test", 0.15)):
    d = frames[key]
    y = d.ectopic.to_numpy()
    inc = d.tvus.isin(INCONCLUSIVE_TVUS).to_numpy()
    preds = {"True risk": oracle_prob(oracle_logit(d, prev, TABLES, CONSTS, SYN, True)),
             "True risk, first-visit findings only": oracle_prob(oracle_logit(d, prev, TABLES, CONSTS, SYN, False)),
             "Logistic regression": 1 / (1 + np.exp(-(lr_coef["intercept"] + np.take(lr_coef["coef"]["risk"], d.risk)
                                                     + np.take(lr_coef["coef"]["symptoms"], d.symptoms)
                                                     + np.take(lr_coef["coef"]["tvus"], d.tvus)
                                                     + np.take(lr_coef["coef"]["hcg"], d.hcg))))}
    if key == "A_test":
        preds["Logistic regression, local"] = m_local.predict_proba(d[HIST_NUM + ALL_CAT])[:, 1]
        preds["Logistic regression, update"] = m_update.predict_proba(d[HIST_NUM + HIST_CAT].assign(p1_logit=p1_lr_logit(d)))[:, 1]
    ref[key] = {name: metrics(y, p, inc) for name, p in preds.items()}
    ref[key]["first20"] = {name: [float(v) for v in p[:20]] for name, p in preds.items()}
    for name, m in ref[key].items():
        if name != "first20":
            print(key, f"{name:40s}", m)

out = {"oracle": oracle, "cohorts": cohorts, "lr_local": lr_local, "lr_update": lr_update,
       "lr_trained_on": "synthetic Afghan pool A, first 1,200-record local sample (repeat 0), as in Step C",
       "reference": ref}
path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "phase2_builtin.json")
json.dump(out, open(path, "w"), separators=(",", ":"))
print("wrote", path, round(os.path.getsize(path) / 1048576, 2), "MB")
