"""
Phase 1 data (public Brazilian cohort) and the synthetic Afghan cohort for the simulated Phase 2.
Torch-free, so every function here can be tested without a GPU.
"""
import hashlib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, brier_score_loss
from scipy.stats import rankdata
from scipy.special import expit

BRAZIL_URL = "https://dataverse.harvard.edu/api/access/datafile/5370460?format=original"
BRAZIL_MD5 = "7c5db67e1f9c33c686c8d5bd00d38483"

RISK = ["No", "Yes"]
SYMPTOMS = ["Asymptomatic", "Bleeding", "Pain", "Pain and Bleeding"]
TVUS = ["Intrauterine pregnancy", "Normal", "Free-fluid", "Adnexal mass", "Free-fluid with adnexal mass",
        "Ectopic gestational sac (E-GS)", "Ectopic fetal cardiac activity (E-FCA)"]
HCG = ["reagent", "<2000", "≥2000"]          # qualitative test only, measured <2000, measured >=2000
INCONCLUSIVE_TVUS = [1, 2, 3]                     # Normal, Free-fluid, Adnexal mass (as in Phase 1)

SHARED_CAT = ["risk", "symptoms", "tvus", "hcg"]
SHARED_CARDS = [2, 4, 7, 3]
HIST_NUM = ["age", "gravidity", "parity"]
HIST_CAT = ["abortion_hx", "surgery_hx", "prior_ep", "residence", "occupation"]
HIST_CARDS = [2, 2, 2, 2, 3]


def md5(path):
    return hashlib.md5(open(path, "rb").read()).hexdigest()


def load_brazil(path):
    """First-visit variables of the 2,495 women (sheet 'Cases by patients')."""
    raw = pd.read_excel(path, sheet_name="Cases by patients")
    s = lambda c: raw[c].astype(str).str.strip()
    df = pd.DataFrame({
        "risk": s("Risk factor").map({v: i for i, v in enumerate(RISK)}),
        "symptoms": s("Consultation 1 (S&S)").map({v: i for i, v in enumerate(SYMPTOMS)}),
        "tvus": s("TVUS 1 findings").map({v: i for i, v in enumerate(TVUS)}),
        "hcg": s("Threshold (trinary)").map({v: i for i, v in enumerate(HCG)}),
        "ectopic": (s("Binary Outcome").str.lower() == "ectopic").astype(int),
    })
    if df.isna().any().any():
        bad = df.columns[df.isna().any()].tolist()
        raise ValueError(f"Unexpected category in columns {bad}")
    return df.astype(int)


# ----------------------------------------------------------------------------------
# Pattern tables: P(first-visit pattern | outcome) in the Brazilian data
# ----------------------------------------------------------------------------------
def pattern_tables(br):
    """Pattern probabilities given the outcome in the Brazilian data, with all four first-visit
    variables (prob4) and without the risk factor (prob3)."""
    keys4 = SHARED_CAT
    keys3 = ["symptoms", "tvus", "hcg"]
    n = {1: int(br.ectopic.sum()), 0: int((1 - br.ectopic).sum())}
    out = {"n1": n[1], "n0": n[0]}
    for name, keys in (("prob4", keys4), ("prob3", keys3)):
        c = br.groupby(keys + ["ectopic"]).size().unstack(fill_value=0)
        for col in (0, 1):
            if col not in c.columns:
                c[col] = 0
        out[name] = {y: c[y] / n[y] for y in (0, 1)}
    return out


def _lookup(table, df, keys):
    idx = pd.MultiIndex.from_frame(df[keys])
    return table.reindex(idx).fillna(0.0).to_numpy()


def shared_likelihood(df, tables, y, q=None):
    """P(observed first-visit pattern | outcome y).
    q = P(previous EP | y) under the Kabul generator. If q is given, the history block is treated as
    unobserved (Phase 1 inputs only); otherwise each woman's own previous-EP status is used.
    A previous EP forces risk = Yes, so for such women the risk factor carries no information."""
    p4 = _lookup(tables["prob4"][y], df, SHARED_CAT)
    p3 = _lookup(tables["prob3"][y], df, ["symptoms", "tvus", "hcg"])
    risk_yes = df["risk"].to_numpy() == 1
    if q is None:
        prior = df["prior_ep"].to_numpy() == 1
        return np.where(prior, p3, p4)
    return p4 * (1 - q) + np.where(risk_yes, p3 * q, 0.0)


def history_constants(synth, n=2_000_000, seed=12345):
    """log M = log E_0[exp(beta.z)] and P(previous EP | outcome) under the Kabul generator."""
    rng = np.random.default_rng(seed)
    pool = synth._sample_controls(n, rng)
    w = np.exp(synth.risk_score(pool))
    prior = pool["prior_ep"].to_numpy()
    return {"log_m": float(np.log(w.mean())), "q1": float((w * prior).sum() / w.sum()), "q0": float(prior.mean())}


# ----------------------------------------------------------------------------------
# Synthetic Afghan first-visit cohort
# ----------------------------------------------------------------------------------
def make_afghan_cohort(n, prevalence, seed, br, synth):
    """n consecutive first-visit women, a share `prevalence` with EP.
    Shared Phase 1 findings: drawn from the source Brazilian women (`br`; the study passes the 499
    held-out test women, whom no Phase 1 model saw) with the same outcome.
    Kabul history variables: drawn from the Atta generator (`synth` = the ep_synth module or namespace)
    for cases or controls. The two blocks are linked through the outcome only (conditional
    independence), except that a previous EP forces the risk factor to Yes, as in the Brazilian
    definition of a risk factor."""
    rng = np.random.default_rng(seed)
    n_ep = int(rng.binomial(n, prevalence))
    hist = pd.concat([synth._sample_cases(n_ep, rng), synth._sample_controls(n - n_ep, rng)], ignore_index=True)
    br1 = br[br.ectopic == 1][SHARED_CAT].to_numpy()
    br0 = br[br.ectopic == 0][SHARED_CAT].to_numpy()
    shared = np.vstack([br1[rng.integers(0, len(br1), n_ep)], br0[rng.integers(0, len(br0), n - n_ep)]])
    df = pd.concat([pd.DataFrame(shared, columns=SHARED_CAT), hist], axis=1)
    df["risk"] = np.where(df["prior_ep"] == 1, 1, df["risk"])
    df["ectopic"] = np.r_[np.ones(n_ep, int), np.zeros(n - n_ep, int)]
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    cols = SHARED_CAT + HIST_NUM + HIST_CAT + ["ectopic"]
    return df[cols].astype(int)


def oracle_logit(df, prevalence, tables, consts, synth, use_history=True):
    """True log-odds of EP in a synthetic Afghan cohort with the given prevalence.
    use_history=False: the best possible model that sees only the Phase 1 inputs."""
    base = np.log(prevalence / (1 - prevalence))
    with np.errstate(divide="ignore"):
        if use_history:
            llr = np.log(shared_likelihood(df, tables, 1)) - np.log(shared_likelihood(df, tables, 0))
            return base + llr + synth.risk_score(df) - consts["log_m"]
        llr = (np.log(shared_likelihood(df, tables, 1, q=consts["q1"]))
               - np.log(shared_likelihood(df, tables, 0, q=consts["q0"])))
        return base + llr


def oracle_prob(logit):
    return expit(logit)


# ----------------------------------------------------------------------------------
# Lookup-table model with back-off (classic Phase 1 baseline)
# ----------------------------------------------------------------------------------
class LookupTable:
    """Observed EP rate per pattern, shrunk towards coarser patterns:
    (risk, symptoms, tvus, hcg) -> (risk, symptoms, tvus) -> (tvus) -> overall."""
    LEVELS = [["tvus"], ["risk", "symptoms", "tvus"], ["risk", "symptoms", "tvus", "hcg"]]

    def __init__(self, alpha=2.0):
        self.alpha = alpha

    def fit(self, df):
        self.overall = float(df.ectopic.mean())
        self.tables = []
        for keys in self.LEVELS:
            g = df.groupby(keys).ectopic.agg(["sum", "count"])
            self.tables.append((keys, g))
        return self

    def predict_proba(self, df):
        p = np.full(len(df), self.overall)
        for keys, g in self.tables:
            idx = pd.MultiIndex.from_frame(df[keys]) if len(keys) > 1 else pd.Index(df[keys[0]])
            s = g["sum"].reindex(idx).to_numpy()
            c = g["count"].reindex(idx).to_numpy()
            s = np.nan_to_num(s)
            c = np.nan_to_num(c)
            p = (s + self.alpha * p) / (c + self.alpha)
        return p


# ----------------------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------------------
def r4(x):
    return None if x is None or (isinstance(x, float) and not np.isfinite(x)) else round(float(x), 4)


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def logit_of(p):
    return _logit(p)


def calibration(y, p):
    """Observed/expected ratio, calibration slope and calibration-in-the-large intercept."""
    lp = _logit(p)
    slope = LogisticRegression(C=1e6, max_iter=5000).fit(lp.reshape(-1, 1), y).coef_[0, 0]
    # intercept with the slope fixed at 1 (Newton iterations on one parameter)
    a = 0.0
    for _ in range(50):
        q = expit(lp + a)
        grad = np.sum(y - q)
        hess = np.sum(q * (1 - q))
        step = grad / max(hess, 1e-12)
        a += step
        if abs(step) < 1e-10:
            break
    return {"o_e": float(y.mean() / p.mean()), "cal_slope": float(slope), "cal_intercept": float(a)}


def metrics(y, p, subgroup=None):
    out = {"auroc": roc_auc_score(y, p), "brier": brier_score_loss(y, np.clip(p, 0, 1))}
    out.update(calibration(y, p))
    if subgroup is not None:
        out["auroc_inconclusive"] = roc_auc_score(y[subgroup], p[subgroup])
    return {k: r4(v) for k, v in out.items()}


def auc_rank(y, p):
    r = rankdata(p)
    n1 = y.sum()
    n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def paired_bootstrap(y, preds, ref=None, B=1000, seed=0, subgroup=None):
    """95% CIs for AUROC (and for the difference from `ref`) with the same resamples for every model."""
    rng = np.random.default_rng(seed)
    if subgroup is not None:
        y = y[subgroup]
        preds = {k: v[subgroup] for k, v in preds.items()}
    keys = list(preds)
    draws = {k: np.empty(B) for k in keys}
    for b in range(B):
        idx = rng.integers(0, len(y), len(y))
        yb = y[idx]
        if yb.min() == yb.max():
            for k in keys:
                draws[k][b] = np.nan
            continue
        for k in keys:
            draws[k][b] = auc_rank(yb, preds[k][idx])
    out = {}
    for k in keys:
        d = draws[k]
        res = {"ci_lo": r4(np.nanpercentile(d, 2.5)), "ci_hi": r4(np.nanpercentile(d, 97.5))}
        if ref is not None:
            diff = d - draws[ref]
            res.update(diff_lo=r4(np.nanpercentile(diff, 2.5)), diff_hi=r4(np.nanpercentile(diff, 97.5)))
        out[k] = res
    return out


def recalibrate(logit_local, y_local):
    """Logistic recalibration: new logit = a + b * old logit, fitted on local records."""
    lr = LogisticRegression(C=1e6, max_iter=5000).fit(logit_local.reshape(-1, 1), y_local)
    return float(lr.intercept_[0]), float(lr.coef_[0, 0])
