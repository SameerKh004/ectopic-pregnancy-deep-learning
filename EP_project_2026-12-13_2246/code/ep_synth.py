"""
Synthetic Kabul ectopic pregnancy cohort generator.

Source: Atta N, Aram F, Naseri N, Sahak M. Risk factors for ectopic pregnancy:
a multi-center case control study. Research Square preprint, 2021.
doi:10.21203/rs.3.rs-136639/v1  (159 cases, 298 controls, five Kabul hospitals)

Design (case-control, as in the source study):
  * Controls (intrauterine pregnancy) are drawn from a control distribution f0 whose
    marginals match the published control figures.
  * Cases are drawn from f1(x) proportional to f0(x) * exp(beta . z(x)), where z(x) holds the
    variables of the published multivariable model and beta holds the published
    adjusted log odds ratios (Table 5). Rejection sampling makes the draws exact.
  * Under this construction the true risk model is exactly logistic with the
    published adjusted odds ratios, so the best achievable model (the oracle) is known.

Every patient in this file is synthetic. No real patient record is used.
"""
import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------------
# Published figures (counts reconciled with the paper's own percentages and ORs)
# ----------------------------------------------------------------------------------
PUBLISHED = {
    "n_cases": 159, "n_controls": 298,
    "age_mean": {"case": 27.9, "control": 26.4},
    "age_sd": {"case": 6.0, "control": 5.5},
    # age groups: <=25, 26-35, >=36 (controls n=294 with age recorded)
    "age_groups": {"case": (66, 75, 18), "control": (158, 117, 19)},
    "abortion": {"case": (52, 159), "control": (70, 298)},
    "surgery": {"case": (33, 159), "control": (34, 298)},
    "prior_ep": {"case": (5, 159), "control": (1, 298)},
    "gravidity_median_iqr": {"case": (4, 2, 6), "control": (3, 2, 5)},
    "parity_median_iqr": {"case": (2, 1, 4), "control": (2, 1, 3)},
    "occupation": {"case": (157, 1, 1), "control": (289, 7, 2)},  # housewife, employee, student
    "residence_kabul": (386, 457),
    "crude_or": {"abortion": (1.58, 1.03, 2.42), "surgery": (2.03, 1.20, 3.43),
                 "prior_ep": (9.64, 1.11, 83.2), "age_26_35": (1.53, 1.02, 2.30),
                 "age_36_plus": (2.26, 1.12, 4.59)},
    "adjusted_or": {"abortion": (1.57, 1.02, 2.42), "surgery": (1.94, 1.15, 3.30),
                    "prior_ep": (5.97, 0.65, 54.5), "age_26_35": (1.38, 0.90, 2.11),
                    "age_36_plus": (1.83, 0.88, 3.80)},
}

# True model: published adjusted odds ratios (Table 5)
BETA = {
    "abortion_hx": np.log(1.57),
    "surgery_hx": np.log(1.94),
    "prior_ep": np.log(5.97),
    "age_26_35": np.log(1.38),
    "age_36_plus": np.log(1.83),
}

# Control-distribution parameters (calibrated; see calibrate.py)
PARAMS = {
    # age = 17 + lognormal (fitted to control mean 26.4, SD 5.5), rounded to whole years, truncated at 50
    "age_mu": 2.11, "age_sigma": 0.56, "age_min": 17, "age_max": 50,
    # previous deliveries ~ Poisson(parity_rate * years since age 17)
    "parity_rate": 0.25,
    # P(any previous abortion): logistic in standardised age
    "abort_a0": -1.23, "abort_age": 0.47,
    # number of previous abortions given any: 1 + Poisson(abort_extra)
    "abort_extra": 0.35,
    # P(previous ectopic pregnancy): logistic in standardised age
    "ep_e0": -5.68, "ep_age": 0.30,
    # P(previous abdominal/pelvic surgery): logistic in age and previous EP
    "surg_s0": -2.08, "surg_age": 0.15, "surg_prior_ep": 3.1,
    # occupation among controls: housewife, employee, student
    "occupation_p": (289 / 298, 7 / 298, 2 / 298),
    "kabul_p": 386 / 457,
}

FEATURES_NUM = ["age", "gravidity", "parity"]
FEATURES_CAT = ["abortion_hx", "surgery_hx", "prior_ep", "residence", "occupation"]
CAT_CARDINALITIES = [2, 2, 2, 2, 3]


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _sample_controls(n, rng, p=PARAMS):
    """Draw n women from the control distribution f0."""
    # age: shifted lognormal, rounded to whole years, truncated to [17, 50]
    ages = np.empty(0)
    while ages.size < n:
        a = p["age_min"] + rng.lognormal(p["age_mu"], p["age_sigma"], size=int(n * 1.1) + 10)
        a = np.round(a)
        a = a[a <= p["age_max"]]
        ages = np.concatenate([ages, a])
    age = ages[:n].astype(int)
    z_age = (age - 26.4) / 5.5

    parity = rng.poisson(p["parity_rate"] * np.maximum(age - 17, 0))
    abortion_hx = rng.random(n) < _sigmoid(p["abort_a0"] + p["abort_age"] * z_age)
    n_abortions = np.where(abortion_hx, 1 + rng.poisson(p["abort_extra"], size=n), 0)
    prior_ep = rng.random(n) < _sigmoid(p["ep_e0"] + p["ep_age"] * z_age)
    surgery_hx = rng.random(n) < _sigmoid(p["surg_s0"] + p["surg_age"] * z_age
                                          + p["surg_prior_ep"] * prior_ep)
    # gravidity counts every pregnancy, including the current one
    gravidity = parity + n_abortions + prior_ep.astype(int) + 1
    residence = (rng.random(n) >= p["kabul_p"]).astype(int)  # 0 = Kabul, 1 = province
    occupation = rng.choice(3, size=n, p=np.array(p["occupation_p"]))
    return pd.DataFrame({
        "age": age, "gravidity": gravidity, "parity": parity,
        "abortion_hx": abortion_hx.astype(int), "surgery_hx": surgery_hx.astype(int),
        "prior_ep": prior_ep.astype(int), "residence": residence, "occupation": occupation,
    })


def risk_score(df):
    """beta . z(x): the linear predictor of the true (published) model, without intercept."""
    return (BETA["abortion_hx"] * df["abortion_hx"].to_numpy()
            + BETA["surgery_hx"] * df["surgery_hx"].to_numpy()
            + BETA["prior_ep"] * df["prior_ep"].to_numpy()
            + BETA["age_26_35"] * ((df["age"] >= 26) & (df["age"] <= 35)).to_numpy()
            + BETA["age_36_plus"] * (df["age"] >= 36).to_numpy())


W_MAX = float(np.exp(sum(BETA.values()) - BETA["age_26_35"]))  # largest possible weight


def _sample_cases(n, rng, p=PARAMS):
    """Draw n women from f1 proportional to f0 * exp(beta . z) by rejection sampling."""
    out, have = [], 0
    while have < n:
        pool = _sample_controls(max(4 * n, 20000), rng, p)
        accept = rng.random(len(pool)) < np.exp(risk_score(pool)) / W_MAX
        kept = pool[accept]
        out.append(kept)
        have += len(kept)
    return pd.concat(out, ignore_index=True).iloc[:n].reset_index(drop=True)


def log_normaliser(rng_seed=12345, n=2_000_000, p=PARAMS):
    """log E_f0[exp(beta . z)], used for the oracle intercept."""
    rng = np.random.default_rng(rng_seed)
    pool = _sample_controls(n, rng, p)
    return float(np.log(np.mean(np.exp(risk_score(pool)))))


def make_cohort(n_cases, n_controls, seed, p=PARAMS):
    """Synthetic case-control cohort with outcome column 'ectopic' (1 = case)."""
    rng = np.random.default_rng(seed)
    cases = _sample_cases(n_cases, rng, p)
    cases["ectopic"] = 1
    controls = _sample_controls(n_controls, rng, p)
    controls["ectopic"] = 0
    df = pd.concat([cases, controls], ignore_index=True)
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return df


def oracle_probability(df, log_m, case_fraction):
    """True P(ectopic | x) in a sample with the given case fraction."""
    b0 = np.log(case_fraction / (1 - case_fraction)) - log_m
    return _sigmoid(b0 + risk_score(df))


# ----------------------------------------------------------------------------------
# Fidelity checks against the paper
# ----------------------------------------------------------------------------------
def _wilson(k, n, z=1.96):
    phat = k / n
    den = 1 + z * z / n
    centre = (phat + z * z / (2 * n)) / den
    half = z * np.sqrt(phat * (1 - phat) / n + z * z / (4 * n * n)) / den
    return centre - half, centre + half


def _crude_or(df, col_mask):
    y = df["ectopic"].to_numpy()
    x = col_mask
    a = np.sum(x & (y == 1)); b = np.sum(~x & (y == 1))
    c = np.sum(x & (y == 0)); d = np.sum(~x & (y == 0))
    return (a / b) / (c / d)


def fidelity_table(df):
    """Compare a synthetic cohort with every published figure. Returns a DataFrame."""
    P = PUBLISHED
    rows = []
    cases, ctrls = df[df.ectopic == 1], df[df.ectopic == 0]

    def add(stat, group, published, ci, synthetic):
        lo, hi = ci if ci is not None else (np.nan, np.nan)
        inside = (lo <= synthetic <= hi) if ci is not None else None
        rows.append({"statistic": stat, "group": group, "published": published,
                     "published_95ci_low": lo, "published_95ci_high": hi,
                     "synthetic": synthetic, "inside_ci": inside})

    for g, sub in (("case", cases), ("control", ctrls)):
        n_pub = P["n_cases"] if g == "case" else P["n_controls"]
        m, s = P["age_mean"][g], P["age_sd"][g]
        se = s / np.sqrt(n_pub)
        add("age mean (years)", g, m, (m - 1.96 * se, m + 1.96 * se), float(sub.age.mean()))
        add("age SD (years)", g, s, None, float(sub.age.std()))
        k = P["age_groups"][g]; ntot = sum(k)
        for lab, kk, mask in (("age <=25 (%)", k[0], sub.age <= 25),
                              ("age 26-35 (%)", k[1], (sub.age >= 26) & (sub.age <= 35)),
                              ("age >=36 (%)", k[2], sub.age >= 36)):
            lo, hi = _wilson(kk, ntot)
            add(lab, g, 100 * kk / ntot, (100 * lo, 100 * hi), float(100 * mask.mean()))
        for var, lab in (("abortion", "previous abortion (%)"),
                         ("surgery", "previous abdominal/pelvic surgery (%)"),
                         ("prior_ep", "previous ectopic pregnancy (%)")):
            kk, nn = P[var][g]
            lo, hi = _wilson(kk, nn)
            col = {"abortion": "abortion_hx", "surgery": "surgery_hx", "prior_ep": "prior_ep"}[var]
            add(lab, g, 100 * kk / nn, (100 * lo, 100 * hi), float(100 * sub[col].mean()))
        med, q1, q3 = P["gravidity_median_iqr"][g]
        add("gravidity median", g, med, None, float(sub.gravidity.median()))
        add("gravidity IQR", g, f"{q1}-{q3}", None,
            f"{int(sub.gravidity.quantile(.25))}-{int(sub.gravidity.quantile(.75))}")
        med, q1, q3 = P["parity_median_iqr"][g]
        add("parity median", g, med, None, float(sub.parity.median()))
        add("parity IQR", g, f"{q1}-{q3}", None,
            f"{int(sub.parity.quantile(.25))}-{int(sub.parity.quantile(.75))}")

    age = df.age
    young = (age <= 25).to_numpy()
    crude = {
        "abortion": _crude_or(df, df.abortion_hx.to_numpy() == 1),
        "surgery": _crude_or(df, df.surgery_hx.to_numpy() == 1),
        "prior_ep": _crude_or(df, df.prior_ep.to_numpy() == 1),
    }
    sub = df[(age <= 35).to_numpy()]
    crude["age_26_35"] = _crude_or(sub, (sub.age >= 26).to_numpy())
    sub = df[((age <= 25) | (age >= 36)).to_numpy()]
    crude["age_36_plus"] = _crude_or(sub, (sub.age >= 36).to_numpy())
    for k, v in crude.items():
        pub, lo, hi = P["crude_or"][k]
        add(f"crude OR {k}", "all", pub, (lo, hi), float(v))
    return pd.DataFrame(rows)


def adjusted_or_table(df):
    """Fit the published multivariable model to a synthetic cohort (statsmodels-free)."""
    from sklearn.linear_model import LogisticRegression
    X = np.column_stack([
        df.abortion_hx, df.surgery_hx, df.prior_ep,
        ((df.age >= 26) & (df.age <= 35)).astype(int), (df.age >= 36).astype(int)])
    lr = LogisticRegression(C=1e6, max_iter=1000).fit(X, df.ectopic)
    names = ["abortion", "surgery", "prior_ep", "age_26_35", "age_36_plus"]
    rows = []
    for name, coef in zip(names, lr.coef_[0]):
        pub, lo, hi = PUBLISHED["adjusted_or"][name]
        rows.append({"variable": name, "published_adj_or": pub, "published_95ci_low": lo,
                     "published_95ci_high": hi, "synthetic_adj_or": float(np.exp(coef)),
                     "inside_ci": lo <= np.exp(coef) <= hi})
    return pd.DataFrame(rows)
