"""Revised robustness analysis for MTH413 Assignment 2 (report revision).

Reads the supplied analysis_panel.xlsx and re-estimates the original five
structural models (M1-M3, M4, M5) plus the added two-way fixed-effects model
(M4b). It also computes HC3 and country-cluster covariance estimates, RESET
checks for M3 and M5, marginal effects in M5, VIFs, influence counts and
sensitivity checks. A new figure for the M5 schooling gradient is produced.

Dependencies: numpy, pandas, openpyxl, Pillow. No random numbers are used.

Usage:  python 03_revision_robustness.py
Outputs: revision_outputs/revised_results_summary.json,
         revision_outputs/coefficients_revised.csv,
         revision_outputs/marginal_effects_M5.csv,
         revision_outputs/fig3_marginal_schooling.png
"""
from __future__ import annotations

from pathlib import Path
import json
import math
import platform

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "revision_outputs"
OUT.mkdir(exist_ok=True)

# ---------------------------------------------------------------------------
# Data and small matrix helpers
# ---------------------------------------------------------------------------
df = pd.read_excel(ROOT / "analysis_panel.xlsx")
assert len(df) == 593 and df["Code"].nunique() == 139
assert np.allclose(df["log_gdp"], np.log(df["gdp_pc"]))
assert np.allclose(df["log_pop"], np.log(df["population"]))
df = df.sort_values(["Code", "Year"]).reset_index(drop=True)
N = len(df)
GROUPS = df["Code"].to_numpy()
Y = df["life_exp"].to_numpy(dtype=float)


def norm_p(z: float) -> float:
    return math.erfc(abs(z) / math.sqrt(2.0))


def crit95() -> float:
    # Normal reference used for clustered and HC3 intervals in this report.
    return 1.959963984540054


def indicators(series: pd.Series) -> tuple[np.ndarray, list[str]]:
    levels = sorted(series.astype(str).unique())
    return np.column_stack([(series.astype(str) == v).astype(float) for v in levels[1:]]), levels[1:]


def design(which: str) -> tuple[np.ndarray, list[str]]:
    core = df[["log_gdp", "school_years", "u5_mortality", "log_pop"]].to_numpy(float)
    X = np.column_stack([np.ones(N), core])
    names = ["Intercept", "log_gdp", "school_years", "u5_mortality", "log_pop"]
    if which in {"M2", "M3", "M5"}:
        D, lev = indicators(df["Year"])
        X = np.column_stack([X, D]); names += [f"Year_{v}" for v in lev]
    if which in {"M3", "M5"}:
        D, lev = indicators(df["region"])
        X = np.column_stack([X, D]); names += [f"Region_{v}" for v in lev]
    if which == "M4":
        D, lev = indicators(df["Code"])
        X = np.column_stack([X, D]); names += [f"Country_{v}" for v in lev]
    if which == "M4b":
        D, lev = indicators(df["Year"])
        X = np.column_stack([X, D]); names += [f"Year_{v}" for v in lev]
        D, lev = indicators(df["Code"])
        X = np.column_stack([X, D]); names += [f"Country_{v}" for v in lev]
    if which == "M5":
        X = np.column_stack([X, df["log_gdp"].to_numpy(float) * df["school_years"].to_numpy(float)])
        names += ["log_gdp_x_school"]
    return X, names


def fit(X: np.ndarray, y: np.ndarray = Y) -> dict:
    n, k = X.shape
    XtX_inv = np.linalg.pinv(X.T @ X)
    b = XtX_inv @ X.T @ y
    e = y - X @ b
    rss = float(e @ e)
    tss = float(((y - y.mean()) ** 2).sum())
    r2 = 1 - rss / tss
    s2 = rss / (n - k)
    cov_conv = s2 * XtX_inv
    h = np.einsum("ij,jk,ik->i", X, XtX_inv, X)
    cooked = e ** 2 / (k * s2) * h / (1 - h) ** 2
    return dict(X=X, b=b, e=e, inv=XtX_inv, rss=rss, r2=r2, adj_r2=1 - (1 - r2) * (n - 1) / (n - k),
                k=k, n=n, s2=s2, cov_conv=cov_conv, h=h, cooks=cooked)


def cov_cluster(X: np.ndarray, e: np.ndarray, inv: np.ndarray, groups: np.ndarray) -> tuple[np.ndarray, int]:
    """CR1 sandwich covariance with G/(G-1) * (n-1)/(n-k) correction."""
    n, k = X.shape
    _, codes = np.unique(groups, return_inverse=True)
    g = int(codes.max()) + 1
    scores = np.zeros((g, k))
    np.add.at(scores, codes, X * e[:, None])
    return inv @ (scores.T @ scores) @ inv * (g / (g - 1)) * ((n - 1) / (n - k)), g


def cov_hc3(X: np.ndarray, e: np.ndarray, h: np.ndarray, inv: np.ndarray) -> np.ndarray:
    w = e ** 2 / (1 - h) ** 2
    return inv @ (X.T @ (X * w[:, None])) @ inv


def term_names(which: str) -> list[str]:
    return design(which)[1]


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
MODELS = {}
specs = [("M1", "OLS"), ("M2", "OLS"), ("M3", "OLS"), ("M3-HC3", "HC3"), ("M3-clu", "cluster"),
         ("M4", "cluster"), ("M4b", "cluster"), ("M5", "cluster")]
for label, covtype in specs:
    base = {"M3-HC3": "M3", "M3-clu": "M3"}.get(label, label)
    X, names = design(base)
    f = fit(X)
    if covtype == "OLS":
        cov = f["cov_conv"]
    elif covtype == "HC3":
        cov = cov_hc3(X, f["e"], f["h"], f["inv"])
    else:
        cov, ng = cov_cluster(X, f["e"], f["inv"], GROUPS)
    se = np.sqrt(np.diag(cov))
    p = np.array([norm_p(float(b / s)) for b, s in zip(f["b"], se)])
    MODELS[label] = {**f, "cov": cov, "se": se, "p": p, "names": names, "covtype": covtype}

CORE = ["log_gdp", "school_years", "u5_mortality", "log_pop"]
rows = []
for label, r in MODELS.items():
    names = r["names"]
    row = {"model": label, "covariance": r["covtype"], "n": r["n"], "k": r["k"],
           "r2": r["r2"], "adj_r2": r["adj_r2"], "rss": r["rss"], "rmse": math.sqrt(r["rss"] / (r["n"] - r["k"]))}
    for t in CORE + ["log_gdp_x_school"]:
        if t in names:
            i = names.index(t)
            row[t + "_coef"] = r["b"][i]
            row[t + "_se"] = r["se"][i]
            row[t + "_p"] = r["p"][i]
    rows.append(row)
pd.DataFrame(rows).to_csv(OUT / "coefficients_revised.csv", index=False)


# ---------------------------------------------------------------------------
# M5 marginal slopes and confidence intervals
# ---------------------------------------------------------------------------
m5 = MODELS["M5"]
idx = {t: m5["names"].index(t) for t in ["log_gdp", "school_years", "log_gdp_x_school"]}
b1, b2, b12 = [m5["b"][idx[t]] for t in ["log_gdp", "school_years", "log_gdp_x_school"]]
V = m5["cov"]
mean_log_gdp = float(df["log_gdp"].mean())
mean_school = float(df["school_years"].mean())
min_log_gdp, max_log_gdp = float(df["log_gdp"].min()), float(df["log_gdp"].max())
min_school, max_school = float(df["school_years"].min()), float(df["school_years"].max())
q1_school, q3_school = float(df["school_years"].quantile(.25)), float(df["school_years"].quantile(.75))
q1_log_gdp, q3_log_gdp = float(df["log_gdp"].quantile(.25)), float(df["log_gdp"].quantile(.75))


def school_slope(x: float) -> dict:
    est = b2 + b12 * x
    i2, i12 = idx["school_years"], idx["log_gdp_x_school"]
    var = V[i2, i2] + 2 * x * V[i2, i12] + x * x * V[i12, i12]
    se = math.sqrt(var)
    z = est / se
    return dict(log_gdp=x, slope=est, se=se, p=norm_p(z), ci_low=est - crit95() * se, ci_high=est + crit95() * se)


def income_doubling(s: float) -> dict:
    est_unit = b1 + b12 * s
    i1, i12 = idx["log_gdp"], idx["log_gdp_x_school"]
    var = V[i1, i1] + 2 * s * V[i1, i12] + s * s * V[i12, i12]
    se_unit = math.sqrt(var)
    z = est_unit / se_unit
    k = math.log(2)
    lo, hi = est_unit - crit95() * se_unit, est_unit + crit95() * se_unit
    return dict(school=s, slope_log_gdp=est_unit, se_log_gdp=se_unit, p=norm_p(z),
                doubling_years=est_unit * k, ci_low_doubling=lo * k, ci_high_doubling=hi * k)


slope_rows = [school_slope(x) for x in [min_log_gdp, mean_log_gdp, q3_log_gdp, max_log_gdp]]
income_rows = [income_doubling(s) for s in [q1_school, mean_school, q3_school]]
zero_cross_log_gdp = -b2 / b12
zero_cross_gdp = math.exp(zero_cross_log_gdp)
pd.DataFrame([dict(kind="schooling slope per additional year", **r) for r in slope_rows] +
             [dict(kind="income doubling effect in years", **r) for r in income_rows]
             ).to_json(OUT / "marginal_effects_M5.json", orient="records", indent=2)
with open(OUT / "marginal_effects_M5.csv", "w", newline="", encoding="utf-8") as fh:
    pd.DataFrame([dict(effect="schooling slope (years per year)", at="log_gdp", value=r["log_gdp"], estimate=r["slope"], se=r["se"], p=r["p"], ci_low=r["ci_low"], ci_high=r["ci_high"]) for r in slope_rows] +
                 [dict(effect="income doubling effect (years)", at="school_years", value=r["school"], estimate=r["doubling_years"], se=np.nan, p=r["p"], ci_low=r["ci_low_doubling"], ci_high=r["ci_high_doubling"]) for r in income_rows]
                 ).to_csv(fh, index=False)


# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------
m3 = MODELS["M3"]
X3 = m3["X"]
e3 = m3["e"]
resid_var_pop = float(((e3 - e3.mean()) ** 2).mean())
skew_pop = float(((e3 - e3.mean()) ** 3).mean() / resid_var_pop ** 1.5)
exkurt_pop = float(((e3 - e3.mean()) ** 4).mean() / resid_var_pop ** 2 - 3)
jb = N / 6 * (skew_pop ** 2 + exkurt_pop ** 2 / 4)


def r2_of(yy, fitres):
    e = yy - fitres["X"] @ fitres["b"]
    return 1 - float(e @ e) / float(((yy - yy.mean()) ** 2).sum())


# Breusch-Pagan LM: n * R2 from regression of squared residuals on the design.
Xaux = np.column_stack([X3, e3 ** 2])
# Use the same normal equations directly; X3 is full rank.
b_aux = np.linalg.solve(X3.T @ X3, X3.T @ (e3 ** 2))
e_aux = e3 ** 2 - X3 @ b_aux
lm = N * (1 - float(e_aux @ e_aux) / float(((e3 ** 2 - (e3 ** 2).mean()) ** 2).sum()))


def reset_test(model_label: str) -> tuple[float, float, float]:
    r = MODELS[model_label]
    fitted = Y - r["e"]
    X = np.column_stack([r["X"], fitted ** 2])
    f2 = fit(X)
    # F test for the single added squared-fitted term.
    F = ((r["rss"] - f2["rss"]) / 1) / (f2["rss"] / (r["n"] - f2["k"]))
    return float(F), r["rss"], f2["rss"]


reset_m3 = reset_test("M3")
reset_m5 = reset_test("M5")
flagged = m3["cooks"] > 4 / N
k3 = m3["k"]
leverage_cut = 2 * k3 / N
high_lev = m3["h"] > leverage_cut


def vifs(X: np.ndarray, cols: list[int]) -> dict[str, float]:
    out = {}
    for j in cols:
        yy = X[:, j]
        XX = np.delete(X, j, axis=1)
        bb = np.linalg.solve(XX.T @ XX, XX.T @ yy)
        ee = yy - XX @ bb
        r2 = 1 - float(ee @ ee) / float(((yy - yy.mean()) ** 2).sum())
        out[str(j)] = 1 / (1 - r2)
    return out


vif_core = list(vifs(MODELS["M1"]["X"], [1, 2, 3, 4]).values())
vif_full = list(vifs(X3, list(range(1, X3.shape[1]))).values())

# Cluster-robust Wald test for the four year indicators in M3.
year_idx = [i for i, n in enumerate(m3["names"]) if n.startswith("Year_")]
year_cluster_F = float(m3["b"][year_idx] @ np.linalg.inv(MODELS["M3-clu"]["cov"][np.ix_(year_idx, year_idx)]) @ m3["b"][year_idx] / len(year_idx))
year_conv_F = float(m3["b"][year_idx] @ np.linalg.inv(m3["cov_conv"][np.ix_(year_idx, year_idx)]) @ m3["b"][year_idx] / len(year_idx))


# ---------------------------------------------------------------------------
# Influence sensitivity (M3, cluster-robust SE)
# ---------------------------------------------------------------------------
def refit_m3(sub: pd.DataFrame) -> dict:
    d = sub.sort_values(["Code", "Year"]).reset_index(drop=True)
    n = len(d)
    core = d[["log_gdp", "school_years", "u5_mortality", "log_pop"]].to_numpy(float)
    yr, ylev = indicators(d["Year"]); rg, rlev = indicators(d["region"])
    X = np.column_stack([np.ones(n), core, yr, rg])
    f = fit(X, d["life_exp"].to_numpy(float))
    cov, ng = cov_cluster(X, f["e"], f["inv"], d["Code"].to_numpy())
    se = np.sqrt(np.diag(cov))
    out = {"n": n, "clusters": ng, "r2": f["r2"], "adj_r2": f["adj_r2"]}
    for i, t in enumerate(CORE, 1):
        out[t] = {"coef": float(f["b"][i]), "se": float(se[i]), "p": norm_p(float(f["b"][i] / se[i]))}
    return out


flag_series = pd.Series(flagged, index=pd.MultiIndex.from_frame(df[["Code", "Year"]]))
sensitivity = {
    "full": refit_m3(df),
    "drop_Niger_2000": refit_m3(df[~((df["Code"] == "NER") & (df["Year"] == 2000))]),
    "drop_all_Cook_flagged_exploratory": refit_m3(df[~((df["Code"] + "_" + df["Year"].astype(str)).isin(df.loc[flagged, "Code"] + "_" + df.loc[flagged, "Year"].astype(str)).to_numpy())]),
}


def refit_twoway(sub: pd.DataFrame) -> dict:
    """M4b (country and year effects) on a subset; country-clustered CR1 SE."""
    d = sub.sort_values(["Code", "Year"]).reset_index(drop=True)
    n = len(d)
    core = d[["log_gdp", "school_years", "u5_mortality", "log_pop"]].to_numpy(float)
    yr, _ = indicators(d["Year"]); co, _ = indicators(d["Code"])
    X = np.column_stack([np.ones(n), core, yr, co])
    f = fit(X, d["life_exp"].to_numpy(float))
    cov, ng = cov_cluster(X, f["e"], f["inv"], d["Code"].to_numpy())
    se = np.sqrt(np.diag(cov))
    out = {"n": n, "clusters": ng, "r2": f["r2"], "adj_r2": f["adj_r2"]}
    for i, t in enumerate(CORE, 1):
        out[t] = {"coef": float(f["b"][i]), "se": float(se[i]), "p": norm_p(float(f["b"][i] / se[i]))}
    return out


balanced_df = df[df.groupby("Code")["Year"].transform("size") == 5].copy()
balanced_sensitivity = {"M3": refit_m3(balanced_df), "M4b_two_way_FE": refit_twoway(balanced_df)}

# Standardised coefficients for continuous terms in M3.
std_beta = {}
for i, t in enumerate(CORE, 1):
    std_beta[t] = float(m3["b"][i] * df[t].std(ddof=1) / df["life_exp"].std(ddof=1))

# ---------------------------------------------------------------------------
# Save machine-readable summary
# ---------------------------------------------------------------------------
def rnd(x, nd=6):
    return float(round(float(x), nd))

summary = {
    "software": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__},
    "sample": {"n": N, "countries": int(df["Code"].nunique()),
               "obs_per_country": df.groupby("Code").size().value_counts().sort_index().to_dict(),
               "n_by_wave": df["Year"].value_counts().sort_index().to_dict(),
               "balanced": bool((df.groupby("Code").size() == 5).all())},
    "models": {},
    "diagnostics_M3": {"RESET_F": rnd(reset_m3[0], 4), "BP_LM": rnd(lm, 4), "JB": rnd(jb, 3),
                       "skew_pop": rnd(skew_pop, 4), "excess_kurtosis_pop": rnd(exkurt_pop, 4),
                       "max_vif_core": rnd(max(vif_core), 3), "max_vif_full": rnd(max(vif_full), 3),
                       "n_cook_flagged": int(flagged.sum()), "cook_cutoff": 4 / N,
                       "max_cooks": rnd(m3["cooks"].max(), 5),
                       "max_cooks_obs": df.loc[int(np.argmax(m3["cooks"])), ["Entity", "Code", "Year"]].to_dict(),
                       "n_leverage_flagged": int(high_lev.sum()), "leverage_cut": leverage_cut,
                       "year_joint_F_conventional": rnd(year_conv_F, 4),
                       "year_joint_Wald_F_cluster": rnd(year_cluster_F, 4),
                       "RESET_M5_F": rnd(reset_m5[0], 4)},
    "M5_marginal_schooling": [{k: rnd(v) if isinstance(v, float) else v for k, v in r.items()} for r in slope_rows],
    "M5_income_doubling": [{k: rnd(v) if isinstance(v, float) else v for k, v in r.items()} for r in income_rows],
    "M5_zero_crossing": {"log_gdp": rnd(zero_cross_log_gdp, 4), "gdp_2021_int_dollars": rnd(zero_cross_gdp, 1)},
    "standardised_beta_M3": {k: rnd(v, 4) for k, v in std_beta.items()},
    "sensitivity": sensitivity,
    "balanced_subset_sensitivity": balanced_sensitivity,
}
for label, r in MODELS.items():
    dat = {"covariance": r["covtype"], "n": r["n"], "k": r["k"], "r2": r["r2"], "adj_r2": r["adj_r2"], "terms": {}}
    for t in CORE + ["log_gdp_x_school"]:
        if t in r["names"]:
            i = r["names"].index(t)
            dat["terms"][t] = {"coef": r["b"][i], "se": r["se"][i], "p": r["p"][i],
                               "ci_low": r["b"][i] - crit95() * r["se"][i], "ci_high": r["b"][i] + crit95() * r["se"][i]}
    summary["models"][label] = dat
(OUT / "revised_results_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")


# ---------------------------------------------------------------------------
# Figure 3: estimated schooling gradient in M5 across the observed income range
# ---------------------------------------------------------------------------
S = 2  # supersampling factor
W, H = 1800, 940
img = Image.new("RGB", (W * S, H * S), "white")
d = ImageDraw.Draw(img)


def font(size, bold=False):
    name = "arialbd.ttf" if bold else "arial.ttf"
    try:
        return ImageFont.truetype("C:/Windows/Fonts/" + name, int(size * S))
    except OSError:
        return ImageFont.load_default()


navy = (31, 78, 121)
red = (165, 55, 40)
grey = (95, 99, 104)
grid = (225, 229, 233)
axis = (70, 74, 78)
L, R, T, B = 175, 65, 150, 128
xmin, xmax = 6.40, 12.0
ymin, ymax = -3.0, 2.0


def px(x):
    return (L + (x - xmin) / (xmax - xmin) * (W - L - R)) * S


def py(y):
    return (T + (ymax - y) / (ymax - ymin) * (H - T - B)) * S


# grid
for yv in [-3, -2, -1, 0, 1, 2]:
    d.line([(px(xmin), py(yv)), (px(xmax), py(yv))], fill=grid, width=2 * S)
    label = str(yv).replace("-", "−")
    bb = d.textbbox((0, 0), label, font=font(22))
    d.text((px(xmin) - 20 * S - (bb[2] - bb[0]), py(yv) - (bb[3] - bb[1]) / 2 - bb[1] * 0.2), label, font=font(22), fill=axis)
xs = np.linspace(min_log_gdp, max_log_gdp, 350)
vals = np.array([school_slope(float(x)) for x in xs])
# 95% confidence band
poly = [(px(float(x)), py(float(r["ci_high"]))) for x, r in zip(xs, vals)] + [(px(float(x)), py(float(r["ci_low"]))) for x, r in zip(xs[::-1], vals[::-1])]
d.polygon(poly, fill=(211, 226, 242))
# zero line and mean line
for x in np.arange(xmin, xmax + .0001, 0.045):
    x2 = min(xmax, x + .025)
    d.line([(px(x), py(0)), (px(x2), py(0))], fill=(90, 90, 90), width=2 * S)
d.line([(px(mean_log_gdp), py(ymin)), (px(mean_log_gdp), py(ymax))], fill=(174, 183, 192), width=2 * S)
# fitted line
d.line([(px(float(x)), py(float(r["slope"]))) for x, r in zip(xs, vals)], fill=navy, width=6 * S, joint="curve")
# axes
d.line([(px(xmin), py(ymin)), (px(xmin), py(ymax))], fill=axis, width=3 * S)
d.line([(px(xmin), py(ymin)), (px(xmax), py(ymin))], fill=axis, width=3 * S)
for xv in [6.5, 7.5, 8.5, 9.5, 10.5, 11.5]:
    d.line([(px(xv), py(ymin)), (px(xv), py(ymin) + 10 * S)], fill=axis, width=2 * S)
    lab = f"{xv:.1f}"
    bb = d.textbbox((0, 0), lab, font=font(22))
    d.text((px(xv) - (bb[2] - bb[0]) / 2, py(ymin) + 20 * S), lab, font=font(22), fill=axis)
# titles/labels
d.text((L * S, 38 * S), "Schooling gradient across income levels (M5)", font=font(34, True), fill=(28, 48, 68))
d.text((L * S, 90 * S), "Solid line: estimated slope; shaded band: 95% confidence interval from country-clustered SEs", font=font(21), fill=grey)
xl = "Natural log of GDP per capita (constant 2021 international dollars, PPP)"
bb = d.textbbox((0, 0), xl, font=font(23))
d.text(((L + (W - L - R) / 2) * S - (bb[2] - bb[0]) / 2, (H - 48) * S), xl, font=font(23), fill=axis)
# rotated y title on a separate transparent layer
label_img = Image.new("RGBA", (780 * S, 60 * S), (255, 255, 255, 0))
ld = ImageDraw.Draw(label_img)
ld.text((10 * S, 12 * S), "Marginal slope: years of life expectancy per additional year of schooling", font=font(23), fill=axis + (255,))
label_img = label_img.rotate(90, expand=True, resample=Image.BICUBIC)
img.paste(label_img, (24 * S, int((T + (H - T - B) / 2) * S - label_img.height / 2)), label_img)

# annotations
ann = font(22)
small = font(20)


def callout(text: str, x: int, y: int, fnt, fill: tuple[int, int, int], pad: int = 7) -> None:
    """Draw a readable label on a white rounded background (all coords at S scale)."""
    bb = d.textbbox((0, 0), text, font=fnt)
    w, h = bb[2] - bb[0], bb[3] - bb[1]
    pad_s = pad * S
    d.rounded_rectangle([x - pad_s, y - pad_s, x + w + pad_s, y + h + pad_s + 2 * S],
                        radius=7 * S, fill="white")
    d.text((x, y - bb[1] * 0.25), text, font=fnt, fill=fill)


# mean income
xm, ym = mean_log_gdp, float(slope_rows[1]["slope"])
r = 8 * S
d.ellipse([px(xm) - r, py(ym) - r, px(xm) + r, py(ym) + r], fill=navy, outline="white", width=2 * S)
text = "Mean income: −0.33 (SE 0.15)"
bb = d.textbbox((0, 0), text, font=ann)
tx = int(px(xm) - (bb[2] - bb[0]) - 20 * S)
ty = int(py(ym) + 82 * S)
d.line([(px(xm), py(ym) + r), (int(px(xm) - 22 * S), ty - 4 * S)], fill=navy, width=2 * S)
callout(text, tx, ty, ann, navy)
# max
xhi, yhi = max_log_gdp, float(slope_rows[3]["slope"])
d.ellipse([px(xhi) - r, py(yhi) - r, px(xhi) + r, py(yhi) + r], fill=red, outline="white", width=2 * S)
text2 = "Highest income: +0.84 (SE 0.27)"
bb = d.textbbox((0, 0), text2, font=ann)
callout(text2, int(px(xhi) - (bb[2] - bb[0]) - 8 * S), int(py(yhi) - 104 * S), ann, red)
# lowest income
xlo, ylo = min_log_gdp, float(slope_rows[0]["slope"])
d.ellipse([px(xlo) - r, py(ylo) - r, px(xlo) + r, py(ylo) + r], fill=red, outline="white", width=2 * S)
d.line([(px(xlo), py(ylo) - r), (px(xlo) + 14 * S, py(ylo) - 102 * S)], fill=red, width=2 * S)
callout("Lowest income: −1.81 (SE 0.36)", int(px(xlo) + 18 * S), int(py(ylo) - 126 * S), ann, red)
# zero crossing annotation
text3 = "Slope crosses zero at log GDP ≈ 10.13"
bb = d.textbbox((0, 0), text3, font=small)
callout(text3, int(px(9.58)), int(py(0.46)), small, (70, 74, 78), pad=5)

img = img.resize((W, H), Image.Resampling.LANCZOS)
img.save(OUT / "fig3_marginal_schooling.png", dpi=(180, 180))

print(json.dumps({"sample": summary["sample"], "R2": {k: round(v["r2"], 4) for k, v in MODELS.items()},
                  "M5_slopes": summary["M5_marginal_schooling"], "diagnostics": summary["diagnostics_M3"]}, indent=2))
print("Wrote outputs to", OUT)
