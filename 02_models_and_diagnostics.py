"""
02_models_and_diagnostics.py - MTH413 Assignment 2, baseline modelling and diagnostics

Reads the supplied clean panel (analysis_panel.xlsx in this repository, read-only),
fits the multiple linear regression models, runs the full assumption diagnostic
suite, and regenerates the original baseline tables and diagnostic figures.
This is the reproducible baseline script; the revised interpretation and added
models live in 03_revision_robustness.py and the revised report.

Run:
    python 02_models_and_diagnostics.py

Outputs (all under ./):
    tables/table_r1_regression.csv     baseline coefficient table (including covariance variants)
    tables/table_r2_diagnostics.csv    formal tests on the pooled benchmark M3
    tables/table_r3_vif.csv            collinearity check
    tables/table_r4_effects.csv        key coefficients with 95% CIs + effect sizes
    tables/results_summary.json        machine-readable baseline summary
    diagnostics_figures/fig_d1..d6     numbered diagnostic plots
    diagnostics_figures/fig_d0_panel   the four-panel plot for the report
    results_tables.docx                baseline formatted tables (Word)

Data convention (from data_dictionary.md): the delivered xlsx uses school_years
and u5_mortality; the report's canonical names are school and u5mr. We map to the
canonical names on load so the model formula reads like the report. The master
data file is never modified.

The formulas use log_gdp and log_pop as bare variable names, so those columns
are created in memory immediately after loading (section 0b). Nothing is written
back to the workbook.
"""

from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.diagnostic import het_breuschpagan, linear_reset
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.stattools import durbin_watson
from docx import Document
from docx.shared import Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.section import WD_ORIENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

ROOT = Path(__file__).resolve().parent
INPUT = ROOT / "analysis_panel.xlsx"
TAB = ROOT / "tables"
FIG = ROOT / "diagnostics_figures"
TAB.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid", context="paper", font_scale=0.95)
plt.rcParams.update({"figure.dpi": 170, "savefig.dpi": 170,
                     "font.family": "DejaVu Sans", "axes.titleweight": "bold"})

ACCENT = RGBColor(0x1F, 0x4E, 0x79)
SHADE_HEX = "EFF3F7"
HEADER_HEX = "1F4E79"


# ---------------------------------------------------------------------------
# 0. Load the master panel. Read-only: we only rename columns in memory.
# ---------------------------------------------------------------------------
def load_panel(path: Path) -> pd.DataFrame:
    df = pd.read_excel(path)
    expected = {"Entity", "Code", "Year", "life_exp", "gdp_pc",
                "school_years", "u5_mortality", "population", "region"}
    missing = expected - set(df.columns)
    if missing:
        raise ValueError(f"Master panel is missing columns: {sorted(missing)}")
    df = df.rename(columns={"school_years": "school", "u5_mortality": "u5mr"}).copy()
    return df.sort_values(["Code", "Year"]).reset_index(drop=True)


panel = load_panel(INPUT)
N = len(panel)
N_COUNTRIES = panel["Code"].nunique()
print(f"Loaded panel: n={N}, countries={N_COUNTRIES}, years={sorted(panel.Year.unique())}")

# --- Sanity checks spelled out in the data dictionary ---------------------
assert N == 593 and N_COUNTRIES == 139, "Sample differs from Member A's 593 / 139 - stop and ask A."
# NOTE for Member A: data_dictionary.md gives Niger's ISO3 as NIG, but the delivered
# panel uses NER (the correct code). We did not touch the data; A may wish to fix the
# dictionary example. The unit check below uses the global max, so it is code-agnostic.
assert panel.u5mr.max() < 100, "u5mr unit looks wrong (must be per 100, not per 1,000)."
niger2000 = panel[(panel.Entity == "Niger") & (panel.Year == 2000)]["u5mr"]
print(f"Unit check passed: max u5mr={panel.u5mr.max():.2f} (<100 => per 100); "
      f"Niger 2000 = {float(niger2000.iloc[0]):.2f} per 100 live births.")


# ---------------------------------------------------------------------------
# 0b. Derived regressors. The workbook already contains logs; recomputing them
#     in memory ensures the script is self-contained and does not modify the input.
# ---------------------------------------------------------------------------
if (panel["gdp_pc"] <= 0).any() or (panel["population"] <= 0).any():
    raise ValueError("Non-positive gdp_pc/population found - check the panel before taking logs.")
if panel[["gdp_pc", "population"]].isna().any().any():
    raise ValueError("Missing gdp_pc/population found - agree an NA rule with Member A first.")
panel["log_gdp"] = np.log(panel["gdp_pc"])
panel["log_pop"] = np.log(panel["population"])
print(f"Derived log regressors: log_gdp [{panel.log_gdp.min():.2f}, {panel.log_gdp.max():.2f}], "
      f"log_pop [{panel.log_pop.min():.2f}, {panel.log_pop.max():.2f}]")


# ---------------------------------------------------------------------------
# 1. Model specifications. Theory-first: all four regressors were chosen by A
#    from the literature before any fitting; no stepwise search is used.
# ---------------------------------------------------------------------------
f_base = "life_exp ~ log_gdp + school + u5mr + log_pop"

specs = {
    # label: (formula, covariance type, plain-English description)
    "M1": (f_base, "nonrobust", "Baseline: four continuous regressors"),
    "M2": (f_base + " + C(Year)", "nonrobust", "Adds year fixed effects"),
    "M3": (f_base + " + C(Year) + C(region)", "nonrobust", "Pooled descriptive benchmark: adds region fixed effects"),
    "M3-HC3": (f_base + " + C(Year) + C(region)", "HC3", "M3 with heteroskedasticity-robust SE"),
    "M3-clu": (f_base + " + C(Year) + C(region)", "cluster", "M3 with SE clustered by country"),
    # M4 reproduces the original country-effects-only sensitivity model.
    # It omits year effects and is NOT a clean within-country estimate.
    "M4": (f_base + " + C(Code)", "cluster", "Country effects only (no year effects): sensitivity benchmark"),
    # M5 was an exploratory diagnostic extension; it does not repair RESET.
    # See 03_revision_robustness.py for the revised interpretation.
    "M5": (f_base + " + C(Year) + C(region) + log_gdp:school", "cluster", "M3 + exploratory income x schooling interaction"),
}

models = {}
for label, (formula, cov, _) in specs.items():
    if cov == "nonrobust":
        models[label] = smf.ols(formula, data=panel).fit()
    elif cov == "HC3":
        models[label] = smf.ols(formula, data=panel).fit(cov_type="HC3")
    else:
        models[label] = smf.ols(formula, data=panel).fit(
            cov_type="cluster", cov_kwds={"groups": panel["Code"]})

for label, m in models.items():
    print(f"  {label:7s} R2={m.rsquared:.4f}  adjR2={m.rsquared_adj:.4f}  n={int(m.nobs)}  k={int(m.df_model)+1}")

preferred = models["M3"]  # pooled descriptive benchmark point estimates
inference = models["M3-clu"]  # country-clustered inference


# ---------------------------------------------------------------------------
# 2. Table R1 - coefficient table across specifications
# ---------------------------------------------------------------------------
def star(p):
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""


def cell(m, term):
    if term not in m.params.index:
        return "—"
    b, se, p = m.params[term], m.bse[term], m.pvalues[term]
    return f"{b:,.3f}{star(p)}\n({se:,.3f})"


term_order = ["Intercept", "log_gdp", "school", "u5mr", "log_pop", "log_gdp:school"]
rows = []
for term in term_order:
    r = {"Term": term}
    r.update({label: cell(m, term) for label, m in models.items()})
    rows.append(r)

# model-level bookkeeping rows
flags = [
    ("Year effects", [("M1", False), ("M2", True), ("M3", True), ("M3-HC3", True),
                      ("M3-clu", True), ("M4", False), ("M5", True)]),
    ("Region effects", [("M1", False), ("M2", False), ("M3", True), ("M3-HC3", True),
                        ("M3-clu", True), ("M4", False), ("M5", True)]),
    ("Country effects", [("M1", False), ("M2", False), ("M3", False), ("M3-HC3", False),
                         ("M3-clu", False), ("M4", True), ("M5", False)]),
]
for name, vals in flags:
    r = {"Term": name}
    r.update({label: ("Yes" if yes else "No") for label, yes in vals})
    rows.append(r)

for name, attr in [("R-squared", "rsquared"), ("Adj. R-squared", "rsquared_adj")]:
    r = {"Term": name}
    r.update({label: f"{getattr(m, attr):.3f}" for label, m in models.items()})
    rows.append(r)

r = {"Term": "n"}
r.update({label: f"{int(m.nobs)}" for label, m in models.items()})
rows.append(r)

r = {"Term": "SE type"}
r.update({label: specs[label][1] for label in models})
rows.append(r)

r1 = pd.DataFrame(rows)
r1.to_csv(TAB / "table_r1_regression.csv", index=False)
print("\n--- Table R1 written ---")


# ---------------------------------------------------------------------------
# 3. Table R2 - formal diagnostic tests on the preferred model (M3)
# ---------------------------------------------------------------------------
X = pd.DataFrame(preferred.model.exog, columns=preferred.model.exog_names)
resid = preferred.resid
fitted = preferred.fittedvalues

bp_stat, bp_p, bp_f, bp_fp = het_breuschpagan(resid, X)
reset = linear_reset(preferred, power=2, use_f=True)
reset_f = float(np.ravel(reset.fvalue)[0])
reset_p = float(np.ravel(reset.pvalue)[0])
jb_stat, jb_p = stats.jarque_bera(resid)
sw_stat, sw_p = stats.shapiro(resid)
dw = durbin_watson(resid)
skew, kurt = stats.skew(resid), stats.kurtosis(resid)

infl = preferred.get_influence()
cooks = infl.cooks_distance[0]
k_par = int(preferred.df_model) + 1
cook_cut = 4 / N
lev_cut = 2 * k_par / N
leverage = infl.hat_matrix_diag
n_cook = int((cooks > cook_cut).sum())
n_lev = int((leverage > lev_cut).sum())

# joint F test for the year dummies
year_terms = [t for t in preferred.params.index if t.startswith("C(Year)")]
year_test = preferred.f_test([f"{t} = 0" for t in year_terms])

# difference between conventional and clustered SE on the key coefficient
se_conv = preferred.bse["school"]
se_clu = inference.bse["school"]

diag_rows = [
    ("Linearity", "Ramsey RESET (fitted^2, F)", reset_f, reset_p,
     "H0: functional form is linear", "Reject -> nonlinearity present; M3 is an approximation; M5 does not repair this"),
    ("Independence", "Durbin-Watson (country-sorted)", dw, np.nan,
     "around 2 = no serial correlation", "0.64 -> strong within-country serial correlation"),
    ("Homoscedasticity", "Breusch-Pagan LM", bp_stat, bp_p,
     "H0: constant error variance", "Reject -> use HC3 / clustered SE"),
    ("Normality", "Jarque-Bera", jb_stat, jb_p,
     "H0: normally distributed errors", "Reject; residuals left-skewed"),
    ("Normality", "Shapiro-Wilk", sw_stat, sw_p,
     "H0: normally distributed errors", "Reject, but n=593 so CLT protects coefficient inference"),
    ("Influence", f"Cook's D > 4/n ({cook_cut:.4f})", n_cook, np.nan,
     "screening threshold", "Flagged and inspected; retained, not deleted"),
    ("Influence", f"Leverage > 2k/n ({lev_cut:.4f})", n_lev, np.nan,
     "screening threshold", "Flagged observations are mostly small countries"),
    ("Collinearity", "Max VIF (full design)", np.nan, np.nan,
     "below 5 or 10 is acceptable", "see table_r3_vif.csv"),
    ("Joint effects", "Year dummies, joint F", float(np.ravel(year_test.fvalue)[0]),
     float(np.ravel(year_test.pvalue)[0]), "H0: all year effects zero", "Conventional test marginal; cluster-robust test rejects (see revised report)"),
]


def pstr(p):
    if pd.isna(p):
        return "—"
    return "<0.001" if p < 0.001 else f"{p:.3f}"


r2 = pd.DataFrame(diag_rows, columns=["Assumption", "Test", "Statistic", "p-value",
                                       "Null hypothesis", "Implication"])
r2["p-value"] = r2["p-value"].map(pstr)
r2["Statistic"] = r2["Statistic"].map(lambda x: "—" if pd.isna(x) else f"{x:,.3f}")
r2.to_csv(TAB / "table_r2_diagnostics.csv", index=False)
print("\n--- Table R2: diagnostics ---")
print(r2[["Test", "Statistic", "p-value"]].to_string(index=False))
print(f"Residual skew={skew:.3f}, kurtosis={kurt:.3f}; "
      f"SE(school): conventional={se_conv:.3f}, clustered={se_clu:.3f} "
      f"({(se_clu/se_conv-1)*100:.0f}% larger)")


# ---------------------------------------------------------------------------
# 4. Table R3 - VIF, both the full design and the core regressors
# ---------------------------------------------------------------------------
vif_full = pd.DataFrame({
    "Term": X.columns,
    "VIF": [variance_inflation_factor(X.values, i) for i in range(X.shape[1])],
})
vif_full = vif_full[vif_full.Term != "Intercept"].sort_values("VIF", ascending=False)
X_core = sm.add_constant(panel[["log_gdp", "school", "u5mr", "log_pop"]])
vif_core = pd.DataFrame({
    "Term": X_core.columns,
    "VIF": [variance_inflation_factor(X_core.values, i) for i in range(X_core.shape[1])],
})
vif_core = vif_core[vif_core.Term != "const"].sort_values("VIF", ascending=False)
vif_core["Scope"] = "core regressors only"
vif_full["Scope"] = "full design (incl. dummies)"
r3 = pd.concat([vif_core, vif_full[vif_full.Term.isin(["log_gdp", "school", "u5mr", "log_pop"])]],
               ignore_index=True)
r3.to_csv(TAB / "table_r3_vif.csv", index=False)
print("\n--- Table R3: VIF (core regressors) ---")
print(vif_core.to_string(index=False, float_format=lambda x: f"{x:.2f}"))


# ---------------------------------------------------------------------------
# 5. Table R4 - effect sizes with CIs, quoted by Part 3 in plain language
# ---------------------------------------------------------------------------
ci_conv = preferred.conf_int()
ci_clu = inference.conf_int()
effect_rows = []
for term, label, unit in [
    ("log_gdp", "log GDP per capita", "per 1-unit increase in log GDP (a doubling of income = +0.693)"),
    ("school", "Years of schooling", "per additional year of schooling"),
    ("u5mr", "Under-five mortality", "per additional death per 100 live births"),
    ("log_pop", "Log population", "per 1-unit increase in log headcount"),
]:
    b = preferred.params[term]
    effect_rows.append({
        "Term": label,
        "Coefficient": round(b, 4),
        "SE_conventional": round(preferred.bse[term], 4),
        "SE_clustered": round(inference.bse[term], 4),
        "CI_low_clustered": round(ci_clu.loc[term, 0], 4),
        "CI_high_clustered": round(ci_clu.loc[term, 1], 4),
        "p_clustered": float(inference.pvalues[term]),
        "Interpretation_unit": unit,
    })
r4 = pd.DataFrame(effect_rows)
r4.to_csv(TAB / "table_r4_effects.csv", index=False)

# a few derived quantities used in the write-up
b_gdp = preferred.params["log_gdp"]
b_school_m3 = preferred.params["school"]
b_school_m4 = models["M4"].params["school"]
b_school_m5 = models["M5"].params["school"]
b_int = models["M5"].params["log_gdp:school"]
derived = {
    "doubling_income_years": round(b_gdp * np.log(2), 3),
    "u5mr_one_sd_years": round(preferred.params["u5mr"] * panel.u5mr.std(), 3),
    "school_M3": round(b_school_m3, 3),
    "school_M4": round(b_school_m4, 3),
    "school_M5": round(b_school_m5, 3),
    "interaction_M5": round(b_int, 3),
    "R2_M3": round(preferred.rsquared, 4),
    "R2_M5": round(models["M5"].rsquared, 4),
    "year_joint_F": round(float(np.ravel(year_test.fvalue)[0]), 3),
    "year_joint_p": round(float(np.ravel(year_test.pvalue)[0]), 4),
    "se_inflation_pct": round((se_clu / se_conv - 1) * 100, 1),
}

summary = {
    "sample": {"n": N, "countries": N_COUNTRIES, "years": sorted(int(y) for y in panel.Year.unique())},
    "canonical_variable_names": {"school": "school_years", "u5mr": "u5_mortality"},
    "specifications": {k: {"formula": v[0].replace("life_exp", "Y"),
                           "se": v[1], "description": v[2],
                           "r2": round(models[k].rsquared, 4)}
                       for k, v in specs.items()},
    "preferred_model": "M3 pooled descriptive benchmark; cluster-robust inference from M3-clu",
    "diagnostics": {
        "RESET_F": round(reset_f, 2), "RESET_p": pstr(reset_p),
        "BP_LM": round(bp_stat, 2), "BP_p": pstr(bp_p),
        "JB": round(jb_stat, 2), "JB_p": pstr(jb_p),
        "Shapiro_W": round(sw_stat, 4), "Shapiro_p": pstr(sw_p),
        "Durbin_Watson": round(dw, 3),
        "n_cook_flagged": n_cook, "cook_cutoff": round(cook_cut, 4),
        "n_leverage_flagged": n_lev, "leverage_cutoff": round(lev_cut, 4),
        "max_vif_core": round(vif_core.VIF.max(), 2),
        "resid_skew": round(skew, 3), "resid_kurtosis": round(kurt, 3),
    },
    "key_effects": r4.to_dict(orient="records"),
    "derived": derived,
    "handoff_note": ("Baseline outputs only. M3 is the pooled descriptive benchmark with country-clustered "
                     "inference from M3-clu (139 clusters). M4 omits year effects and is NOT a clean "
                     "within-country estimate. See 03_revision_robustness.py and the revised report "
                     "for M4b and the corrected interpretation. Associations are not causal effects."),
}
with open(TAB / "results_summary.json", "w") as f:
    json.dump(summary, f, indent=2, ensure_ascii=False)
print("\n--- results_summary.json written ---")


# ---------------------------------------------------------------------------
# 6. Numbered diagnostic figures
# ---------------------------------------------------------------------------
def savefig(name):
    path = FIG / name
    plt.tight_layout()
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    print("  figure:", path.name)


# D1 residuals vs fitted
fig, ax = plt.subplots(figsize=(7.2, 4.6))
ax.scatter(fitted, resid, s=18, alpha=0.5, color="#1F618D", edgecolor="none")
ax.axhline(0, color="black", lw=1, ls="--")
ax.set(xlabel="Fitted values", ylabel="Residuals",
       title="D1  Residuals vs fitted (M3)")
savefig("fig_d1_residuals_fitted.png")

# D2 scale-location
fig, ax = plt.subplots(figsize=(7.2, 4.6))
std_res = infl.resid_studentized_internal
ax.scatter(fitted, np.sqrt(np.abs(std_res)), s=18, alpha=0.5, color="#7D6608", edgecolor="none")
ax.set(xlabel="Fitted values", ylabel="sqrt(|studentised residuals|)",
       title="D2  Scale-location (M3)")
savefig("fig_d2_scale_location.png")

# D3 normal Q-Q
fig, ax = plt.subplots(figsize=(7.2, 4.6))
sm.qqplot(resid, line="45", fit=True, ax=ax, markerfacecolor="#B03A2E",
          markeredgecolor="none", alpha=0.5)
ax.set_title("D3  Normal Q-Q plot (M3)")
savefig("fig_d3_qq.png")

# D4 influence: Cook's distance with 4/n line
fig, ax = plt.subplots(figsize=(7.2, 4.6))
ax.vlines(np.arange(N), 0, cooks, color="grey", lw=0.8)
ax.scatter(np.arange(N), cooks, s=6, color="#1F618D", alpha=0.6)
ax.axhline(cook_cut, color="#B03A2E", lw=1.3, ls="--", label=f"4/n = {cook_cut:.4f}")
ax.set(xlabel="Observation (sorted by country, year)", ylabel="Cook's distance",
       title=f"D4  Influence (M3), {n_cook} cases above 4/n")
ax.legend(fontsize=9)
savefig("fig_d4_influence.png")

# D5 component-plus-residual for schooling (the sign-flip variable)
x_school = panel["school"].values
b_school = preferred.params["school"]
partial = resid.values + b_school * (x_school - x_school.mean())
fig, ax = plt.subplots(figsize=(7.2, 4.6))
ax.scatter(x_school, partial, s=18, alpha=0.45, color="#1F618D", edgecolor="none")
slope, intercept = np.polyfit(x_school, partial, 1)
grid = np.linspace(x_school.min(), x_school.max(), 100)
ax.plot(grid, intercept + slope * grid, color="#B03A2E", lw=1.8,
        ls="--", label=f"partial slope = {slope:.3f}")
ax.set(xlabel="Years of schooling", ylabel="Partial residual + fitted component",
       title="D5  Component-plus-residual: schooling (M3)")
ax.legend(fontsize=9)
savefig("fig_d5_component_residual.png")

# D6 residuals in panel order (serial correlation)
fig, ax = plt.subplots(figsize=(7.2, 4.6))
ax.plot(np.arange(N), resid.values, lw=0.8, color="#7D6608")
ax.axhline(0, color="black", lw=1, ls="--")
ax.set(xlabel="Observation (country, then year)", ylabel="Residual",
       title=f"D6  Residuals in panel order (DW = {dw:.2f})")
savefig("fig_d6_residuals_order.png")

# D0 four-panel composite, ready to drop into the report as Figure 3
fig, axes = plt.subplots(2, 2, figsize=(11, 8))
axes[0, 0].scatter(fitted, resid, s=12, alpha=0.45, color="#1F618D", edgecolor="none")
axes[0, 0].axhline(0, color="black", lw=1, ls="--")
axes[0, 0].set(title="Residuals vs fitted", xlabel="Fitted", ylabel="Residuals")
sm.qqplot(resid, line="45", fit=True, ax=axes[0, 1], markerfacecolor="#B03A2E",
          markeredgecolor="none", alpha=0.45)
axes[0, 1].set_title("Normal Q-Q")
axes[1, 0].scatter(fitted, np.sqrt(np.abs(std_res)), s=12, alpha=0.45,
                   color="#7D6608", edgecolor="none")
axes[1, 0].set(title="Scale-location", xlabel="Fitted", ylabel="sqrt(|studentised|)")
axes[1, 1].vlines(np.arange(N), 0, cooks, color="grey", lw=0.7)
axes[1, 1].axhline(cook_cut, color="#B03A2E", lw=1.2, ls="--")
axes[1, 1].set(title="Cook's distance", xlabel="Observation", ylabel="Cook's D")
fig.suptitle("Diagnostic plots for the preferred model (M3)", fontsize=13, fontweight="bold")
savefig("fig_d0_panel.png")


# ---------------------------------------------------------------------------
# 7. results_tables.docx - publication-style Word tables
# ---------------------------------------------------------------------------
def set_cell(cell, text, bold=False, header=False, align=WD_ALIGN_PARAGRAPH.CENTER, size=8):
    cell.text = ""
    p = cell.paragraphs[0]
    p.alignment = align
    for i, part in enumerate(str(text).split("\n")):
        if i:
            p.add_run().add_break()
        run = p.add_run(part)
        run.font.name = "Times New Roman"
        run.font.size = Pt(size)
        if bold or header:
            run.bold = True
        if header:
            run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
    p.paragraph_format.space_after = Pt(0)
    if header:
        tcPr = cell._tc.get_or_add_tcPr()
        shd = OxmlElement("w:shd")
        shd.set(qn("w:val"), "clear")
        shd.set(qn("w:fill"), HEADER_HEX)
        tcPr.append(shd)


def add_word_table(doc, headers, rows, widths, size=8, first_col_left=True):
    t = doc.add_table(rows=1, cols=len(headers))
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    for j, h in enumerate(headers):
        set_cell(t.rows[0].cells[j], h, header=True, size=size)
    for i, row in enumerate(rows):
        cells = t.add_row().cells
        for j, val in enumerate(row):
            align = WD_ALIGN_PARAGRAPH.LEFT if (j == 0 and first_col_left) else WD_ALIGN_PARAGRAPH.CENTER
            set_cell(cells[j], val, bold=(j == 0), align=align, size=size)
            if i % 2 == 1:
                tcPr = cells[j]._tc.get_or_add_tcPr()
                shd = OxmlElement("w:shd")
                shd.set(qn("w:val"), "clear")
                shd.set(qn("w:fill"), SHADE_HEX)
                tcPr.append(shd)
    for row in t.rows:
        for j, w in enumerate(widths):
            row.cells[j].width = Cm(w)
    tblPr = t._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        e = OxmlElement(f"w:{edge}")
        e.set(qn("w:val"), "single")
        e.set(qn("w:sz"), "4")
        e.set(qn("w:color"), "B7C4D1")
        borders.append(e)
    tblPr.append(borders)
    return t


def caption(doc, text):
    p = doc.add_paragraph()
    run = p.add_run(text)
    run.bold = True
    run.font.size = Pt(9)
    run.font.color.rgb = ACCENT
    p.paragraph_format.space_before = Pt(10)
    p.paragraph_format.space_after = Pt(4)


def note(doc, text):
    p = doc.add_paragraph()
    run = p.add_run(text)
    run.italic = True
    run.font.size = Pt(8.5)
    p.paragraph_format.space_after = Pt(8)


wdoc = Document()
sec = wdoc.sections[0]
sec.orientation = WD_ORIENT.LANDSCAPE
sec.page_width, sec.page_height = Cm(29.7), Cm(21.0)
sec.left_margin = sec.right_margin = Cm(1.8)
sec.top_margin = sec.bottom_margin = Cm(1.6)

p = wdoc.add_paragraph()
r = p.add_run("Part 2 - Baseline Modelling and Diagnostic Outputs (Provenance Copy)")
r.bold = True
r.font.size = Pt(15)
r.font.color.rgb = ACCENT
p = wdoc.add_paragraph()
r = p.add_run("MTH413 Assignment 2  |  Supplied analysis panel (n=593, 139 countries, 2000-2020)  |  "
              "Generated by 02_models_and_diagnostics.py - baseline outputs.")
r.font.size = Pt(9)

caption(wdoc, "Table R1 - Baseline regression output. Coefficient with the covariance-specific "
              "standard error in parentheses. *** p<0.001, ** p<0.01, * p<0.05. M3 is the "
              "pooled descriptive benchmark; M3-clu supplies country-clustered inference.")
cols = ["Term"] + list(models.keys())
add_word_table(wdoc, cols, r1.values.tolist(), [3.6] + [2.95] * len(models), size=7.6)
note(wdoc, "All models include an intercept. 'SE type' refers to the covariance estimator used "
           "for the standard errors in parentheses. M4 includes country fixed effects only "
           "(year effects are omitted to match Member A's data dictionary).")

caption(wdoc, "Table R2 - Assumption diagnostics for the preferred model (M3).")
add_word_table(wdoc, list(r2.columns), r2.values.tolist(),
               [3.0, 5.3, 3.0, 2.4, 5.2, 7.4], size=8)
note(wdoc, "DW is computed on residuals sorted by country then year. Cook's D and leverage are "
           "screening devices, not deletion rules: flagged observations were inspected and retained.")

caption(wdoc, "Table R3 - Variance inflation factors. Values below 5 (and certainly below 10) "
              "indicate collinearity is present but not disabling.")
add_word_table(wdoc, ["Term", "VIF", "Scope"],
               r3[["Term", "VIF", "Scope"]].assign(
                   VIF=lambda d: d.VIF.map(lambda x: f"{x:.2f}")).values.tolist(),
               [6.0, 4.0, 12.0], size=8.5)

caption(wdoc, "Table R4 - Key coefficients and uncertainty. CIs use country-clustered standard "
              "errors (139 clusters).")
r4_word = r4.copy()
r4_word["p_clustered"] = r4_word["p_clustered"].map(pstr)
r4_word["CI (95%, clustered)"] = r4_word.apply(
    lambda x: f"[{x.CI_low_clustered:.3f}, {x.CI_high_clustered:.3f}]", axis=1)
show = r4_word[["Term", "Coefficient", "SE_conventional", "SE_clustered",
                "CI (95%, clustered)", "p_clustered", "Interpretation_unit"]]
add_word_table(wdoc, list(show.columns), show.values.tolist(),
               [3.6, 2.3, 2.5, 2.5, 3.5, 2.2, 9.7], size=8)

note(wdoc, "Derived quantities from this baseline script: a doubling of income is associated with "
           f"{derived['doubling_income_years']} extra years of life expectancy; a one-SD difference "
           f"in child mortality corresponds to {derived['u5mr_one_sd_years']} years. The schooling "
           f"coefficient is {derived['school_M3']} in M3 and {derived['school_M4']} in M4. "
           "M4 omits year effects; see the revised report and 03_revision_robustness.py.")

wdoc.save(ROOT / "results_tables.docx")
print("\n--- results_tables.docx written ---")

print("\n=== PART 2 MODEL RUN COMPLETE ===")
