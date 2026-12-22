"""
01_design_data.py - MTH413 Assignment 2
Member A: research design and data foundation.

Scope (this is exactly Sections 1-3 of the report's analysis.py):
    download -> merge -> clean -> descriptive statistics -> Figure 1 & Figure 3

Outputs (written to outputs/, names identical to the report's analysis.py):
    analysis_panel.csv        clean data handed to Member B (593 rows expected)
    table1_descriptives.csv   report Table 1
    table2_correlations.csv   Pearson correlations quoted in Section 3.4
    fig1_scatter.png          report Figure 1
    fig3_regions.png          report Figure 3

Run:
    python 01_design_data.py                 # use existing ./data CSVs
    python 01_design_data.py --download      # fetch the five OWID CSVs first

Data: five real-world Our World in Data grapher CSVs (no simulated data).
Full variable definitions and cleaning decisions: see data_dictionary.md.
Downstream: Member B fits the models on outputs/analysis_panel.csv.
"""

from pathlib import Path
import argparse
import urllib.request

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUT = ROOT / "outputs"

YEARS = [2000, 2005, 2010, 2015, 2020]

# name -> (value column in the OWID CSV, exact download URL)
SOURCES = {
    "life-expectancy": (
        "Life expectancy",
        "https://ourworldindata.org/grapher/life-expectancy.csv",
    ),
    "gdp-per-capita-worldbank": (
        "GDP per capita",
        "https://ourworldindata.org/grapher/gdp-per-capita-worldbank.csv",
    ),
    "mean-years-of-schooling": (
        "Average years of schooling",
        "https://ourworldindata.org/grapher/mean-years-of-schooling.csv",
    ),
    "child-mortality": (
        "Under-five mortality rate (selected)",
        "https://ourworldindata.org/grapher/child-mortality.csv",
    ),
    "population": (
        "Population",
        "https://ourworldindata.org/grapher/population.csv",
    ),
}
REGION_COL = "World region according to OWID"


def download_all(data_dir: Path) -> None:
    """Fetch the five OWID grapher CSVs. Network access required."""
    data_dir.mkdir(parents=True, exist_ok=True)
    for name, (_, url) in SOURCES.items():
        dest = data_dir / f"{name}.csv"
        if dest.exists():
            print(f"  keep   {dest.name} (already present)")
            continue
        req = urllib.request.Request(url, headers={"User-Agent": "MTH413-Assignment2/1.0"})
        with urllib.request.urlopen(req, timeout=120) as r, open(dest, "wb") as f:
            f.write(r.read())
        print(f"  saved  {dest.name}  <- {url}")


def load(name: str, value_col: str, data_dir: Path) -> pd.DataFrame:
    df = pd.read_csv(data_dir / f"{name}.csv")
    return df.rename(columns={value_col: "value"})[["Entity", "Code", "Year", "value"]]


def build_panel(data_dir: Path) -> tuple[pd.DataFrame, dict]:
    life = load("life-expectancy", SOURCES["life-expectancy"][0], data_dir)
    gdp = load("gdp-per-capita-worldbank", SOURCES["gdp-per-capita-worldbank"][0], data_dir)
    edu = load("mean-years-of-schooling", SOURCES["mean-years-of-schooling"][0], data_dir)
    u5mr = load("child-mortality", SOURCES["child-mortality"][0], data_dir)
    pop = load("population", SOURCES["population"][0], data_dir)

    # region comes from the GDP file; keep it as a separate lookup table
    region = pd.read_csv(data_dir / "gdp-per-capita-worldbank.csv")[
        ["Entity", "Code", "Year", REGION_COL]
    ].rename(columns={REGION_COL: "region"})

    panel = (
        life.rename(columns={"value": "life_exp"})
        .merge(gdp.rename(columns={"value": "gdp_pc"}), on=["Entity", "Code", "Year"], how="inner")
        .merge(edu.rename(columns={"value": "school_years"}), on=["Entity", "Code", "Year"], how="inner")
        .merge(u5mr.rename(columns={"value": "u5_mortality"}), on=["Entity", "Code", "Year"], how="inner")
        .merge(pop.rename(columns={"value": "population"}), on=["Entity", "Code", "Year"], how="inner")
        .merge(region, on=["Entity", "Code", "Year"], how="left")
    )

    n_before = len(panel)
    # Aggregates (World, income groups, continents) have no ISO3 code -> drop them.
    panel = panel[panel["Code"].notna()].copy()
    n_after_code = len(panel)
    panel = panel[panel["Year"].isin(YEARS)].copy()
    panel = panel.dropna(
        subset=["life_exp", "gdp_pc", "school_years", "u5_mortality", "population", "region"]
    )
    panel = panel.sort_values(["Code", "Year"]).reset_index(drop=True)

    # Log transforms: GDP and population are strongly right-skewed.
    panel["log_gdp"] = np.log(panel["gdp_pc"])
    panel["log_pop"] = np.log(panel["population"])

    counts = {
        "raw_merge": n_before,
        "after_dropping_aggregates": n_after_code,
        "final_n": len(panel),
        "final_countries": int(panel["Code"].nunique()),
    }
    return panel, counts


def write_descriptives(panel: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    vars_desc = {
        "life_exp": "Life expectancy at birth (years)",
        "gdp_pc": "GDP per capita (2021 int-$ PPP)",
        "log_gdp": "log GDP per capita",
        "school_years": "Average years of schooling (15-64)",
        "u5_mortality": "Under-five mortality (per 100 live births)",
        "population": "Population (people)",
        "log_pop": "log population",
    }
    rows = []
    for col, label in vars_desc.items():
        s = panel[col]
        rows.append({
            "Variable": label,
            "N": int(s.notna().sum()),
            "Mean": s.mean(),
            "SD": s.std(),
            "Min": s.min(),
            "Median": s.median(),
            "Max": s.max(),
        })
    desc = pd.DataFrame(rows)
    desc.to_csv(out_dir / "table1_descriptives.csv", index=False)

    corr_cols = ["life_exp", "log_gdp", "school_years", "u5_mortality", "log_pop"]
    panel[corr_cols].corr().to_csv(out_dir / "table2_correlations.csv")
    return desc


def make_figures(panel: pd.DataFrame, out_dir: Path) -> None:
    sns.set_theme(style="whitegrid", context="paper", font_scale=0.9)
    plt.rcParams.update({"figure.dpi": 160, "savefig.dpi": 160, "font.family": "DejaVu Sans"})
    n = len(panel)

    # Figure 1 - bivariate relationships
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    specs = [
        ("log_gdp", "log GDP per capita (2021 int-$ PPP)", "#B03A2E"),
        ("school_years", "Average years of schooling", "#1F618D"),
        ("u5_mortality", "Under-five mortality (per 100 live births)", "#7D6608"),
    ]
    for ax, (x, xlab, col) in zip(axes, specs):
        ax.scatter(panel[x], panel["life_exp"], s=14, alpha=0.45, color=col, edgecolor="none")
        slope, intercept, r, _, _ = stats.linregress(panel[x], panel["life_exp"])
        grid = np.linspace(panel[x].min(), panel[x].max(), 100)
        ax.plot(grid, intercept + slope * grid, color="black", lw=1.4, ls="--")
        ax.set(xlabel=xlab, ylabel="Life expectancy (years)")
        ax.set_title(f"r = {r:.3f}", fontsize=10)
    fig.suptitle(f"Life expectancy and its main correlates, 2000-2020 (n = {n})", y=1.02, fontsize=12)
    fig.tight_layout()
    fig.savefig(out_dir / "fig1_scatter.png", bbox_inches="tight")
    plt.close(fig)

    # Figure 3 - regional trajectories
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for region, grp in panel.groupby("region"):
        yearly = grp.groupby("Year")["life_exp"].mean()
        ax.plot(yearly.index, yearly.values, marker="o", lw=1.8, label=region)
    ax.set(xlabel="Year", ylabel="Mean life expectancy (years)",
           title="Regional life-expectancy trajectories, 2000-2020")
    ax.legend(fontsize=8, ncol=3)
    fig.tight_layout()
    fig.savefig(out_dir / "fig3_regions.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Member A: data design and generation")
    parser.add_argument("--download", action="store_true", help="download OWID CSVs before building")
    args = parser.parse_args()

    if args.download:
        print("Downloading five OWID grapher CSVs:")
        download_all(DATA)

    panel, counts = build_panel(DATA)
    OUT.mkdir(parents=True, exist_ok=True)
    panel.to_csv(OUT / "analysis_panel.csv", index=False)

    print(f"\nRaw inner merge (all entities):       {counts['raw_merge']}")
    print(f"After dropping aggregates (no ISO3):  {counts['after_dropping_aggregates']}")
    print(f"Final analysis sample:                n={counts['final_n']}, "
          f"countries={counts['final_countries']}, years={sorted(panel.Year.unique())}")
    if counts["final_n"] != 593 or counts["final_countries"] != 139:
        print("NOTE: sample differs from the report's 593 / 139. OWID source data may have been "
              "updated; check before regenerating report tables.")

    desc = write_descriptives(panel, OUT)
    print("\n--- Table 1: Descriptive statistics ---")
    print(desc.to_string(index=False, float_format=lambda x: f"{x:,.2f}"))
    print("\ncorr(life_exp, log_gdp) =", round(panel[["life_exp", "log_gdp"]].corr().iloc[0, 1], 3),
          " corr(life_exp, u5_mortality) =",
          round(panel[["life_exp", "u5_mortality"]].corr().iloc[0, 1], 3))

    make_figures(panel, OUT)
    print("\nFiles written to", OUT)


if __name__ == "__main__":
    main()
