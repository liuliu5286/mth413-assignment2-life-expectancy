# MTH413 Assignment 2 — Life Expectancy, Income, Schooling and Child Mortality

Reproducible Python code and archived inputs for a cross-country analysis of period life expectancy in **593 country–year observations from 139 countries, 2000–2020** (five-year waves). The project uses five public Our World in Data (OWID) series and multiple linear regression with alternative fixed-effects and covariance specifications.

> **Scientific note.** The panel is **unbalanced**: 105 countries appear in all five waves and 34 only in 2015 and 2020. The preferred pooled model M3 is a descriptive benchmark. A country-effects model that omits year effects (M4) is *not* clean within-country evidence. The added two-way fixed-effects model M4b gives a schooling coefficient of −0.067 (country-clustered SE 0.198, p = .736). The evidence is fragile and should not be described as a positive within-country schooling effect or a confirmed sign reversal.

## Repository contents

| Path | Purpose |
|---|---|
| `01_design_data.py` | Original data-design script: download/read OWID CSVs, inner-join by `Entity + Code + Year`, filter to five waves, document sample construction, and generate Table 1, correlations, and the scatter/regional figures. |
| `02_models_and_diagnostics.py` | Cleaned baseline modelling script: fits M1–M5 and the M3-HC3/M3-clu covariance variants and regenerates original diagnostic tables and figures. Comments and printed notes that previously overclaimed the M4 education result were corrected; the numerical baseline estimates are unchanged. |
| `03_revision_robustness.py` | Authoritative revised analysis: refits all models from the supplied workbook, adds two-way fixed-effects **M4b**, balanced-subset checks, RESET for M5, cluster-robust year tests, VIFs, influence sensitivity, delta-method marginal slopes, and draws the revised Figure 3. |
| `analysis_panel.xlsx` | Supplied analysis workbook: 593 rows × 11 columns, read-only input. Contains raw variables, region, and derived natural logs. |
| `data/*.csv` | Archived raw OWID grapher CSVs downloaded 8 December 2026. |
| `data_dictionary.md` | Corrected variable definitions, sample structure, missingness and interpretation cautions. |
| `baseline_outputs/` | Original result tables/summary JSON supplied with the project, plus the diagnostic composite `fig_d0_panel.png`. Retained for provenance; interpretive hand-off notes in the original JSON are superseded. |
| `revision_outputs/` | Machine-readable outputs from `03_revision_robustness.py` and the new marginal-effects figure. |
| `requirements_reanalysis.txt` | Exact packages used to run and test the added revision script. |

## Data sources

Raw files in `data/` are the archived downloads used in the analysis. Original endpoints (accessed 8 December 2026):

1. Life expectancy — https://ourworldindata.org/grapher/life-expectancy.csv
2. GDP per capita, World Bank, constant 2021 international dollars PPP — https://ourworldindata.org/grapher/gdp-per-capita-worldbank.csv
3. Mean years of schooling — https://ourworldindata.org/grapher/mean-years-of-schooling.csv
4. Child mortality — https://ourworldindata.org/grapher/child-mortality.csv
5. Population — https://ourworldindata.org/grapher/population.csv

OWID compiles and harmonises these series from providers including the UN, WHO, World Bank, Gapminder, Barro–Lee/Lee–Lee and HYDE. The GDP file also provides the OWID regional classification. Cite OWID and the primary providers when reusing the data; raw providers' terms apply.

## Quick start: reproduce the revised results

Tested on Windows x64 with Python **3.12.14**, NumPy **2.3.5**, pandas **3.0.1**, openpyxl **3.1.5**, Pillow **12.3.0**.

```bash
python -m pip install -r requirements_reanalysis.txt
python 03_revision_robustness.py
```

The script reads `analysis_panel.xlsx` from the repository root, never modifies it, and writes to `revision_outputs/`:

- `revised_results_summary.json` — sample structure, model estimates, diagnostics, marginal effects, sensitivity;
- `coefficients_revised.csv`;
- `marginal_effects_M5.csv` and `.json`;
- `fig3_marginal_schooling.png`.

No random numbers are generated; no random seed is required.

Expected check values:

| Quantity | Value |
|---|---:|
| Observations / countries | 593 / 139 |
| Countries with 5 waves / 2 waves | 105 / 34 |
| Observations by wave, 2000–2020 | 105, 105, 105, 139, 139 |
| M3 R² | .8852 |
| M3 log GDP | 3.2924 (cluster SE .4286) |
| M3 schooling | −.3672 (cluster SE .1766, p = .0376) |
| M3 under-five mortality | −1.2070 (cluster SE .1413) |
| M3 log population | .2982 (cluster SE .1873, p = .1113) |
| M4b schooling (country + year FE) | −.0669 (cluster SE .1982, p = .7357) |
| M5 interaction | .5074 (cluster SE .1061) |
| RESET F: M3 / M5 | 166.05 / 82.01 |

## Reproduce from raw CSVs (full baseline environment)

The original baseline pipeline was reported to run in Python **3.13.12** on Windows. Its packages were NumPy, pandas, SciPy, statsmodels, Matplotlib, seaborn and python-docx. `requirements.txt` lists the packages without claiming exact pins that were unavailable in the archived hand-off; if strict version locking of the original pipeline is needed, generate a lock from the original environment.

```bash
python -m pip install -r requirements.txt
python 01_design_data.py          # reads archived data/*.csv; optional --download re-fetches current OWID files
python 02_models_and_diagnostics.py
```

`01_design_data.py` writes `outputs/analysis_panel.csv`, descriptive/correlation CSVs and the two descriptive PNGs. The archived `analysis_panel.xlsx` is the workbook actually modelled; its values match the rebuilt panel. OWID may revise historical series, so a fresh `--download` can differ from the archived version.

`02_models_and_diagnostics.py` reads `analysis_panel.xlsx` from the repository root and writes baseline CSV/Word tables under `tables/` and diagnostic figures under `diagnostics_figures/`. It regenerates the baseline estimates and figures; the corrected inferential conclusions are those in `03_revision_robustness.py` and the revised report.

### Why the raw merge gives 807 → 598 → 593

- Sequential inner joins across the full histories produce **807** matched rows for **140** entities at seven waves, 1990–2020.
- Restricting to 2000, 2005, 2010, 2015 and 2020 leaves **598** rows.
- The only non-country entity is `World`, code `OWID_WRL`. It has no region; excluding its five rows removes the only missing values and leaves **593** rows, **139** countries.
- The 34 countries with only two waves are already absent from earlier matched rows; they are not rows with missing values among the 598. No imputation is used.

## Key specification map

| Model | Regressors / effects | Covariance / inference | Role |
|---|---|---|---|
| M1 | log GDP, schooling, under-five mortality, log population | conventional OLS | Baseline |
| M2 | M1 + year effects | conventional OLS | Common shocks |
| M3 | M1 + year + region effects | conventional OLS for coefficients; clustered inference reported as M3-clu | Pooled descriptive benchmark |
| M3-HC3 | same as M3 | HC3 | Heteroskedasticity-robust check; ignores within-country correlation |
| M3-clu | same as M3 | clustered by country (139 clusters, CR1 finite-sample correction) | Preferred inference for M3 |
| M4 | M1 + country effects only, **no year effects** | clustered by country | Sensitivity only; not clean within-country estimate |
| M4b | M1 + country effects + year effects | clustered by country | Added two-way FE within-country check |
| M5 | M3 + log GDP × schooling | clustered by country; delta-method marginal effects | Exploratory moderation; still fails RESET |

Under-five mortality is measured **per 100 live births**, not per 1,000.

## Additional outputs and notes

- `baseline_outputs/results_summary_original.json` and `results_tables_original.docx` are the original generated numerical outputs. Earlier hand-off prose such as “education sign flips … a finding” is not supported by the revised two-way FE analysis and is retained only to preserve the audit trail.
- `03_revision_robustness.py` is self-contained apart from the packages pinned in `requirements_reanalysis.txt`. To keep the repository small, the archived baseline outputs are included rather than rerunning the original diagnostic plots here. The script generates the revised marginal-effects figure using Windows system fonts with a Pillow fallback.
- This repository contains code, data and results only; personal author details and submission metadata are intentionally not included.
