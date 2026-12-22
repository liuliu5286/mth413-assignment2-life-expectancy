# Data dictionary and sample note — MTH413 Assignment 2 (revised)

**Analysis file:** `analysis_panel.xlsx` (593 rows, 11 columns, one sheet).
**Raw inputs:** five archived OWID grapher CSVs in `data/`, downloaded 8 December 2026.
**Version:** revised documentation, 17 December 2026. This file supersedes the original hand-off notes (the original wording about a “balanced panel”, a clean “within-country” M4 coefficient, and the claim that a sign reversal was a finding is not supported and should not be submitted).

## 1. Unit of observation and structure

Each row is a country–wave observation. The panel is **unbalanced**:

- 105 countries are observed in all five waves (525 rows);
- 34 countries are observed only in 2015 and 2020 (68 rows);
- total: 593 rows, 139 countries;
- observations by wave: 2000 = 105, 2005 = 105, 2010 = 105, 2015 = 139, 2020 = 139.

Rows are sorted by `Code`, then `Year`. No random numbers are generated.

## 2. Variables

| Column | Type | Unit / definition |
|---|---|---|
| Entity | string | OWID country name |
| Code | string | ISO3 code; `OWID_WRL` is the World aggregate |
| Year | integer | 2000, 2005, 2010, 2015, 2020 |
| life_exp | continuous | period life expectancy at birth, years |
| gdp_pc | continuous | GDP per capita, constant 2021 international dollars PPP |
| school_years | continuous | mean completed schooling, population aged 15–64, years |
| u5_mortality | continuous | under-five deaths per 100 live births (not per 1,000) |
| population | continuous | total persons |
| region | categorical | OWID region: Africa, Asia, Europe, North America, Oceania, South America |
| log_gdp | continuous | natural logarithm of gdp_pc |
| log_pop | continuous | natural logarithm of population |

The raw OWID files in `data/` use the original headers `Life expectancy`, `GDP per capita`, `Average years of schooling`, `Under-five mortality rate (selected)`, `Population`, and `World region according to OWID`. `01_design_data.py` maps them to the names above.

## 3. Merge, exclusions and missingness

1. Successive inner joins on `Entity + Code + Year` across the full source histories produce **807 matched rows** for 140 entities at seven waves, 1990–2020.
2. Restricting to the five target waves 2000–2020 leaves **598 rows**.
3. The only non-country entity is `World` (code `OWID_WRL`). It has no OWID region; excluding its five rows removes the only missing values in the target-year merged data and leaves **593 rows and 139 countries**.
4. The inner merge itself has already excluded the 34 partial countries’ non-existent earlier matched rows; they are not rows dropped for missing values from the 598. No imputation is used.

## 4. Descriptive statistics (n = 593)

| Variable | Mean | SD | Min | Median | Max |
|---|---:|---:|---:|---:|---:|
| life_exp (years) | 70.79 | 8.95 | 43.61 | 72.56 | 84.67 |
| gdp_pc (2021 int-$ PPP) | 23,294 | 23,881 | 712 | 13,887 | 131,434 |
| log_gdp | 9.48 | 1.17 | 6.57 | 9.54 | 11.79 |
| school_years | 8.58 | 2.88 | 1.13 | 8.90 | 13.74 |
| u5_mortality (per 100 live births) | 3.50 | 4.00 | 0.24 | 1.88 | 22.79 |
| population (millions) | 52.7 | 170.7 | 0.11 | 11.5 | 1,426.1 |

Correlations with life expectancy: log GDP 0.869; schooling 0.780; under-five mortality −0.903; log population −0.038.

## 5. Interpretation cautions for downstream use

- Do **not** describe the sample as balanced. The 34 two-wave countries enter only in 2015/2020 and differ in average income, longevity and child mortality from the 105 full-panel countries.
- M3 has year and region fixed effects with country-clustered inference. It is a pooled descriptive benchmark, not a causal model.
- M4 has country effects only and **omits year effects**; its positive schooling coefficient is not a clean within-country estimate.
- M4b adds country and year effects jointly. In the supplied data its schooling coefficient is −0.067 (clustered SE 0.198, p = .736). This is imprecise evidence of essentially no conditional within-country linear association, not proof of no causal effect.
- Child mortality is the only covariate whose negative association remains clear across all specifications. Its coefficient partly reflects mechanical inclusion in period life expectancy.
- The added analysis is implemented in `03_revision_robustness.py`; see `revision_outputs/revised_results_summary.json` for verified values. The original `baseline_outputs/results_summary_original.json` is retained for provenance only; its `handoff_note` expresses the superseded interpretation.
