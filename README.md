# Infrastructure and childhood malaria in Africa

Analysis code for manuscript Results 2-4, covering infrastructure accessibility, distributional inequality, climate and childhood malaria prevalence in a 2014-2024 ADM1-year panel.

**This public repository contains code only. Input data, numerical reference tables and generated results are not distributed.**

## Installation

Use Python 3.11:

```bash
python -m pip install -r requirements.txt
```

## Run the analyses locally

Provide a private input workbook with the columns documented in [DATA.md](DATA.md):

```bash
python run_analysis.py --input "/path/to/private/panel.xlsx"
```

All three results run from this single entry point. Outputs are written locally to `outputs/`. No ArcGIS, Microsoft Office, application-specific Python runtime or network connection is required after dependency installation.

Individual parts and custom output locations are supported:

```bash
python run_analysis.py --input "/path/to/private/panel.xlsx" --parts 2
python run_analysis.py --input "/path/to/private/panel.xlsx" --parts 3
python run_analysis.py --input "/path/to/private/panel.xlsx" --parts 4
python run_analysis.py --input "/path/to/private/panel.xlsx" --out my_outputs
python run_analysis.py --help
```

## Analyses

### Results 2

Six fixed manuscript specifications include ADM1 and year fixed effects. Continuous predictors use pooled means and sample standard deviations. Squares and interactions are formed from standardized predictors. The outcome retains its original prevalence-per-100-children scale. Inference uses ADM1-clustered CR1 covariance and Student-t tests with `G - 1` degrees of freedom.

M1 includes three accessibility indicators and climate, hydrological and built-area controls. M2 adds the flood-area quadratic term. M3-M5 separately add social, economic and environmental Gini indices. M6 includes all infrastructure indicators, controls, the flood quadratic term, and economic Gini multiplied by heat.

Figure 2d uses a separately estimated model with the M6 specification and original pooled scaling. Its horizontal axis is annual-mean UTCI; its vertical axis is the economic Gini marginal effect per original pooled SD. Intervals use the full coefficient covariance matrix. The histogram uses the same estimation sample as the curve.

```text
ME_G(H) = beta_G + eta * (H - mean_H) / SD_H
```

Preprocessing is implemented in `common_sample`, `fit_figure2d` and `cf_prepare_data`. The script retains the manuscript's supplementary checks using Driscoll-Kraay covariance, winsorization, infrastructure lags, balanced panels, time windows and a logit outcome. Model-search routines and unrelated exploratory plots are omitted.

### Results 3

Panels a-c compare fitted factual childhood malaria prevalence with predictions holding a single infrastructure indicator at its ADM1-specific 2014 value. Other conditions and fitted fixed effects remain identical. Annual contrasts use equal ADM1 weights within the retained baseline cohort.

Panel d is a difference of counterfactual contrasts:

```text
[Y(G_t, H75) - Y(G_2014, H75)] - [Y(G_t, H25) - Y(G_2014, H25)]
```

`H25` and `H75` are the fitted sample's heat percentiles. The default region-stratified paired ADM1 bootstrap uses 2,000 refits with seed `20261009`. These settings can be changed with `--bootstrap` and `--seed`. Bootstrap intervals are exported locally; figures display point predictions. Contrasts are model-based prevalence differences, rather than case counts or identified causal effects.

### Results 4

Priorities use 2022-2024 means. Each priority score equally weights the childhood prevalence percentile and the corresponding infrastructure-condition percentile. Ties receive average ranks; priority ties are resolved by childhood prevalence and ADM1 identifier.

The four dimensions are economic accessibility, environmental accessibility scarcity, social inequality, and a joint heat/economic-inequality index. The joint index averages component percentiles and is ranked again. It is distinct from the regression interaction term. Coverage counts target ADM1 units, rather than children or cases. The main prevalence threshold is 25%; supplementary thresholds are 10% and 35%, with strict greater-than comparisons.

## Local outputs

| Folder | Generated content |
| --- | --- |
| `outputs/results2/` | Table 1 and supplementary regressions, Figure 2d, Figure 2a-c map-ready source values, tables and model metadata |
| `outputs/results3/` | Figure 3 and individual panels, annual contrasts and bootstrap intervals, coefficients and heat-scenario components |
| `outputs/results4/` | Figure 4a/c and supplementary coverage plots, complete rankings, cumulative coverage and Figure 4b map classes |

CSV and Excel results remain local. Figure 2a-c and Figure 4b are provided as map-ready source tables; original ArcGIS boundary files and layouts are outside the code. Upstream infrastructure mapping and Results 1 are also outside this repository.

## Code checks

The mathematical tests use synthetic data and do not require the study data:

```bash
python -m unittest discover -s tests -v
```

They compare fixed-effects estimation, clustered covariance and bootstrap contrasts with independent dummy-variable OLS, and check ranking ties, thresholds and map classes. The GitHub Actions workflow runs these data-free checks.

If private reference tables are available locally, optional numerical comparisons can be enabled:

```bash
python run_analysis.py --input "/path/to/private/panel.xlsx" --reference-dir "/path/to/private/reference"
```

Without that option, reference comparison is recorded as `NOT_REQUESTED`. Reference bootstrap intervals are compared only with the default bootstrap count and seed. The repository ignores data workbooks, CSV results, private data/reference folders and generated outputs.
