#!/usr/bin/env python3
"""Reproduce manuscript Results 2-4 from the supplied ADM1-year panel.

Run: python run_analysis.py --input /path/to/private/panel.xlsx
This file contains all analysis, inference, plotting and reference validation.
No ArcGIS, managed application runtime, network access or manuscript file is used.
"""
import os
for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import argparse
import hashlib
import json
import math
import platform
import sys
import time
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
from scipy import stats
from scipy.stats import rankdata, t
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
from matplotlib.patches import Patch
from matplotlib.offsetbox import AnchoredOffsetbox, VPacker, HPacker, TextArea, DrawingArea

ROOT = Path(__file__).resolve().parent
DEFAULT_BOOTSTRAP = 2000
DEFAULT_SEED = 20261009
ACCESS = ["social_access", "economic_access", "environment_access"]
GINI = ["social_gini", "economic_gini", "environment_gini"]
INFRA = ACCESS + GINI
CTRL = ["runoff", "soil_moisture", "precipitation", "heat", "flood_days", "flood_area", "built_area"]
BASE = INFRA + CTRL
M2_TERMS = ACCESS + CTRL + ["flood_area^2"]
M6_TERMS = BASE + ["flood_area^2", "economic_gini*heat"]
MODEL_TERMS = {
    "M1": ACCESS + CTRL,
    "M2": M2_TERMS,
    "M3": M2_TERMS + ["social_gini"],
    "M4": M2_TERMS + ["economic_gini"],
    "M5": M2_TERMS + ["environment_gini"],
    "M6": M6_TERMS,
}
HEADERS = {
    "id": "id", "year": "year", "Region": "region",
    "Infection prevalence (per 100 children)": "outcome",
    "Social inftastructure access": "social_access",
    "Economic inftastructure access": "economic_access",
    "Environment inftastructure access": "environment_access",
    "Gini of social inftastructure access": "social_gini",
    "Gini of economic inftastructure access": "economic_gini",
    "Gini of environment inftastructure access": "environment_gini",
    "Runoff": "runoff", "Soil moistrue": "soil_moisture",
    "Precipitation": "precipitation", "Heat exposure": "heat",
    "Average days of flood": "flood_days",
    "Percentage of areas flooded": "flood_area", "Built area": "built_area",
}
CF_VARIABLES = ["SocialAccess", "EconomicAccess", "EnvironmentalAccess", "SocialGini",
                "EconomicGini", "EnvironmentalGini", "Runoff", "SoilMoisture",
                "Precipitation", "Heat", "FloodDays", "FloodArea", "BuiltArea"]
CF_TERMS = CF_VARIABLES + ["FloodArea_sq", "EconomicGini_x_Heat"]
CF_TARGETS = ["EconomicAccess", "EnvironmentalAccess", "SocialGini", "EconomicGini"]
CF_SCENARIOS = CF_TARGETS[:3] + ["EconomicGini_HeatContrast"]
CF_REGIONS = ["East Africa", "West Africa", "Central Africa", "Southern Africa"]
CF_YEARS = np.arange(2014, 2025)
SPATIAL_DIMS = ("Econ", "Env", "Social", "GH")
SPATIAL_YEARS = (2022, 2023, 2024)
SPATIAL_THRESHOLDS = (10., 25., 35.)
SPATIAL_LABELS = {
    "Econ": "Economic infrastructure accessibility",
    "Env": "Environmental infrastructure scarcity",
    "Social": "Social infrastructure inequality",
    "GH": "Joint index of heat exposure and economic inequality",
}
SPATIAL_COLORS = {"Econ": "#c6a0c8", "Env": "#e7777c", "Social": "#e4d62d", "GH": "#7fafdb"}
SPATIAL_REGION_COLORS = {"East Africa": "#f6f0bf", "West Africa": "#cbd3e2",
                         "Central Africa": "#e8cbd4", "Southern Africa": "#c9dfcd"}
SPATIAL_FOCAL = ["outcome", "economic_access", "environment_access", "social_gini", "economic_gini", "heat"]
FIGURE2D_PAIR = ("economic_gini", "heat")


def read_panel(path):
    """Read once, preserve observed values, and require unique ADM1-year keys."""
    frame = pd.read_excel(path)
    frame.columns = frame.columns.str.strip()
    if frame.columns.duplicated().any():
        raise ValueError("Duplicate input headers after trimming whitespace.")
    missing = set(HEADERS) - set(frame.columns)
    if missing:
        raise ValueError("Missing input headers: " + str(sorted(missing)))
    raw = frame[list(HEADERS)].rename(columns=HEADERS).copy()
    if raw[["id", "year", "region"]].isna().any().any():
        raise ValueError("ADM1, year and macroregion identifiers are required.")
    for key in ["id", "region"]:
        raw[key] = raw[key].astype(str).str.strip()
    if raw.id.eq("").any() or not raw.region.isin(CF_REGIONS).all():
        raise ValueError("Empty ADM1 identifier or unexpected macroregion.")
    for key in ["year", "outcome"] + BASE:
        raw[key] = pd.to_numeric(raw[key], errors="coerce")
    if raw.year.isna().any() or not raw.year.isin(CF_YEARS).all():
        raise ValueError("Years must be integers from 2014 through 2024.")
    raw["year"] = raw.year.astype(int)
    if raw.duplicated(["id", "year"]).any():
        raise ValueError("ADM1-year keys must be unique.")
    if raw.groupby("id").region.nunique().max() != 1:
        raise ValueError("Macroregion labels must be constant within ADM1.")
    if not raw.outcome.dropna().between(0, 100).all():
        raise ValueError("Childhood malaria prevalence must be between 0 and 100.")
    for key in GINI:
        if not raw[key].dropna().between(0, 1).all():
            raise ValueError("Gini indices must be between 0 and 1.")
    if np.isinf(raw[["outcome"] + BASE].to_numpy(float)).any():
        raise ValueError("Infinite input values are not supported.")
    return raw.sort_values(["id", "year"]).reset_index(drop=True)


def common_sample(raw):
    """Table 1: complete cases; zeros remain. Retain pooled scaling for all parts."""
    d = raw.dropna(subset=["outcome"] + BASE).copy()
    scale = {key: (float(d[key].mean()), float(d[key].std(ddof=1))) for key in BASE}
    for key, (mean, sd) in scale.items():
        if not math.isfinite(sd) or sd <= 0:
            raise ValueError("A predictor has no positive finite sample SD: " + key)
        d["raw_" + key] = d[key]
        d[key] = (d[key] - mean) / sd
    return d, scale


def write_table(table, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False, encoding="utf-8-sig")


def write_json(value, path):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_workbook(tables, path):
    """Write numerical tables without requiring Excel, Word or a desktop runtime."""
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    wb = Workbook()
    wb.remove(wb.active)
    for name, frame in tables.items():
        ws = wb.create_sheet(name[:31])
        ws.append([str(c) for c in frame.columns])
        for values in frame.itertuples(index=False, name=None):
            clean = []
            for value in values:
                if isinstance(value, np.generic):
                    value = value.item()
                if value is None or (isinstance(value, float) and not math.isfinite(value)):
                    value = None
                clean.append(value)
            ws.append(clean)
        ws.freeze_panes = "A2"
        ws.auto_filter.ref = ws.dimensions
        for cell in ws[1]:
            cell.font = Font(bold=True, color="FFFFFF")
            cell.fill = PatternFill("solid", fgColor="365968")
            cell.alignment = Alignment(wrap_text=True, vertical="center")
        for cells in ws.columns:
            ws.column_dimensions[cells[0].column_letter].width = 30
        for row_cells in ws.iter_rows(min_row=2):
            for cell in row_cells:
                column_name = str(ws.cell(1, cell.column).value)
                if isinstance(cell.value, int):
                    cell.number_format = "#,##0"
                elif isinstance(cell.value, float):
                    cell.number_format = "0.000000"
                    if column_name == "p":
                        cell.number_format = "0.000E+00"
                if isinstance(cell.value, str) and "\n" in cell.value:
                    cell.alignment = Alignment(wrap_text=True, vertical="center")
        if name == "Table1":
            for cell in list(ws.rows)[1:]:
                ws.row_dimensions[cell[0].row].height = 44
    wb.save(path)


def stars(p):
    return "***" if p < .01 else "**" if p < .05 else "*" if p < .10 else ""


# Fixed-effects estimation and clustered inference

def absorb(A, groups, tol=1e-11, max_iter=1000):
    """Alternating orthogonal projections, valid for unbalanced panels."""
    R = np.asarray(A, float).copy()
    for it in range(max_iter):
        old = R.copy()
        for g in groups:
            count = np.bincount(g)
            means = np.column_stack([np.bincount(g, weights=R[:, j], minlength=len(count)) for j in range(R.shape[1])]) / count[:, None]
            R -= means[g]
        if np.max(np.abs(R - old)) < tol:
            return R
    raise RuntimeError('FE absorption did not converge')

def design(d, terms):
    vals = []
    for t in terms:
        if t.endswith('^2'):
            vals.append(d[t[:-2]].to_numpy() ** 2)
        elif '*' in t:
            a, b = t.split('*')
            vals.append(d[a].to_numpy() * d[b].to_numpy())
        else:
            vals.append(d[t].to_numpy())
    return np.column_stack(vals)

def fit(d, terms, cov='cluster', bandwidth=2):
    d = d.sort_values(['id', 'year']).copy()
    gi = pd.factorize(d.id)[0]
    gt = pd.factorize(d.year)[0]
    groups = [gi, gt]
    n = len(d)
    G = len(np.unique(gi))
    T = len(np.unique(gt))
    fe_rank = G + T - 1
    k = len(terms)
    R = absorb(np.column_stack([d.outcome.to_numpy(), design(d, terms)]), groups)
    y = R[:, 0]
    X = R[:, 1:]
    if np.linalg.matrix_rank(X) < k:
        raise ValueError('Rank deficient design: ' + str(terms))
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    u = y - X @ beta
    bread = np.linalg.inv(X.T @ X)
    scores = X * u[:, None]
    S = np.column_stack([np.bincount(gi, weights=scores[:, j]) for j in range(k)])
    Vc = bread @ (S.T @ S) @ bread * (G / (G - 1)) * ((n - 1) / (n - fe_rank - k))
    df = G - 1
    V = Vc
    if cov == 'dk':
        years = sorted(d.year.unique())
        gtime = pd.Categorical(d.year, categories=years).codes
        S = np.column_stack([np.bincount(gtime, weights=scores[:, j], minlength=len(years)) for j in range(k)])
        meat = S.T @ S
        for L in range(1, min(bandwidth, len(years) - 1) + 1):
            cross = np.zeros((k, k))
            for a, yr in enumerate(years):
                if yr - L in years:
                    cross += np.outer(S[a], S[years.index(yr - L)])
            meat += (1 - L / (bandwidth + 1)) * (cross + cross.T)
        V = bread @ meat @ bread * n / (n - fe_rank - k)
        df = len(years) - 1
    se = np.sqrt(np.maximum(np.diag(V), 0))
    p = 2 * stats.t.sf(np.abs(beta / se), df)
    crit = stats.t.ppf(0.975, df)
    ssr = float(u @ u)
    tss_twfe = float(y @ y)
    rawy = d.outcome.to_numpy()
    tss_total = float(np.sum((rawy - rawy.mean()) ** 2))
    r2 = 1 - ssr / tss_twfe
    r2_total = 1 - ssr / tss_total
    df_resid = n - fe_rank - k
    r2_adj = 1 - ssr / df_resid / (tss_total / (n - 1))
    return dict(terms=terms, beta=beta, V=V, Vcluster=Vc, se=se, p=p, df=df, n=n, G=G, years=d.year.nunique(), r2_twfe=r2, r2_total=r2_total, r2_adj=r2_adj, ssr=ssr, tss_total=tss_total, tss_twfe=tss_twfe, df_resid=df_resid, fe_rank=fe_rank, u=u, X=X, y=y, data=d)

def row(r, t, tag):
    i = r['terms'].index(t)
    b = r['beta'][i]
    se = r['se'][i]
    q = stats.t.ppf(0.975, r['df'])
    return dict(spec=tag, term=t, beta=b, se=se, ci_low=b - q * se, ci_high=b + q * se, p=r['p'][i], stars=stars(r['p'][i]), n=r['n'], adm1=r['G'], r2_total=r['r2_total'], r2_adj=r['r2_adj'], r2_twfe=r['r2_twfe'])

def allrows(r, tag):
    return [row(r, t, tag) for t in r['terms']]

def contrast(r, weights):
    w = np.array([weights.get(t, 0) for t in r['terms']])
    b = w @ r['beta']
    se = np.sqrt(max(w @ r['V'] @ w, 0))
    c = stats.t.ppf(0.975, r['df'])
    return (float(b), float(se), float(b - c * se), float(b + c * se))

def fit_figure2d(d, terms):
    """Re-estimate the fixed specification after excluding raw heat == 0.

    Original pooled scaling is retained; this is a separate refit from Table 1 M6.
    """
    sample = d.loc[d.raw_heat.ne(0)].copy()
    if sample.empty:
        raise ValueError('No observations remain after excluding zero heat')
    return fit(sample, list(terms))

# Results 2: fixed manuscript analyses



def paper_robustness(d, models):
    """Only checks needed for supplementary Tables S3-S5; no model search."""
    checks = {}
    checks["primary"] = (d, "cluster", 2)
    checks["DK_BW2"] = (d, "dk", 2)
    winsor = d.copy()
    for key in BASE:
        winsor[key] = winsor[key].clip(*winsor[key].quantile([.01, .99]))
    checks["winsor_X_1_99"] = (winsor, "cluster", 2)
    lag = d.sort_values(["id", "year"]).copy()
    previous_year = lag.groupby("id").year.shift()
    for key in INFRA:
        lag[key] = lag.groupby("id")[key].shift()
    lag = lag.loc[(lag.year - previous_year).eq(1)].dropna(subset=INFRA)
    checks["infrastructure_lag1"] = (lag, "cluster", 2)
    checks["DK_BW1"] = (d, "dk", 1)
    checks["DK_BW3"] = (d, "dk", 3)
    winsor_xy = winsor.copy()
    winsor_xy.outcome = winsor_xy.outcome.clip(*winsor_xy.outcome.quantile([.01, .99]))
    checks["winsor_XY_1_99"] = (winsor_xy, "cluster", 2)
    count = d.groupby("id").year.count()
    checks["min_11_years"] = (d.loc[d.id.isin(count[count >= 11].index)], "cluster", 2)
    for first, last in [(2014, 2019), (2019, 2024)]:
        checks[f"window_{first}_{last}"] = (d.loc[d.year.between(first, last)], "cluster", 2)
    for epsilon in [1e-4, 1e-3]:
        logit = d.copy()
        probability = (logit.outcome / 100).clip(epsilon, 1 - epsilon)
        logit.outcome = np.log(probability / (1 - probability))
        checks[f"logit_eps_{epsilon}"] = (logit, "cluster", 2)
    focus = {"M2": ["economic_access", "environment_access", "flood_days", "flood_area", "flood_area^2"],
             "M3": ["social_gini"], "M6": ["economic_gini*heat"]}
    rows = []
    for check, (sample, covariance, bandwidth) in checks.items():
        for model, terms in focus.items():
            result = models[model] if check == "primary" else fit(sample, MODEL_TERMS[model], covariance, bandwidth)
            for term in terms:
                item = row(result, term, model + "/" + check)
                item.update(model=model, check=check)
                rows.append(item)
    return pd.DataFrame(rows)


def figure2_sources(d, scale, models):
    """Local historical SD contrasts and GIS values used in Fig.2a-c."""
    rows = []
    for variable, model in [("economic_access", "M2"), ("environment_access", "M2"), ("social_gini", "M3")]:
        pooled_sd = scale[variable][1]
        observed_max = d["raw_" + variable].max()
        for ident, group in d.groupby("id"):
            mean = group["raw_" + variable].mean()
            local_sd = group["raw_" + variable].std(ddof=1)
            dz = local_sd / pooled_sd
            delta, se, low, high = contrast(models[model], {variable: dz})
            support = bool(mean + local_sd <= observed_max and mean + local_sd <= 1)
            rows.append(dict(id=ident, region=group.region.iloc[0], variable=variable, model=model,
                             n_years=len(group), mean_raw=mean, local_sd_raw=local_sd,
                             pooled_sd_raw=pooled_sd, step_z=dz, endpoint_raw=mean + local_sd,
                             delta_1sd=delta, se=se, ci_low=low, ci_high=high,
                             main_support=support, delta_1sd_supported=delta if support else np.nan))
    source = pd.DataFrame(rows)
    regional = []
    top10 = []
    for (variable, region), group in source.groupby(["variable", "region"]):
        values = group.delta_1sd_supported.dropna()
        regional.append(dict(variable=variable, region=region, adm1=len(group), supported_adm1=len(values),
                             mean=values.mean(), median=values.median(), p25=values.quantile(.25),
                             p75=values.quantile(.75), negative=int((values < 0).sum()), positive=int((values > 0).sum())))
    for variable, group in source.loc[source.main_support].groupby("variable"):
        ordered = group.assign(_magnitude=group.delta_1sd.abs()).sort_values(["_magnitude", "id"], ascending=[False, True])
        ordered = ordered.head(10).drop(columns="_magnitude").copy()
        ordered.insert(0, "rank", np.arange(1, len(ordered) + 1))
        top10.append(ordered)
    return source, pd.DataFrame(regional), pd.concat(top10, ignore_index=True)


def interaction_panel(d, scale, result, target, moderator, out):
    """Fig.2d: refit M6 after removing raw heat == 0, with pooled scaling fixed."""
    if (target, moderator) != FIGURE2D_PAIR:
        raise ValueError("Figure 2d requires target=economic_gini and moderator=heat.")
    result = fit_figure2d(d, result["terms"])
    sample = result["data"]
    values = sample.raw_heat
    minimum, maximum = float(values.min()), float(values.max())
    mean, sd = scale["heat"]
    term = target + "*" + moderator
    curves = []
    for value in np.linspace(minimum, maximum, 1001):
        z = (value - mean) / sd
        b, se, low, high = contrast(result, {target: 1, term: z})
        curves.append(dict(target=target, moderator=moderator, moderator_raw=float(value), moderator_z=z,
                           target_z_reference=0., marginal_per_pooled_target_sd=b, se=se, ci_low=low,
                           ci_high=high, p=float(2 * stats.t.sf(abs(b / se), result["df"]))))
    curve = pd.DataFrame(curves)
    width = .03
    first, last = np.floor(minimum / width) * width, np.ceil(maximum / width) * width
    edges = np.linspace(first, last, int(round((last - first) / width)) + 1)
    counts, _ = np.histogram(values, bins=edges)
    ratios = counts / len(sample) * 100
    assert counts.sum() == len(sample) and np.isclose(ratios.sum(), 100)
    histogram = pd.DataFrame(dict(bin_left=edges[:-1], bin_right=edges[1:], count=counts,
                                  distribution_ratio_percent=ratios, denominator_n=len(sample), bin_width=np.diff(edges)))
    tables = {
        "Figure2d_coefficients": pd.DataFrame(allrows(result, "M6_heat_nonzero")),
        "Figure2d_covariance": pd.DataFrame(result["V"], index=result["terms"], columns=result["terms"]).rename_axis("term").reset_index(),
        "Figure2d_model_fit": pd.DataFrame([dict(model="M6_heat_nonzero", n=result["n"], adm1=result["G"],
             years=result["years"], inference_df=result["df"], r2_total=result["r2_total"],
             r2_adj=result["r2_adj"], r2_after_two_FE=result["r2_twfe"])]),
        "Figure2d_curve_display": curve,
        "Figure2d_histogram": histogram,
    }
    for name, table in tables.items():
        write_table(table, out / "csv" / (name + ".csv"))
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 11, "axes.labelsize": 11,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": .8,
                         "axes.edgecolor": "#4F4F4F", "svg.fonttype": "none", "pdf.fonttype": 42}):
        from matplotlib import ticker
        fig, (ax, histogram_ax) = plt.subplots(2, 1, figsize=(6.588, 7.2), sharex=True,
                 gridspec_kw={"height_ratios": [3.25, 1], "hspace": .09})
        x = curve.moderator_raw.to_numpy()
        ax.fill_between(x, curve.ci_low.to_numpy(), curve.ci_high.to_numpy(), color="#9ACAD6", alpha=.30, linewidth=0)
        ax.plot(x, curve.marginal_per_pooled_target_sd.to_numpy(), color="#328BA3", linewidth=2)
        ax.axhline(0, color="#A5A5A5", linewidth=1.05, linestyle=(0, (8, 6)), zorder=0)
        ax.set_ylabel("Marginal effect of economic\ninfrastructure inequality\n(percentage points per 1 SD increase)", labelpad=10)
        ax.tick_params(axis="x", which="both", bottom=False, labelbottom=False)
        ax.tick_params(axis="y", labelsize=10, direction="out", length=3)
        ax.set_ylim(2 * np.floor(curve.ci_low.min() / 2), 2 * np.ceil(curve.ci_high.max() / 2))
        ax.yaxis.set_major_locator(ticker.MultipleLocator(2))
        ax.yaxis.set_major_formatter(ticker.FormatStrFormatter("%.1f"))
        ax.text(-.155, 1.025, "d", transform=ax.transAxes, fontsize=23, fontweight="bold", va="bottom", ha="left")
        histogram_ax.bar(edges[:-1], ratios, width=np.diff(edges) * .92, align="edge",
                         color="#69B5BD", edgecolor="none", linewidth=0, alpha=.70)
        histogram_ax.set_ylabel("Distribution\nratio (%)", labelpad=9)
        histogram_ax.set_xlabel("Heat exposure (UTCI, °C)", labelpad=6)
        histogram_ax.set_ylim(0, max(float(ratios.max()) * 1.08, .01))
        histogram_ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=3))
        histogram_ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda value, _: "0" if abs(value) < 1e-12 else f"{value:.1f}"))
        histogram_ax.tick_params(labelsize=10, direction="out", length=3)
        histogram_ax.set_xticks(np.arange(14, 32, 4))
        histogram_ax.set_xlim(minimum, maximum)
        fig.subplots_adjust(left=.205, bottom=.12, right=.975, top=.93)
        fig.text(.205, .023, f"Figure 2d model: {len(sample):,} observations, {result['G']:,} ADM1 units.\n"
                 "95% pointwise confidence intervals; pooled-sample standardization.",
                 fontsize=7.1, color="#555555", va="bottom")
        for extension in ["png", "svg", "pdf"]:
            fig.savefig(out / ("Figure2d_interaction." + extension), dpi=500)
        plt.close(fig)
    i, j = result["terms"].index(target), result["terms"].index(term)
    b, interaction = float(result["beta"][i]), float(result["beta"][j])
    critical = stats.t.ppf(.975, result["df"])
    covariance = result["V"]
    polynomial = [interaction**2 - critical**2 * covariance[j, j],
                  2 * b * interaction - 2 * critical**2 * covariance[i, j],
                  b**2 - critical**2 * covariance[i, i]]
    roots = sorted(float(mean + sd * z.real) for z in np.roots(polynomial) if abs(z.imag) < 1e-10)
    meta = dict(model="Figure2d_M6_refit", n=result["n"], adm1=result["G"],
                economic_gini_sd=scale[target][1], heat_mean=mean, heat_sd=sd,
                interaction_beta=interaction, interaction_se=float(result["se"][j]),
                point_zero_utci=float(mean - sd * b / interaction), ci_zero_utci=roots,
                ci_type="95% pointwise ADM1-clustered Student-t", histogram_n=len(sample))
    write_json(meta, out / "figure2d_manifest.json")
    return meta


def run_results2(raw, out):
    print("[Results 2] Table 1, Figure 2 sources and supplementary regressions", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    d, scale = common_sample(raw)
    models = {name: fit(d, terms) for name, terms in MODEL_TERMS.items()}
    coefficients = pd.DataFrame([entry for name, result in models.items() for entry in allrows(result, name)])
    table = []
    for term in dict.fromkeys(term for result in models.values() for term in result["terms"]):
        entry = {"term": term}
        for name, result in models.items():
            if term not in result["terms"]:
                entry[name] = ""
                continue
            value = row(result, term, name)
            entry[name] = f"{value['beta']:.3f}{value['stars']} ({value['se']:.3f})\n[{value['ci_low']:.3f}, {value['ci_high']:.3f}]"
        table.append(entry)
    for label, key in [("Observations", "n"), ("ADM1", "G"), ("R2 including fixed effects", "r2_total"),
                       ("Adjusted R2 including fixed effects", "r2_adj"), ("R2 after both fixed effects", "r2_twfe")]:
        table.append({"term": label, **{name: result[key] for name, result in models.items()}})
    table = pd.DataFrame(table)
    model_fit = pd.DataFrame([dict(model=name, n=result["n"], adm1=result["G"], years=result["years"],
                    r2_total=result["r2_total"], r2_adj=result["r2_adj"], r2_after_two_FE=result["r2_twfe"],
                    sse=result["ssr"], sst_raw=result["tss_total"], sst_after_two_FE=result["tss_twfe"],
                    full_model_rank=result["fe_rank"] + len(result["terms"]), df_resid=result["df_resid"])
                    for name, result in models.items()])
    robustness = paper_robustness(d, models)
    core_mask = ((robustness.model.eq("M2") & robustness.term.isin(["economic_access", "environment_access"]))
                 | robustness.model.eq("M3") | robustness.model.eq("M6"))
    main_checks = ["primary", "DK_BW2", "winsor_X_1_99", "infrastructure_lag1"]
    supplementary3 = robustness.loc[core_mask & robustness.check.isin(main_checks)].copy()
    supplementary4 = robustness.loc[core_mask & ~robustness.check.isin(main_checks)].copy()
    supplementary5 = robustness.loc[robustness.model.eq("M2") & robustness.term.isin(["flood_days", "flood_area", "flood_area^2"])
                                     & robustness.check.isin(main_checks)].copy()
    source, regional, top10 = figure2_sources(d, scale, models)
    scaling = pd.DataFrame([dict(variable=key, mean=mean, pooled_sd=sd) for key, (mean, sd) in scale.items()])
    tables = {"Table1": table, "Coefficient_details": coefficients, "Model_fit": model_fit,
              "Supplementary_Table_S3": supplementary3, "Supplementary_Table_S4": supplementary4,
              "Supplementary_Table_S5": supplementary5, "Figure2_source": source,
              "Figure2_summary": regional, "Figure2_top10": top10, "Standardization": scaling}
    for name, frame in tables.items():
        write_table(frame, out / "csv" / (name + ".csv"))
    figure_meta = interaction_panel(d, scale, models["M6"], "economic_gini", "heat", out)
    write_workbook(tables, out / "Results2_tables.xlsx")
    meta = dict(observations=len(d), adm1=int(d.id.nunique()), figure2d=figure_meta,
                models=MODEL_TERMS, inference="ADM1-clustered CR1; Student-t G-1 df")
    write_json(meta, out / "analysis_manifest.json")
    print(f"[Results 2] Table 1: {len(d):,} rows; Figure 2d: {figure_meta['n']:,} rows.", flush=True)
    return meta


# Results 3: historical counterfactuals and paired ADM1 bootstrap

def cf_prepare_data(raw):
    """Results 3: remove SocialGini == 0; retain original pooled scaling."""
    zero = raw.SocialGini.eq(0)
    missing = ~zero & raw[['y'] + CF_VARIABLES].isna().any(axis=1)
    scaling_sample = raw.dropna(subset=['y'] + CF_VARIABLES)
    mean = scaling_sample[CF_VARIABLES].mean().to_numpy(float)
    sd = scaling_sample[CF_VARIABLES].std(ddof=1).to_numpy(float)
    if not np.isfinite(sd).all() or (sd <= 0).any():
        raise ValueError('Standardization requires positive finite sample SDs.')
    d = raw.loc[~zero & ~missing].reset_index(drop=True)
    if not np.isfinite(d[['y'] + CF_VARIABLES].to_numpy(float)).all():
        raise ValueError('Model variables must be finite.')
    return (d, mean, sd, zero, missing)

def cf_design(d, mean, sd):
    z = (d[CF_VARIABLES].to_numpy(float) - mean) / sd
    return np.column_stack([z, z[:, 11] ** 2, z[:, 4] * z[:, 9]])

class CounterfactualModel:
    """ADM1 within transformation plus explicit year effects, including CR1 inference."""

    def __init__(self, d, mean, sd):
        self.d, self.mean, self.sd = (d, mean, sd)
        self.ids, self.u = np.unique(d.id, return_inverse=True)
        self.g, self.n, self.p = (len(self.ids), len(d), len(CF_TERMS))
        self.ti = d.year.to_numpy(int) - 2014
        self.count = np.bincount(self.u, minlength=self.g)
        self.region = d.groupby('id').region.first().reindex(self.ids).to_numpy()
        self.X = cf_design(d, mean, sd)
        D = np.eye(11)[self.ti, 1:]
        Z = np.column_stack([self.X, D])
        Y = d.y.to_numpy(float)

        def umean(a):
            sums = np.zeros((self.g, a.shape[1]))
            np.add.at(sums, self.u, a)
            return sums / self.count[:, None]
        self.zmean = umean(Z)
        self.ymean = umean(Y[:, None])[:, 0]
        self.Zw = Z - self.zmean[self.u]
        self.yw = Y - self.ymean[self.u]
        q = Z.shape[1]
        self.sxx = np.zeros((self.g, q, q))
        self.sxy = np.zeros((self.g, q))
        np.add.at(self.sxx, self.u, self.Zw[:, :, None] * self.Zw[:, None, :])
        np.add.at(self.sxy, self.u, self.Zw * self.yw[:, None])
        self.A = self.sxx.sum(axis=0)
        if np.linalg.matrix_rank(self.A) != q:
            raise ValueError('Rank-deficient fixed model.')
        self.coef = np.linalg.solve(self.A, self.sxy.sum(axis=0))
        self.beta = self.coef[:self.p]
        self.residual = self.yw - self.Zw @ self.coef
        self.fitted = Y - self.residual
        self.alpha = self.ymean - self.zmean @ self.coef
        scores = np.zeros((self.g, q))
        np.add.at(scores, self.u, self.Zw * self.residual[:, None])
        self.k = self.g + 10 + self.p
        inv = np.linalg.inv(self.A)
        correction = self.g / (self.g - 1) * (self.n - 1) / (self.n - self.k)
        self.cov = (inv @ scores.T @ scores @ inv * correction)[:self.p, :self.p]
        Dwithin = self.Zw[:, self.p:]
        yy = self.yw - Dwithin @ np.linalg.lstsq(Dwithin, self.yw, rcond=None)[0]
        self.within_r2 = 1 - self.residual @ self.residual / (yy @ yy)
        self.overall_r2 = 1 - self.residual @ self.residual / np.sum((Y - Y.mean()) ** 2)
        self.adjusted_r2 = 1 - (1 - self.overall_r2) * (self.n - 1) / (self.n - self.k)

def cf_counterfactual_contrasts(fit, heat_low, heat_high):
    """a-c: actual minus frozen 2014; d: high-heat change minus low-heat change."""
    baseline = fit.d.loc[fit.d.year.eq(2014)].set_index('id')
    eligible = fit.d.id.isin(baseline.index).to_numpy()
    use = eligible & fit.d.year.ge(2015).to_numpy()
    diffs = []
    for target in CF_TARGETS[:3]:
        cf = fit.d.copy()
        mapped = cf.id.map(baseline[target]).to_numpy()
        cf.loc[use, target] = mapped[use]
        diffs.append(fit.X - cf_design(cf, fit.mean, fit.sd))
    g0 = fit.d.id.map(baseline.EconomicGini).to_numpy()
    g_change = np.zeros(fit.n)
    g_change[use] = fit.d.EconomicGini.to_numpy()[use] - g0[use]
    zg = g_change / fit.sd[4]
    high = np.zeros((fit.n, fit.p))
    low = np.zeros_like(high)
    high[:, 4] = low[:, 4] = zg
    high[:, -1] = zg * (heat_high - fit.mean[9]) / fit.sd[9]
    low[:, -1] = zg * (heat_low - fit.mean[9]) / fit.sd[9]
    return (np.stack(diffs + [high - low, high, low], axis=1), eligible, baseline)

def cf_annual_contrasts(fit, diff, eligible):
    masks = [eligible & fit.d.year.eq(year).to_numpy() for year in CF_YEARS]
    if not all((mask.any() for mask in masks)):
        raise ValueError('Each year requires at least one retained 2014-baseline ADM1.')
    L = np.stack([diff[mask].mean(axis=0) for mask in masks])
    point = np.einsum('ysp,p->ys', L, fit.beta)
    return (point, masks)

def cf_cluster_bootstrap(fit, diff, eligible, B, seed):
    """Region-stratified pairs bootstrap, refitting ADM1 and year effects."""
    rng = np.random.default_rng(seed)
    weights = np.zeros((B, fit.g))
    for region in CF_REGIONS:
        ix = np.flatnonzero(fit.region == region)
        if not len(ix):
            raise ValueError('Each documented macroregion requires at least one ADM1.')
        weights[:, ix] = rng.multinomial(len(ix), np.ones(len(ix)) / len(ix), size=B)
    A = np.einsum('bg,gij->bij', weights, fit.sxx, optimize=True)
    rhs = weights @ fit.sxy
    coefs = np.linalg.solve(A, rhs[:, :, None])[:, :, 0][:, :fit.p]
    unitdiff = np.zeros((fit.g, 11, diff.shape[1], fit.p))
    present = np.zeros((fit.g, 11))
    unitdiff[fit.u[eligible], fit.ti[eligible]] = diff[eligible]
    present[fit.u[eligible], fit.ti[eligible]] = 1
    denom = weights @ present
    if (denom <= 0).any():
        raise ValueError('An empty bootstrap baseline cohort was drawn.')
    draws = np.einsum('bg,gtsp,bp->bts', weights, unitdiff, coefs, optimize=True) / denom[:, :, None]
    np.testing.assert_allclose(draws[:, :, 3], draws[:, :, 4] - draws[:, :, 5], atol=1e-10)
    return (draws, coefs)

def cf_draw_panel(ax, q, panel):
    x = q.year.to_numpy()
    y = q.delta_pp.to_numpy()
    limits = [2.5, 0.6, 0.6, 6.0]
    titles = ['Economic infrastructure accessibility', 'Environmental infrastructure accessibility', 'Social infrastructure inequality', 'Economic infrastructure inequality\ncontrast between high and low heat exposure']
    ax.fill_between(x, 0, y, where=y >= 0, interpolate=True, color='#f9e4e5', zorder=1)
    ax.fill_between(x, 0, y, where=y <= 0, interpolate=True, color='#cfe1e6', zorder=1)
    ax.plot(x, y, color='#404040', ls=(0, (4, 2)), lw=1.5, marker='^', markersize=4, markerfacecolor='white', markeredgewidth=1.1, zorder=3)
    ax.axhline(0, color='black', lw=1.05, zorder=4)
    ax.set_xlim(2013.7, 2024.3)
    ax.set_ylim(-limits[panel], limits[panel])
    ax.set_xticks(CF_YEARS)
    ax.set_yticks(np.linspace(-limits[panel], limits[panel], 5))
    ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f' if panel == 0 else '%.1f'))
    ax.tick_params(axis='both', labelsize=8)
    ax.set_xlabel('Year', fontsize=10)
    ax.set_ylabel('Factual minus counterfactual\nprevalence (percentage points)' if panel < 3 else 'High-heat minus low-heat\ncontrast (percentage points)', fontsize=9)
    ax.text(0.025, 0.98, titles[panel], transform=ax.transAxes, va='top', fontsize=10)
    ax.text(-0.17, 1.01, 'abcd'[panel], transform=ax.transAxes, fontsize=19, fontweight='bold', va='top')
    extreme = {int(np.argmax(y)), int(np.argmin(y))}
    for i in range(1, len(x)):
        ax.annotate(f'{y[i]:.2f}', (x[i], y[i]), xytext=(0, 7 if y[i] >= 0 else -9), textcoords='offset points', ha='center', va='bottom' if y[i] >= 0 else 'top', fontsize=7.5, fontweight='bold' if i in extreme else 'normal')
    ax.spines[['top', 'right']].set_visible(False)
    ax.spines[['left', 'bottom']].set_linewidth(0.9)

def cf_make_figures(annual, out):
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'svg.fonttype': 'none'})
    fig, axs = plt.subplots(2, 2, figsize=(12.4, 8.2))
    fig.subplots_adjust(left=0.1, right=0.985, bottom=0.08, top=0.97, wspace=0.37, hspace=0.3)
    for j in range(4):
        q = annual[annual.panel.eq('abcd'[j])].sort_values('year')
        cf_draw_panel(axs.flat[j], q, j)
        single, ax = plt.subplots(figsize=(6.2, 4.1))
        single.subplots_adjust(left=0.2, right=0.985, bottom=0.14, top=0.97)
        cf_draw_panel(ax, q, j)
        for ext in ['svg', 'png']:
            single.savefig(out / f"Figure3{'abcd'[j]}.{ext}", dpi=500)
        plt.close(single)
    for ext in ['svg', 'png']:
        fig.savefig(out / f'Figure3.{ext}', dpi=500)
    plt.close(fig)

def run_results3(raw, out, bootstrap=DEFAULT_BOOTSTRAP, seed=DEFAULT_SEED):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    raw = raw.rename(columns=dict(zip(BASE, CF_VARIABLES)) | {'outcome': 'y'}).copy()
    d, mean, sd, zero, missing = cf_prepare_data(raw)
    fit = CounterfactualModel(d, mean, sd)
    heat_low, heat_high = d.Heat.quantile([0.25, 0.75]).to_numpy()
    diff, eligible, baseline = cf_counterfactual_contrasts(fit, heat_low, heat_high)
    point, masks = cf_annual_contrasts(fit, diff, eligible)
    print(f'Model: {fit.n:,} rows, {fit.g:,} ADM1; 2014 cohort: {len(baseline):,} ADM1.', flush=True)
    print(f'Running {bootstrap:,} paired ADM1 bootstrap refits.', flush=True)
    draws, _ = cf_cluster_bootstrap(fit, diff, eligible, bootstrap, seed)
    lower, upper = np.quantile(draws, [0.025, 0.975], axis=0)
    annual = []
    components = []
    nonx = fit.fitted - fit.X @ fit.beta
    preds = []
    for heat in [heat_high, heat_low]:
        factual = d.copy()
        factual['Heat'] = heat
        cf = factual.copy()
        use = eligible & cf.year.ge(2015).to_numpy()
        mapped = cf.id.map(baseline.EconomicGini).to_numpy()
        cf.loc[use, 'EconomicGini'] = mapped[use]
        preds.extend([cf_design(factual, mean, sd) @ fit.beta + nonx, cf_design(cf, mean, sd) @ fit.beta + nonx])
    np.testing.assert_allclose((preds[0] - preds[1])[eligible], (diff[:, 4] @ fit.beta)[eligible], atol=1e-10)
    np.testing.assert_allclose((preds[2] - preds[3])[eligible], (diff[:, 5] @ fit.beta)[eligible], atol=1e-10)
    for yi, year in enumerate(CF_YEARS):
        mask = masks[yi]
        factual = float(fit.fitted[mask].mean())
        for j, scenario in enumerate(CF_SCENARIOS):
            first = point[yi, 4] if j == 3 else factual
            second = point[yi, 5] if j == 3 else factual - point[yi, j]
            annual.append(dict(region='Africa', panel='abcd'[j], scenario=scenario, year=int(year), n_adm1=int(mask.sum()), first_term_pp=float(first), second_term_pp=float(second), delta_pp=float(point[yi, j]), bootstrap_ci_low_pp=float(lower[yi, j]), bootstrap_ci_high_pp=float(upper[yi, j]), definition='High-heat EconomicGini contrast minus low-heat contrast' if j == 3 else 'Fitted factual minus frozen-baseline counterfactual'))
        components.append(dict(year=int(year), n_adm1=int(mask.sum()), high_factual_pp=float(preds[0][mask].mean()), high_cf_pp=float(preds[1][mask].mean()), high_delta_pp=float(point[yi, 4]), high_ci_low_pp=float(lower[yi, 4]), high_ci_high_pp=float(upper[yi, 4]), low_factual_pp=float(preds[2][mask].mean()), low_cf_pp=float(preds[3][mask].mean()), low_delta_pp=float(point[yi, 5]), low_ci_low_pp=float(lower[yi, 5]), low_ci_high_pp=float(upper[yi, 5]), high_minus_low_pp=float(point[yi, 3]), difference_ci_low_pp=float(lower[yi, 3]), difference_ci_high_pp=float(upper[yi, 3])))
    annual = pd.DataFrame(annual)
    write_table(annual, out / 'annual.csv')
    pd.DataFrame(components).to_csv(out / 'd_components.csv', index=False)
    se = np.sqrt(fit.cov.diagonal())
    crit = t.ppf(0.975, fit.g - 1)
    pd.DataFrame(dict(term=CF_TERMS, beta=fit.beta, CR1_se=se, p=2 * t.sf(abs(fit.beta / se), fit.g - 1), ci_low=fit.beta - crit * se, ci_high=fit.beta + crit * se)).to_csv(out / 'coefficients.csv', index=False)
    pd.DataFrame(dict(variable=CF_VARIABLES, mean=mean, sample_sd=sd)).to_csv(out / 'standardization.csv', index=False)
    audit = []
    for year in CF_YEARS:
        sel = raw.year.eq(year)
        audit.append(dict(year=int(year), input_rows=int(sel.sum()), model_rows=int(d.year.eq(year).sum()), counterfactual_rows=int((eligible & d.year.eq(year).to_numpy()).sum())))
    pd.DataFrame(audit).to_csv(out / 'sample_audit.csv', index=False)
    cf_make_figures(annual, out)
    metrics = dict(input_rows=len(raw), scaling_rows=len(raw.dropna(subset=['y'] + CF_VARIABLES)), model_rows=fit.n, model_ADM1=fit.g, counterfactual_rows=int(eligible.sum()), counterfactual_ADM1=len(baseline), no_baseline_ADM1=fit.g - len(baseline), heat_P25=float(heat_low), heat_P75=float(heat_high), bootstrap_B=bootstrap, seed=seed, reference_year=2014, model_terms=CF_TERMS, scaling_policy='Mean and sample SD from the original complete-case scaling sample.', panel_d_formula='[Y(G_t,H75)-Y(G_2014,H75)]-[Y(G_t,H25)-Y(G_2014,H25)]', aggregation='Equal ADM1 weights within the retained 2014-baseline cohort in each year.', two_FE_R2=float(fit.within_r2), overall_R2=float(fit.overall_r2), adjusted_R2=float(fit.adjusted_r2))
    (out / 'analysis_manifest.json').write_text(json.dumps(metrics, indent=2) + '\n', encoding='utf-8')
    np.testing.assert_allclose(point[0], 0, atol=1e-12)
    np.testing.assert_allclose(point[:, 3], point[:, 4] - point[:, 5], atol=1e-12)
    print(annual.pivot(index='year', columns='panel', values='delta_pp').round(6).to_string())
    write_workbook({'Annual_contrasts': annual, 'Model_coefficients': pd.read_csv(out / 'coefficients.csv'), 'Heat_components': pd.DataFrame(components)}, out / 'Results3_tables.xlsx')
    print('[Results 3] Completed Figure 3a-d.', flush=True)
    return metrics

# Results 4: spatial priorities and cumulative coverage

def spatial_recent_means(raw):
    ids = sorted(raw.id.unique())
    expected = pd.MultiIndex.from_product([ids, SPATIAL_YEARS], names=['id', 'year'])
    part = raw.loc[raw.year.isin(SPATIAL_YEARS)].set_index(['id', 'year']).reindex(expected)
    if not np.isfinite(part[SPATIAL_FOCAL].to_numpy(float)).all():
        raise ValueError('The recent annual indicators must be complete and finite.')
    mean = part[SPATIAL_FOCAL].groupby(level='id').mean().reindex(ids)
    mean.insert(0, 'ADM1_ID', ids)
    mean.insert(1, 'ADM1_NAME', ids)
    mean.insert(2, 'COUNTRY', [''] * len(ids))
    mean.insert(3, 'REGION', raw.groupby('id').region.first().reindex(ids).to_numpy())
    return mean.rename(columns={v: 'Prev_2022_2024' if v == 'outcome' else v + '_mean' for v in SPATIAL_FOCAL}).reset_index(drop=True)

def spatial_percentile(values):
    a = np.asarray(values, float)
    if not np.isfinite(a).all():
        raise ValueError('Non-finite percentile input.')
    return rankdata(a, method='average') / len(a)

def spatial_sorted_order(score, burden, ids):
    return np.lexsort((np.asarray(ids, str), -np.asarray(burden, float), -np.asarray(score, float)))

def spatial_priority_scores(recent):
    m = recent.copy()
    m['Prev_pct'] = spatial_percentile(m.Prev_2022_2024)
    m['economic_gini_pct'] = spatial_percentile(m.economic_gini_mean)
    m['heat_pct'] = spatial_percentile(m.heat_mean)
    m['GH_joint_index'] = (m.economic_gini_pct + m.heat_pct) / 2
    conditions = {'Econ': spatial_percentile(m.economic_access_mean), 'Env': spatial_percentile(-m.environment_access_mean), 'Social': spatial_percentile(m.social_gini_mean), 'GH': spatial_percentile(m.GH_joint_index)}
    m['High_burden'] = (m.Prev_2022_2024 > 25).astype(int)
    for key, condition in conditions.items():
        m[key + '_condition_pct'] = condition
        m[key + '_priority'] = (m.Prev_pct + condition) / 2
        order = spatial_sorted_order(m[key + '_priority'], m.Prev_2022_2024, m.ADM1_ID)
        rank = np.empty(len(m), int)
        rank[order] = np.arange(1, len(m) + 1)
        m[key + '_rank'] = rank
        m[key + '_top30'] = (rank <= 30).astype(int)
    return m

def spatial_coverage_curves(master, threshold):
    flag = (master.Prev_2022_2024 > threshold).to_numpy()
    n = len(master)
    den = int(flag.sum())
    if not den:
        raise ValueError('The threshold has no target administrative units.')
    c = pd.DataFrame({'Number_ADM1': np.arange(n + 1), 'ADM1_share_pct': np.arange(n + 1) / n * 100})
    for key in SPATIAL_DIMS:
        order = spatial_sorted_order(master[key + '_priority'], master.Prev_2022_2024, master.ADM1_ID)
        counts = np.r_[0, flag[order].cumsum()]
        c[key + '_high_burden_count'] = counts
        c[key + '_covered_pct'] = counts / den * 100
        c[key + '_Added_ADM1_ID'] = [''] + master.iloc[order].ADM1_ID.tolist()
    c['Random_expected_pct'] = c.ADM1_share_pct
    c['Burden_only_max_pct'] = np.minimum(c.Number_ADM1 / den, 1) * 100
    return (c, den)

def spatial_class3(values):
    p = np.asarray(values)
    return np.where(p <= 1 / 3, 1, np.where(p <= 2 / 3, 2, 3))

def spatial_map_table(master, key):
    cols = ['ADM1_ID', 'ADM1_NAME', 'COUNTRY', 'REGION', 'Prev_2022_2024', 'Prev_pct', 'economic_access_mean', 'environment_access_mean', 'social_gini_mean', 'economic_gini_mean', 'heat_mean']
    d = master[cols].copy()
    d['Condition_pct'] = master[key + '_condition_pct']
    d['Priority_score'] = master[key + '_priority']
    d['Priority_rank'] = master[key + '_rank']
    d['Burden_class'] = spatial_class3(d.Prev_pct)
    d['Condition_class'] = spatial_class3(d.Condition_pct)
    names = {1: 'Low', 2: 'Middle', 3: 'High'}
    d['Bivariate_class'] = [names[b] + '_' + names[c] for b, c in zip(d.Burden_class, d.Condition_class)]
    d['High_burden'] = master.High_burden
    d['Top30'] = master[key + '_top30']
    d['economic_gini_pct'] = master.economic_gini_pct
    d['heat_pct'] = master.heat_pct
    d['GH_joint_index'] = master.GH_joint_index
    return d

def spatial_coverage_statistics(curve, threshold, target_n):
    rows = []
    n = int(curve.Number_ADM1.iloc[-1])
    for share in [0.1, 0.4]:
        take = math.ceil(share * n)
        for key in SPATIAL_DIMS:
            rows.append(dict(threshold_pct=threshold, target_ADM1=target_n, dimension=key, nominal_share_pct=share * 100, selected_ADM1=take, actual_share_pct=take / n * 100, target_ADM1_covered=int(curve.loc[take, key + '_high_burden_count']), coverage_pct=float(curve.loc[take, key + '_covered_pct'])))
    first = []
    for key in SPATIAL_DIMS:
        take = int(curve.loc[curve[key + '_covered_pct'].ge(100), 'Number_ADM1'].iloc[0])
        first.append(dict(threshold_pct=threshold, dimension=key, first_full_coverage_ADM1=take, ADM1_share_pct=take / n * 100))
    return (rows, first)

def spatial_format_coverage(value, decimals):
    return str(Decimal(str(value)).quantize(Decimal(1).scaleb(-decimals), rounding=ROUND_HALF_UP))

def spatial_add_coverage_box(ax, curve, take, position, decimals):
    n = int(curve.Number_ADM1.iloc[-1])
    title = TextArea(f'{take} ADM1 ({take / n * 100:.0f}%)', textprops=dict(size=7.7, weight='bold'))
    children = [title]
    for key in SPATIAL_DIMS:
        patch = DrawingArea(8, 8, 0, 0)
        patch.add_artist(plt.Rectangle((0, 0), 7, 7, facecolor=SPATIAL_COLORS[key], edgecolor='none'))
        number = TextArea(spatial_format_coverage(curve.loc[take, key + '_covered_pct'], decimals) + '%', textprops=dict(size=7.5))
        children.append(HPacker(children=[patch, number], align='center', pad=0, sep=3))
    packed = VPacker(children=children, align='left', pad=1, sep=2)
    box = AnchoredOffsetbox(loc='upper left', child=packed, frameon=True, bbox_to_anchor=position, bbox_transform=ax.transAxes, borderpad=0, pad=0.35)
    box.patch.set_linewidth(0.7)
    ax.add_artist(box)

def spatial_draw_coverage(ax, curve, threshold, target_n, panel):
    n = int(curve.Number_ADM1.iloc[-1])
    for key in SPATIAL_DIMS:
        ax.plot(curve.ADM1_share_pct, curve[key + '_covered_pct'], color=SPATIAL_COLORS[key], lw=1.8, label=SPATIAL_LABELS[key])
    ax.plot([0, 100], [0, 100], color='#333333', lw=1, ls='--')
    ticks = np.arange(0, 101, 20)
    ax.set_xticks(ticks, [f'{x}%\n({math.ceil(x * n / 100)} ADM1)' for x in ticks])
    ax.set_yticks(np.arange(0, 101, 20))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 103)
    ax.set_xlabel('Share of first-level administrative units prioritized (%)', fontsize=9)
    ax.set_ylabel('Cumulative share of target\nadministrative units covered (%)', fontsize=9)
    ax.tick_params(labelsize=8)
    ax.spines[['top', 'right']].set_visible(False)
    ax.text(-0.085, 1.02, panel, transform=ax.transAxes, fontsize=16, weight='bold')
    if threshold != 25:
        ax.set_title(f'2022-2024 mean prevalence >{threshold:g}% (n={target_n})', loc='left', fontsize=10)
    first = max((int(curve.loc[curve[key + '_covered_pct'].ge(100), 'Number_ADM1'].iloc[0]) for key in SPATIAL_DIMS))
    for take, pos in [(math.ceil(0.1 * n), (0.025, 0.94)), (math.ceil(0.4 * n), (0.43, 0.88)), (first, (0.67, 0.75))]:
        spatial_add_coverage_box(ax, curve, take, pos, 1 if threshold == 25 else 2)
    ax.legend(loc='lower right', frameon=False, fontsize=7, labelspacing=0.7, handlelength=2.7)

def spatial_save_coverage(curve, out, threshold, target_n):
    fig, ax = plt.subplots(figsize=(10.8, 4.1))
    fig.subplots_adjust(left=0.11, right=0.985, top=0.96, bottom=0.23)
    spatial_draw_coverage(ax, curve, threshold, target_n, 'a')
    for ext in ['png', 'svg']:
        fig.savefig(out / f'Figure4a.{ext}', dpi=500, bbox_inches='tight', pad_inches=0.12)
    plt.close(fig)

def spatial_display_name(value):
    aliases = {'Plateau-BEN': 'Plateau (BEN)', 'Centre-CMR': 'Centre (CMR)', 'Littoral-CMR': 'Littoral (CMR)', 'Litoral-BEN': 'Litoral (BEN)', 'Northern-SLE': 'Northern (SLE)', 'Southern-SLE': 'Southern (SLE)', 'Northern-UGA': 'Northern (UGA)', 'North-CMR': 'North (CMR)'}
    return aliases.get(value, value)

def spatial_draw_ring(ax, top, key):
    n = len(top)
    angle = (np.arange(n) + 0.5) * 2 * np.pi / n
    height = 0.7 * (n + 1 - top.Priority_rank.to_numpy()) / n + 0.04
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.bar(angle, height, width=2 * np.pi / n * 0.98, bottom=1 - height, color=[SPATIAL_REGION_COLORS[x] for x in top.REGION], edgecolor='white', linewidth=0.7)
    ax.plot(np.linspace(0, 2 * np.pi, 361), np.ones(361), color='#555555', lw=0.9)
    for theta, name in zip(angle, top.ADM1_ID):
        deg = np.degrees(theta)
        rotation = 90 - deg
        alignment = 'left'
        if 180 < deg < 360:
            rotation += 180
            alignment = 'right'
        ax.text(theta, 1.065, spatial_display_name(name), rotation=rotation, rotation_mode='anchor', ha=alignment, va='center', fontsize=5.6, clip_on=False)
    ax.set_ylim(0, 1.22)
    ax.set_axis_off()
    titles = {'Econ': 'Economic accessibility', 'Env': 'Environmental scarcity', 'Social': 'Social inequality', 'GH': 'Heat and economic inequality'}
    ax.set_title(titles[key], y=1.13, fontsize=9)

def spatial_make_rank_figures(tops, out):
    fig, axs = plt.subplots(1, 4, figsize=(17.2, 5.1), subplot_kw={'projection': 'polar'})
    fig.subplots_adjust(left=0.04, right=0.97, top=0.75, bottom=0.12, wspace=0.43)
    for ax, key in zip(axs, SPATIAL_DIMS):
        spatial_draw_ring(ax, tops[key], key)
        single, sax = plt.subplots(figsize=(5.2, 5.2), subplot_kw={'projection': 'polar'})
        single.subplots_adjust(left=0.16, right=0.84, top=0.76, bottom=0.12)
        spatial_draw_ring(sax, tops[key], key)
        for ext in ['png', 'svg']:
            single.savefig(out / f'Figure4c_{key}.{ext}', dpi=500, bbox_inches='tight', pad_inches=0.12)
        plt.close(single)
    fig.text(0.012, 0.83, 'c', fontsize=18, weight='bold')
    fig.legend(handles=[Patch(facecolor=v, edgecolor='#777777', lw=0.5, label={'East Africa': 'Eastern Africa', 'West Africa': 'Western Africa'}.get(k, k)) for k, v in SPATIAL_REGION_COLORS.items() if any((t.REGION.eq(k).any() for t in tops.values()))], loc='lower center', ncol=4, frameon=False, fontsize=9)
    for ext in ['png', 'svg']:
        fig.savefig(out / f'Figure4c.{ext}', dpi=500, bbox_inches='tight', pad_inches=0.12)
    plt.close(fig)

def spatial_make_supplementary(curves, counts, out):
    fig, axs = plt.subplots(1, 2, figsize=(15.2, 4.7))
    fig.subplots_adjust(left=0.065, right=0.985, top=0.91, bottom=0.22, wspace=0.22)
    for ax, threshold, panel in zip(axs, [10.0, 35.0], ['a', 'b']):
        spatial_draw_coverage(ax, curves[threshold], threshold, counts[threshold], panel)
    for ext in ['png', 'svg']:
        fig.savefig(out / f'FigureS5.{ext}', dpi=500, bbox_inches='tight', pad_inches=0.12)
    plt.close(fig)

def run_results4(raw, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    csv = out / 'csv'
    csv.mkdir(exist_ok=True)
    raw = raw[['id', 'year', 'region'] + SPATIAL_FOCAL].copy()
    recent = spatial_recent_means(raw)
    master = spatial_priority_scores(recent)
    master.to_csv(csv / 'priority_scores.csv', index=False)
    maps = {key: spatial_map_table(master, key) for key in SPATIAL_DIMS}
    tops = {key: table.nsmallest(30, 'Priority_rank').reset_index(drop=True) for key, table in maps.items()}
    for key in SPATIAL_DIMS:
        maps[key].to_csv(csv / f'Figure4b_map_{key}.csv', index=False)
        tops[key].to_csv(csv / f'Figure4c_top30_{key}.csv', index=False)
    curve_data = {}
    counts = {}
    coverage = []
    full = []
    for threshold in SPATIAL_THRESHOLDS:
        curve, count = spatial_coverage_curves(master, threshold)
        curve_data[threshold] = curve
        counts[threshold] = count
        curve.to_csv(csv / f'coverage_{threshold:g}.csv', index=False)
        rows, first = spatial_coverage_statistics(curve, threshold, count)
        coverage.extend(rows)
        full.extend(first)
    pd.DataFrame(coverage).to_csv(csv / 'coverage_summary.csv', index=False)
    pd.DataFrame(full).to_csv(csv / 'first_full_coverage.csv', index=False)
    legend = [dict(Burden_class=b, Condition_class=c, Bivariate_class=['Low', 'Middle', 'High'][b - 1] + '_' + ['Low', 'Middle', 'High'][c - 1]) for b in [1, 2, 3] for c in [1, 2, 3]]
    pd.DataFrame(legend).to_csv(csv / 'bivariate_legend.csv', index=False)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'svg.fonttype': 'none'})
    spatial_save_coverage(curve_data[25.0], out, 25.0, counts[25.0])
    spatial_make_rank_figures(tops, out)
    spatial_make_supplementary(curve_data, counts, out)
    manifest = dict(analysis='Results4 spatial priorities and cumulative coverage', ADM1=len(master), recent_years=list(SPATIAL_YEARS), dimensions=list(SPATIAL_DIMS), targets={str(int(t)): counts[t] for t in SPATIAL_THRESHOLDS}, prevalence_weight=0.5, condition_weight=0.5, score='Arithmetic mean of prevalence percentile and condition percentile', figure_outputs=['Figure4a', 'Figure4c', 'FigureS5'], map_outputs=[f'csv/Figure4b_map_{key}.csv' for key in SPATIAL_DIMS])
    (out / 'analysis_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    print(pd.DataFrame(coverage).to_string(index=False))
    write_workbook({'Priority_scores': master, 'Coverage_summary': pd.DataFrame(coverage), 'First_complete_coverage': pd.DataFrame(full), **{('Top30_' + key): value for key, value in tops.items()}}, out / 'Results4_tables.xlsx')
    print('[Results 4] Completed spatial priorities and coverage.', flush=True)
    return manifest

# Unified entry point and archived-reference verification



def compare_reference(actual, expected, label, columns=None, keys=None):
    """Compare independent archived references, not values generated during this run."""
    a, b = pd.read_csv(actual), pd.read_csv(expected)
    if columns:
        a, b = a[columns], b[columns]
    if keys:
        a = a.sort_values(keys).reset_index(drop=True)
        b = b.sort_values(keys).reset_index(drop=True)
    if len(a) != len(b):
        raise AssertionError(f"{label}: row counts differ: {len(a)} versus {len(b)}")
    common_columns = list(a.columns)
    if set(common_columns) - set(b.columns):
        raise AssertionError(label + ": a reference column is missing")
    for column in common_columns:
        left, right = a[column], b[column]
        if pd.api.types.is_numeric_dtype(left) and pd.api.types.is_numeric_dtype(right):
            np.testing.assert_allclose(left.to_numpy(float), right.to_numpy(float), rtol=1e-8, atol=1e-8,
                                       equal_nan=True, err_msg=label + ": " + column)
        else:
            if not left.fillna("").astype(str).equals(right.fillna("").astype(str)):
                raise AssertionError(label + ": " + column + " differs")
    return dict(table=label, rows=len(a), columns=len(common_columns))


def validate_outputs(out, parts, input_hash, bootstrap, seed, reference_dir=None):
    if reference_dir is None:
        return dict(status="NOT_REQUESTED", reason="No private reference directory supplied.")
    ref = Path(reference_dir).resolve()
    if not ref.is_dir():
        raise FileNotFoundError("Reference directory not found: " + str(ref))
    digest_file = ref / "input.sha256"
    if digest_file.is_file() and digest_file.read_text(encoding="utf-8").strip() != input_hash:
        return dict(status="SKIPPED", reason="Input differs from the supplied reference fingerprint.")
    checks = []
    if 2 in parts:
        p = out / "results2" / "csv"
        r = ref / "results2"
        for name in ["Coefficient_details", "Model_fit", "Figure2_source", "Figure2_summary",
                     "Figure2d_coefficients", "Figure2d_covariance", "Figure2d_model_fit", "Figure2d_curve_display",
                     "Supplementary_Table_S3", "Supplementary_Table_S4", "Supplementary_Table_S5"]:
            checks.append(compare_reference(p / (name + ".csv"), r / (name + ".csv"), "results2/" + name))
        hist = pd.read_csv(p / "Figure2d_histogram.csv")
        model_n = int(pd.read_csv(p / "Figure2d_model_fit.csv").n.iloc[0])
        assert hist['count'].sum() == model_n and hist.denominator_n.eq(model_n).all()
        np.testing.assert_allclose(hist.distribution_ratio_percent.sum(), 100, atol=1e-10)
    if 3 in parts:
        p, r = out / "results3", ref / "results3"
        for name in ["annual", "d_components", "coefficients"]:
            columns = None
            if name in ["annual", "d_components"] and (bootstrap != DEFAULT_BOOTSTRAP or seed != DEFAULT_SEED):
                columns = [c for c in pd.read_csv(r / (name + ".csv")).columns if "ci_" not in c]
            checks.append(compare_reference(p / (name + ".csv"), r / (name + ".csv"), "results3/" + name, columns))
        annual = pd.read_csv(p / "annual.csv")
        np.testing.assert_allclose(annual.loc[annual.year.eq(2014), "delta_pp"], 0, atol=1e-12)
    if 4 in parts:
        p, r = out / "results4/csv", ref / "results4"
        for name in ["priority_scores", "coverage_10", "coverage_25", "coverage_35"]:
            checks.append(compare_reference(p / (name + ".csv"), r / (name + ".csv"), "results4/" + name))
        for dimension in SPATIAL_DIMS:
            top_columns = list(pd.read_csv(r / ("top30_" + dimension + ".csv"), nrows=0).columns)
            checks.append(compare_reference(p / ("Figure4c_top30_" + dimension + ".csv"),
                           r / ("top30_" + dimension + ".csv"), "results4/top30_" + dimension, top_columns))
            checks.append(compare_reference(p / ("Figure4b_map_" + dimension + ".csv"),
                           r / ("Figure4b_map_" + dimension + ".csv"), "results4/map_" + dimension))
    return dict(status="PASS", checks=checks,
                bootstrap_intervals_checked=(3 in parts and bootstrap == DEFAULT_BOOTSTRAP and seed == DEFAULT_SEED))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Private ADM1-year input workbook; not distributed")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs", help="Output directory")
    parser.add_argument("--parts", type=int, choices=[2, 3, 4], nargs="+", default=[2, 3, 4], help="Results to reproduce (default: all)")
    parser.add_argument("--bootstrap", type=int, default=DEFAULT_BOOTSTRAP, help="ADM1 bootstrap draws for Results 3")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Results 3 bootstrap seed")
    parser.add_argument("--reference-dir", type=Path, help="Optional private reference directory; not distributed")
    parser.add_argument("--no-validate", action="store_true", help="Do not compare exports with private references")
    args = parser.parse_args()
    if args.bootstrap < 2:
        parser.error("--bootstrap must be at least 2; use 2000 for reference intervals.")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    start = time.perf_counter()
    args.input, args.out = args.input.resolve(), args.out.resolve()
    if not args.input.is_file():
        parser.error("Input workbook not found: " + str(args.input))
    # Protect input data and executable/reference files from accidental output paths.
    for protected in [ROOT / "data", ROOT / "reference", ROOT / "tests", ROOT / ".github"]:
        if args.out == protected or protected in args.out.parents:
            parser.error("Choose an output directory outside repository inputs, references and code.")
    if args.out == ROOT:
        parser.error("The repository root cannot be the output directory.")
    args.out.mkdir(parents=True, exist_ok=True)
    raw = read_panel(args.input)
    parts = sorted(set(args.parts))
    input_hash = hashlib.sha256(args.input.read_bytes()).hexdigest()
    print(f"Input: {len(raw):,} rows; {raw.id.nunique():,} ADM1 units; parts {parts}.", flush=True)
    metadata = {}
    if 2 in parts:
        metadata["results2"] = run_results2(raw, args.out / "results2")
    if 3 in parts:
        metadata["results3"] = run_results3(raw, args.out / "results3", args.bootstrap, args.seed)
    if 4 in parts:
        metadata["results4"] = run_results4(raw, args.out / "results4")
    validation = dict(status="SKIPPED", reason="--no-validate") if args.no_validate else validate_outputs(
        args.out, parts, input_hash, args.bootstrap, args.seed, args.reference_dir)
    write_json(validation, args.out / "validation_summary.json")
    runtime = dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
                   scipy=scipy.__version__, matplotlib=matplotlib.__version__)
    write_json(dict(input_file=args.input.name, input_sha256=input_hash, parts=parts, bootstrap=args.bootstrap,
                    seed=args.seed, runtime=runtime, elapsed_seconds=time.perf_counter() - start,
                    analyses=metadata, validation_status=validation["status"]), args.out / "run_manifest.json")
    print("Validation:", validation["status"], flush=True)
    print("Outputs:", args.out, flush=True)
    print(f"Completed in {time.perf_counter() - start:.1f} seconds.", flush=True)


if __name__ == "__main__":
    main()
