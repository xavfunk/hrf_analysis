"""Group level: concatenate per-subject summaries, reliability statistics, group figures.

Inputs: ``<output>/summary/sub-*/sub-*_task-<task>_desc-{timecourses,metrics}.tsv`` (from ``summarize``).
Outputs: ``<output>/group/`` tables and ``<output>/figures/group/`` figures, one set per region target.

Reliability per metric (target x stream x aggregation): between-subject SD of the subject means, within-subject SD
across sessions (pooled), and a one-way random-effects ICC(1) with sessions as repeated measurements (unbalanced
designs handled with the usual k0 correction).

Session conditions (``group.conditions_file``, e.g. the drug randomisation): a wide CSV with subjects as rows and
sessions as columns. Each session gets a condition label (column ``group.condition_label``, default ``dose``).
Sessions of the same condition within a subject are averaged before group statistics. With conditions:
- reliability is also reported after removing the group-mean condition effect (``icc1_adjusted``), since sessions
  differ in condition;
- ``desc-conditions.tsv`` gives per-condition group means and paired differences against the reference condition
  (paired t-test over subjects with both, uncorrected);
- extra figures split curves and metrics by condition.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from .config import REPO_ROOT, condition_names, out_dir

log = logging.getLogger(__name__)

METRICS = ("peak", "time_to_peak", "fwhm", "undershoot", "auc", "auc10", "early")
METRIC_LABELS = {"peak": "peak (% signal change)", "time_to_peak": "time to peak (s)", "fwhm": "FWHM (s)",
                 "undershoot": "undershoot (% signal change)", "auc": "AUC 0-15 s (% x s)",
                 "auc10": "AUC 0-10 s (% x s)",
                 "early": "early window mean (% signal change)"}
AMPLITUDE_MEASURES = ("peak", "auc", "auc10", "early")


def duration_measures(settings: dict) -> tuple[str, list[str]]:
    """Primary outcome measure for duration curves and the list fitted for robustness."""
    g = settings.get("group") or {}
    primary = g.get("duration_metric", "peak")
    allm = list(dict.fromkeys([primary] + list(g.get("duration_metrics") or AMPLITUDE_MEASURES)))
    bad = [m for m in allm if m not in AMPLITUDE_MEASURES]
    if bad:
        raise ValueError(f"group.duration_metric(s) must be among {AMPLITUDE_MEASURES}, got {bad}")
    return primary, allm
STREAM_STYLE = {"fir": dict(color="#1f4e9c", ls="-", label="FIR"),
                "glmsingle": dict(color="#c2410c", ls="--", label="GLMsingle"),
                "glmsingle_joint": dict(color="#b45309", ls="-.", label="GLMsingle joint"),
                "twostage_glmsingle": dict(color="#15803d", ls=":", label="2-stage (GLMS HRF)"),
                "twostage_fir": dict(color="#7e22ce", ls=":", label="2-stage (FIR HRF)")}


def group_dir(settings: dict):
    d = settings["paths"]["output"] / "group"
    d.mkdir(parents=True, exist_ok=True)
    return d


def collect(settings: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Concatenate all subjects' timecourse and metric tables."""
    root = settings["paths"]["output"] / "summary"
    task = settings["data"]["task"]
    tcs, mts = [], []
    for d in sorted(root.glob("sub-*")):
        tc = d / f"{d.name}_task-{task}_desc-timecourses.tsv"
        mt = d / f"{d.name}_task-{task}_desc-metrics.tsv"
        if not (tc.exists() and mt.exists()):
            log.warning("%s: no summary tables (run summarize first)", d.name)
            continue
        try:
            t, m = pd.read_csv(tc, sep="\t"), pd.read_csv(mt, sep="\t")
        except pd.errors.EmptyDataError:
            log.warning("%s: empty summary table (written by an older version or without region targets), "
                        "skipped; rerun summarize for this subject", d.name)
            continue
        if t.empty:
            log.warning("%s: no region-target time courses (no average_before/average_after targets resolved)",
                        d.name)
        else:              # an empty table would turn the numeric columns of the concatenation into object dtype
            tcs.append(t)
        if not m.empty:
            mts.append(m)
    if not mts:
        raise FileNotFoundError(f"no usable subject summaries in {root}")
    tc = pd.concat(tcs, ignore_index=True) if tcs else pd.DataFrame(columns=["target", "fold", "condition", "time",
                                                                               "value", "aggregation", "stream"])
    mt = pd.concat(mts, ignore_index=True)
    for df, cols in ((tc, ("time", "value", "sem")), (mt, ())):
        for col in cols:
            if col in df:
                df[col] = pd.to_numeric(df[col], errors="coerce")
    # sessions replaced via data.session_replacements (summaries written before the replacement still hold them)
    from .config import replaced_sessions

    rep = replaced_sessions(settings)
    if rep:
        keep = lambda df: df[~pd.Series(list(zip(df["sub"], df["ses"])), index=df.index).isin(rep)] \
            if {"sub", "ses"} <= set(df.columns) and len(df) else df
        tc, mt = keep(tc), keep(mt)
    # two-stage streams of HRF sources no longer in twostage.sources (e.g. glmsingle) are left out of the group step
    sources = set((settings.get("twostage") or {}).get("sources") or [])
    drop = lambda df: df[~(df["stream"].astype(str).str.startswith("twostage_")
                           & ~df["stream"].astype(str).str.removeprefix("twostage_").isin(sources))] \
        if "stream" in df and len(df) else df
    tc, mt = drop(tc), drop(mt)
    for df in (tc, mt):
        if "condition" in df:
            c = df["condition"].astype(str)
            # summaries written before conditions were named used index 0 for the single HRF condition
            names = condition_names(settings)
            df["condition"] = c.map(lambda v: names[int(float(v))] if v.replace(".", "").isdigit() else v)
    return tc, mt


def load_conditions(settings: dict) -> tuple[pd.DataFrame | None, dict]:
    """Session -> condition table from ``group.conditions_file`` (wide CSV: subjects x sessions).

    Returns (long table with columns sub, ses, <label>; or None if not configured) and the condition settings.
    """
    from pathlib import Path

    g = settings.get("group") or {}
    cfg = {"label": g.get("condition_label", "dose"), "order": list(g.get("condition_order") or []),
           "reference": g.get("condition_reference"), "ignore": set(g.get("condition_ignore") or [])}
    f = g.get("conditions_file")
    if not f:
        return None, cfg
    path = Path(f).expanduser()
    if not path.is_absolute():
        path = REPO_ROOT / path
    if not path.exists():
        raise FileNotFoundError(f"group.conditions_file not found: {path}")
    wide = pd.read_csv(path, index_col=0, dtype=str)
    long = (wide.rename_axis("sub").reset_index()
            .melt(id_vars="sub", var_name="ses", value_name=cfg["label"]).dropna())
    long[cfg["label"]] = long[cfg["label"]].str.strip()
    long = long[~long[cfg["label"]].isin(cfg["ignore"]) & (long[cfg["label"]] != "")]
    if not cfg["order"]:
        cfg["order"] = sorted(long[cfg["label"]].unique())
    unknown = set(long[cfg["label"]]) - set(cfg["order"])
    if unknown:
        raise ValueError(f"conditions {sorted(unknown)} in {path.name} are not in group.condition_order")
    if cfg["reference"] and cfg["reference"] not in cfg["order"]:
        raise ValueError(f"group.condition_reference {cfg['reference']!r} not in group.condition_order")
    log.info("conditions from %s: %d sessions, %s", path.name, len(long),
             long[cfg["label"]].value_counts().to_dict())
    return long.reset_index(drop=True), cfg


def attach_conditions(df: pd.DataFrame, cond: pd.DataFrame | None, label: str) -> pd.DataFrame:
    """Add the condition column to a table with sub/ses columns; warn about sessions without an assignment."""
    if cond is None:
        return df
    out = df.merge(cond, on=["sub", "ses"], how="left")
    missing = out.loc[out[label].isna(), ["sub", "ses"]].drop_duplicates()
    if len(missing):
        log.warning("no %s assigned for %d session(s), excluded from %s splits: %s", label, len(missing), label,
                    ", ".join(f"{a} {b}" for a, b in missing.itertuples(index=False)))
    return out


def _with_condition(df: pd.DataFrame) -> pd.DataFrame:
    return df if "condition" in df else df.assign(condition="stim")


def subject_condition_means(mt: pd.DataFrame, label: str) -> pd.DataFrame:
    """Region-target metrics averaged over sessions of the same dose within a subject (per task condition)."""
    mt = _with_condition(mt)
    d = mt[(mt.aggregation != "voxel") & mt[label].notna()]
    keys = ["target", "stream", "aggregation", "condition", "sub", label]
    dup = d.groupby(keys).ses.nunique()
    dup = dup[dup > 1].reset_index()[["sub", label]].drop_duplicates()
    if len(dup):
        log.info("averaging repeated sessions of the same %s within subject: %s", label,
                 ", ".join(f"{a} ({b})" for a, b in dup.itertuples(index=False)))
    return d.groupby(keys, as_index=False)[[m for m in METRICS if m in d]].mean()


def condition_stats(mt: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Per condition: group mean +- SEM over subjects; paired difference vs the reference condition."""
    from scipy import stats

    label, ref = cfg["label"], cfg["reference"]
    sm = subject_condition_means(mt, label)
    rows = []
    for (target, stream, agg, cond), d in sm.groupby(["target", "stream", "aggregation", "condition"]):
        for m in (m for m in METRICS if m in d):
            w = d.pivot_table(index="sub", columns=label, values=m)
            for c in cfg["order"]:
                if c not in w:
                    continue
                v = w[c].dropna()
                row = {"target": target, "stream": stream, "aggregation": agg, "condition": cond, "metric": m, label: c,
                       "n": len(v), "mean": v.mean(), "sem": v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else np.nan}
                if ref and c != ref and ref in w:
                    pair = w[[c, ref]].dropna()
                    diff = pair[c] - pair[ref]
                    row.update({"ref": ref, "n_pairs": len(pair), "diff_vs_ref": diff.mean(),
                                "sem_diff": diff.std(ddof=1) / np.sqrt(len(diff)) if len(diff) > 1 else np.nan})
                    if len(pair) > 2:
                        t, pv = stats.ttest_rel(pair[c], pair[ref])
                        row.update({"t": t, "p_uncorrected": pv})
                rows.append(row)
    return pd.DataFrame(rows)


def icc1(df: pd.DataFrame, value: str, subject: str = "sub") -> tuple[float, float, float, int]:
    """One-way random-effects ICC(1) for unbalanced repeated measures.

    Returns (icc, between-subject SD of subject means, pooled within-subject SD, n_subjects with >= 2 sessions).
    """
    d = df[[subject, value]].dropna()
    groups = [g[value].to_numpy() for _, g in d.groupby(subject)]
    groups_rep = [g for g in groups if len(g) >= 2]
    means = np.array([g.mean() for g in groups])
    sd_between = float(means.std(ddof=1)) if len(means) > 1 else np.nan
    if len(groups_rep) < 2:
        sd_within = float(np.sqrt(np.mean([g.var(ddof=1) for g in groups_rep]))) if groups_rep else np.nan
        return np.nan, sd_between, sd_within, len(groups_rep)
    n_i = np.array([len(g) for g in groups_rep])
    N, k = n_i.sum(), len(groups_rep)
    grand = np.concatenate(groups_rep).mean()
    ssb = sum(len(g) * (g.mean() - grand) ** 2 for g in groups_rep)
    ssw = sum(((g - g.mean()) ** 2).sum() for g in groups_rep)
    msb, msw = ssb / (k - 1), ssw / (N - k)
    k0 = (N - (n_i ** 2).sum() / N) / (k - 1)
    icc = (msb - msw) / (msb + (k0 - 1) * msw) if (msb + (k0 - 1) * msw) > 0 else np.nan
    return float(icc), sd_between, float(np.sqrt(msw)), k


def reliability(mt: pd.DataFrame, label: str | None = None) -> pd.DataFrame:
    """ICC(1) across sessions; with ``label`` also after removing the group-mean condition effect."""
    rows = []
    region = _with_condition(mt)
    region = region[region.aggregation != "voxel"]
    for (target, stream, agg, cond), d in region.groupby(["target", "stream", "aggregation", "condition"]):
        for m in (m for m in METRICS if m in d):
            icc, sdb, sdw, n = icc1(d, m)
            row = {"target": target, "stream": stream, "aggregation": agg, "condition": cond, "metric": m,
                   "group_mean": d.groupby("sub")[m].mean().mean(), "sd_between": sdb, "sd_within": sdw,
                   "icc1": icc, "n_subjects": d["sub"].nunique(), "n_subjects_repeated": n, "n_sessions": len(d)}
            if label and label in d and d[label].notna().any():
                dd = d[d[label].notna()].copy()
                dd[m] = dd[m] - dd.groupby(label)[m].transform("mean")
                icc_a, _, sdw_a, _ = icc1(dd, m)
                row.update({"icc1_adjusted": icc_a, "sd_within_adjusted": sdw_a})
            rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def plot_group_curves(tc: pd.DataFrame, target: str, out, title="", focus="stim") -> None:
    """Per-subject curves (session mean, thin) and group mean +- SEM across subjects, per aggregation."""
    plt = _plt()
    d = tc[(tc.target == target) & (tc.fold == "all") & (tc.condition == focus)]
    aggs = [a for a in ("average_before", "average_after") if a in set(d.aggregation)]
    if not aggs:
        return
    fig, axes = plt.subplots(1, len(aggs), figsize=(5.5 * len(aggs), 4), sharey=True, squeeze=False)
    for ax, agg in zip(axes[0], aggs):
        for stream, st in STREAM_STYLE.items():
            s = d[(d.aggregation == agg) & (d.stream == stream)]
            if s.empty:
                continue
            subj = s.groupby(["sub", "time"])["value"].mean().unstack("time")   # sessions averaged per subject
            for _, row in subj.iterrows():
                ax.plot(row.index, row.values, color=st["color"], ls=st["ls"], lw=0.6, alpha=0.35)
            mean = subj.mean(0)
            sem = subj.std(0, ddof=1) / np.sqrt(len(subj)) if len(subj) > 1 else mean * np.nan
            ax.plot(mean.index, mean.values, color=st["color"], ls=st["ls"], lw=2.2,
                    label=f"{st['label']} (n={len(subj)})")
            ax.fill_between(mean.index, mean - sem, mean + sem, color=st["color"], alpha=0.2, lw=0)
        fir_t = d[d.stream == "fir"].time
        if len(fir_t):
            ax.set_xlim(fir_t.min() - 0.5, fir_t.max() + 0.5)
        ax.axhline(0, color="k", lw=0.5)
        ax.axvline(0, color="k", lw=0.5)
        ax.set(title=agg.replace("_", " "), xlabel="time from onset (s)")
    axes[0, 0].set_ylabel("% signal change")
    axes[0, -1].legend(frameon=False, fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


def plot_group_metrics(mt: pd.DataFrame, target: str, out, title="") -> None:
    """Metric per subject: one dot per session (one column per stream), subject mean as bar."""
    plt = _plt()
    d = mt[(mt.target == target) & (mt.aggregation != "voxel")]
    if d.empty:
        return
    agg = "average_before" if "average_before" in set(d.aggregation) else d.aggregation.iloc[0]
    d = d[d.aggregation == agg]
    subs = sorted(d["sub"].unique())
    x = {s: i for i, s in enumerate(subs)}
    ms = [m for m in METRICS if m in d]
    fig, axes = plt.subplots(1, len(ms), figsize=(3.6 * len(ms), 3.6), squeeze=False)
    for ax, m in zip(axes[0], ms):
        present = [st for st in STREAM_STYLE if st in set(d.stream)]
        for k, stream in enumerate(present):
            st = STREAM_STYLE[stream]
            s = d[d.stream == stream]
            off = (k - (len(present) - 1) / 2) * 0.6 / max(len(present), 1)
            xs = s["sub"].map(x) + off
            ax.scatter(xs, s[m], s=14, color=st["color"], alpha=0.8, label=st["label"], zorder=3)
            means = s.groupby("sub")[m].mean()
            ax.scatter(means.index.map(x) + off, means.values, marker="_", s=250, color=st["color"], zorder=4)
        ax.set_xticks(range(len(subs)), [s.removeprefix("sub-") for s in subs], rotation=90, fontsize=7)
        ax.set(title=METRIC_LABELS[m], xlabel="subject")
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.suptitle(f"{title} ({agg.replace('_', ' ')}; dots = sessions, bars = subject mean)")
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


def plot_reliability(rel: pd.DataFrame, target: str, out, title="") -> None:
    """Between- vs within-subject SD per metric and stream, annotated with ICC(1)."""
    plt = _plt()
    r = rel[rel.target == target]
    if r.empty:
        return
    aggs = [a for a in ("average_before", "average_after") if a in set(r.aggregation)]
    ms = [m for m in METRICS if m in set(r.metric)]
    fig, axes = plt.subplots(len(aggs), len(ms), figsize=(3.4 * len(ms), 3.0 * len(aggs)), squeeze=False)
    for i, agg in enumerate(aggs):
        for j, m in enumerate(ms):
            ax = axes[i, j]
            rr = r[(r.aggregation == agg) & (r.metric == m)].set_index("stream")
            for k, stream in enumerate(s for s in STREAM_STYLE if s in rr.index):
                row, st = rr.loc[stream], STREAM_STYLE[stream]
                ax.bar([k - 0.18], [row.sd_between], width=0.34, color=st["color"], alpha=0.9)
                ax.bar([k + 0.18], [row.sd_within], width=0.34, color=st["color"], alpha=0.35, hatch="//")
                icc = "n/a" if not np.isfinite(row.icc1) else f"{row.icc1:.2f}"
                ax.text(k, max(row.sd_between, row.sd_within) * 1.05 if np.isfinite(row.sd_between) else 0,
                        f"ICC {icc}", ha="center", fontsize=8)
            top = np.nanmax(rr[["sd_between", "sd_within"]].to_numpy()) if len(rr) else np.nan
            if np.isfinite(top) and top > 0:
                ax.set_ylim(0, top * 1.3)                  # room for the ICC labels below the title
            ax.set_xticks(range(len(rr)), [STREAM_STYLE[s]["label"] for s in STREAM_STYLE if s in rr.index])
            ax.set_title(f"{METRIC_LABELS[m]}\n{agg.replace('_', ' ')}", fontsize=9)
            if j == 0:
                ax.set_ylabel("SD (solid: between, hatched: within)")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


def plot_stream_agreement(mt: pd.DataFrame, target: str, out, title="", cfg: dict | None = None) -> None:
    """FIR vs GLMsingle per metric, one dot per subject x session (coloured by condition if available)."""
    plt = _plt()
    d = mt[(mt.target == target) & (mt.aggregation != "voxel")]
    agg = "average_before" if "average_before" in set(d.aggregation) else (d.aggregation.iloc[0] if len(d) else None)
    if agg is None:
        return
    d = d[d.aggregation == agg]
    label = cfg["label"] if cfg and cfg["label"] in d else None
    idx = ["sub", "ses"] + ([label] if label else [])
    w = d.fillna({label: "unassigned"}) if label else d
    w = w.pivot_table(index=idx, columns="stream", values=[m for m in METRICS if m in d])
    if "fir" not in w.columns.get_level_values(1) or "glmsingle" not in w.columns.get_level_values(1):
        return
    ms = [m for m in METRICS if m in d]
    fig, axes = plt.subplots(1, len(ms), figsize=(3.4 * len(ms), 3.4), squeeze=False)
    for ax, m in zip(axes[0], ms):
        xf, yg = w[(m, "fir")], w[(m, "glmsingle")]
        ok = xf.notna() & yg.notna()
        if label:
            cols = _condition_colors(cfg["order"])
            labs = w.index.get_level_values(label)
            for c in [*cfg["order"], "unassigned"]:
                sel = ok & (labs == c)
                if sel.any():
                    ax.scatter(xf[sel], yg[sel], s=14, color=cols.get(c, "k"), alpha=0.8, label=c)
        else:
            ax.scatter(xf[ok], yg[ok], s=14, color="k", alpha=0.7)
        if ok.any():
            lo, hi = np.nanmin([xf[ok].min(), yg[ok].min()]), np.nanmax([xf[ok].max(), yg[ok].max()])
            pad = 0.05 * (hi - lo + 1e-9)
            ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], "b--", lw=0.8)
            if ok.sum() > 2:
                ax.text(0.04, 0.92, f"r = {np.corrcoef(xf[ok], yg[ok])[0, 1]:.2f}", transform=ax.transAxes, fontsize=8)
        ax.set(xlabel=f"FIR {METRIC_LABELS[m]}", ylabel="GLMsingle")
    if label:
        axes[0, 0].legend(frameon=False, fontsize=7, loc="lower right")
    fig.suptitle(f"{title} ({agg.replace('_', ' ')}; dots = subject x session)")
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


def run_group(settings: dict) -> None:
    tc, mt = collect(settings)
    cond, cfg = load_conditions(settings)
    label = cfg["label"] if cond is not None else None
    tc, mt = attach_conditions(tc, cond, cfg["label"]), attach_conditions(mt, cond, cfg["label"])
    gd = group_dir(settings)
    task = settings["data"]["task"]
    tc.to_csv(gd / f"group_task-{task}_desc-timecourses.tsv", sep="\t", index=False)
    mt.to_csv(gd / f"group_task-{task}_desc-metrics.tsv", sep="\t", index=False)
    rel = reliability(mt, label)
    rel.to_csv(gd / f"group_task-{task}_desc-reliability.tsv", sep="\t", index=False)
    cstats = None
    if label:
        cstats = condition_stats(mt, cfg)
        cstats.to_csv(gd / f"group_task-{task}_desc-conditions.tsv", sep="\t", index=False)
    n_sub = mt["sub"].nunique()
    fig_dir = out_dir(settings, "figures") / "group"
    fig_dir.mkdir(parents=True, exist_ok=True)
    targets = sorted(mt.loc[mt.aggregation != "voxel", "target"].unique())
    if not targets:
        log.warning("no region targets in any subject summary: group figures need targets with aggregation "
                    "average_before or average_after in settings.yml (only voxel-level tables were written)")
        return
    names = [c for c in condition_names(settings) if c in set(mt.condition)] or sorted(mt.condition.unique())
    focus = (settings.get("group") or {}).get("focus_condition") or names[-1 if len(names) > 1 else 0]
    if focus not in names:
        raise ValueError(f"group.focus_condition {focus!r} not among conditions {names}")
    log.info("group: %d subjects, %d sessions, %d targets, conditions %s (focus: %s)", n_sub,
             mt[["sub", "ses"]].drop_duplicates().shape[0], mt.target.nunique(), names, focus)
    mt_f, rel_f = mt[mt.condition == focus], rel[rel.condition == focus]
    plaw = pd.DataFrame()
    if len(names) > 1 and any(len(p) for p in settings["data"]["conditions"].values()):
        plaw = power_law_table(mt, settings, label)
        plaw.to_csv(gd / f"group_task-{task}_desc-powerlaw.tsv", sep="\t", index=False)
    zt = pd.DataFrame()
    if len(plaw) and ((settings.get("durationmaps") or {}).get("zhou") or {}).get("enabled", True):
        zt = cts_model_table(mt, settings, label)
        zt.to_csv(gd / f"group_task-{task}_desc-ctsmodel.tsv", sep="\t", index=False)
    sat = pd.DataFrame()
    if len(plaw):
        sat = subadditivity_table(mt, settings, label)
        sat.to_csv(gd / f"group_task-{task}_desc-subadditivity.tsv", sep="\t", index=False)
    rel = pd.DataFrame()
    if len(plaw):
        rel = relative_table(mt, settings, label)
        rel.to_csv(gd / f"group_task-{task}_desc-relative.tsv", sep="\t", index=False)
    v1l = pd.DataFrame()
    if len(plaw) and settings.get("roi_grids"):
        v1l = v1_likeness_table(mt, settings, label)
        if len(v1l):
            v1l.to_csv(gd / f"group_task-{task}_desc-v1likeness.tsv", sep="\t", index=False)
    hrfch = pd.DataFrame()
    if len(plaw) and label and "hrftask_fir" in set(mt.stream):
        hrfch = hrf_change_table(mt, plaw, cfg, duration_measures(settings)[0])
        hrfch.to_csv(gd / f"group_task-{task}_desc-hrfchange.tsv", sep="\t", index=False)
    cstats_f = cstats[cstats.condition == focus] if cstats is not None and len(cstats) else cstats
    for t in targets:
        title = f"group (n={n_sub}) {task} {t}" + (f" [{focus}]" if len(names) > 1 else "")
        pre = fig_dir / f"group_task-{task}_target-{t}"
        plot_group_curves(tc, t, f"{pre}_hrf.png", title, focus)
        plot_group_metrics(mt_f, t, f"{pre}_metrics.png", title)
        plot_reliability(rel_f, t, f"{pre}_reliability.png", title)
        plot_stream_agreement(mt_f, t, f"{pre}_streams.png", title, cfg if label else None)
        if label:
            plot_curves_by_condition(tc, t, cfg, f"{pre}_hrf_by-{label}.png", title, focus)
            plot_metrics_by_condition(mt_f, cstats_f, t, cfg, f"{pre}_metrics_by-{label}.png", title)
        if len(names) > 1:
            plot_task_conditions(tc, mt, t, names, f"{pre}_conditions.png", f"group (n={n_sub}) {task} {t}")
            if label:
                plot_task_conditions_by_dose(mt, t, names, cfg, f"{pre}_conditions_by-{label}.png",
                                             f"group (n={n_sub}) {task} {t}", measure=duration_measures(settings)[0])
                plot_task_conditions_split(tc, mt, t, names, cfg, duration_measures(settings)[0],
                                           f"{pre}_conditions_split-{label}.png", f"group (n={n_sub}) {task} {t}")
            if any(len(p) for p in settings["data"]["conditions"].values()):
                plot_duration_response(mt, t, settings, f"{pre}_duration.png", f"group (n={n_sub}) {task} {t}")
                plot_dose_summary(mt, plaw, t, settings, cfg if label else None, f"{pre}_dose_summary.png",
                                  f"group (n={n_sub}) {task} {t}")
                if len(zt):
                    plot_cts_model_summary(mt, zt, plaw, t, settings, cfg if label else None,
                                           f"{pre}_ctsmodel_dose_summary.png", f"group (n={n_sub}) {task} {t}")
                if len(hrfch):
                    plot_hrf_correlation(hrfch, t, cfg, duration_measures(settings)[0],
                                         f"{pre}_hrf_correlation.png", f"group (n={n_sub}) {task} {t}")
                if label:
                    plot_duration_response(mt, t, settings, f"{pre}_duration_by-{label}.png",
                                           f"group (n={n_sub}) {task} {t}", by=label, order=cfg["order"])
    if settings.get("roi_grids") and len(names) > 1:        # CTS: duration figures + HRF of the same voxels
        plot_roi_grids(tc, mt, zt, plaw, settings, cfg if label else None, fig_dir, n_sub)
        plot_roi_hrf(tc, mt, settings, cfg if label else None, fig_dir, n_sub)
        if len(sat):
            plot_subadditivity(sat, settings, cfg if label else None, fig_dir, n_sub)
        if len(rel):
            plot_relative(rel, settings, cfg if label else None, fig_dir, n_sub)
        if len(v1l):
            plot_v1_likeness(v1l, settings, cfg if label else None, fig_dir, n_sub)
        plot_run_r2(settings, cfg if label else None, fig_dir)
    elif settings.get("roi_grids"):                          # HRF task: its own region fits (FIR)
        if "fir" in set(tc.stream):
            plot_roi_hrf(tc, mt, settings, cfg if label else None, fig_dir, n_sub, stream="fir", condition=names[0])
            fits = hrf_fit_table(tc, settings, label, names[0])
            if len(fits):
                fits.to_csv(gd / f"group_task-{task}_desc-hrffits.tsv", sep="\t", index=False)
                plot_hrf_fit_params(fits, settings, cfg if label else None, fig_dir, n_sub)
                plot_subject_hrf(tc, fits, settings, cfg if label else None, names[0])
                plot_group_hrf_fits(tc, settings, cfg if label else None, fig_dir, n_sub, names[0])
        plot_run_r2(settings, cfg if label else None, fig_dir)
    log.info("group figures for %d targets -> %s", len(targets), fig_dir)
    if ((settings["paths"]["output"] / "durationmaps").exists() and "durationmaps" in settings
            and task == (settings.get("twostage") or {}).get("target_task", "CTS")):   # duration maps: CTS only
        from .durationmaps import plot_contrast_mosaics

        plot_contrast_mosaics(settings)


# ---------------------------------------------------------------------------
# Condition split
# ---------------------------------------------------------------------------
def _condition_colors(order):
    import matplotlib

    cmap = matplotlib.colormaps["viridis"]
    cols = {c: cmap(x) for c, x in zip(order, np.linspace(0.05, 0.85, max(len(order), 2)))}
    if order and order[0].lower() in ("placebo", "none", "baseline", "control"):
        cols[order[0]] = (0.45, 0.45, 0.45, 1.0)
    return cols


def plot_curves_by_condition(tc: pd.DataFrame, target: str, cfg: dict, out, title="", focus="stim") -> None:
    """Group mean +- SEM per condition (rows: stream, columns: aggregation); subject = mean of its sessions."""
    plt = _plt()
    label, order = cfg["label"], cfg["order"]
    d = tc[(tc.target == target) & (tc.fold == "all") & (tc.condition == focus) & tc[label].notna()]
    aggs = [a for a in ("average_before", "average_after") if a in set(d.aggregation)]
    streams = [s for s in STREAM_STYLE if s in set(d.stream)]
    if not streams:
        return
    if not aggs or not streams:
        return
    cols = _condition_colors(order)
    fig, axes = plt.subplots(len(streams), len(aggs), figsize=(5.5 * len(aggs), 3.8 * len(streams)),
                             sharey=True, squeeze=False)
    for i, stream in enumerate(streams):
        for j, agg in enumerate(aggs):
            ax = axes[i, j]
            s = d[(d.stream == stream) & (d.aggregation == agg)]
            for c in order:
                sc = s[s[label] == c]
                if sc.empty:
                    continue
                subj = sc.groupby(["sub", "time"])["value"].mean().unstack("time")
                mean = subj.mean(0)
                sem = subj.std(0, ddof=1) / np.sqrt(len(subj)) if len(subj) > 1 else mean * np.nan
                ax.plot(mean.index, mean.values, color=cols[c], lw=2, ls=STREAM_STYLE[stream]["ls"],
                        label=f"{c} (n={len(subj)})")
                ax.fill_between(mean.index, mean - sem, mean + sem, color=cols[c], alpha=0.2, lw=0)
            fir_t = d[d.stream == "fir"].time
            if len(fir_t):
                ax.set_xlim(fir_t.min() - 0.5, fir_t.max() + 0.5)
            ax.axhline(0, color="k", lw=0.5)
            ax.axvline(0, color="k", lw=0.5)
            ax.set_title(f"{STREAM_STYLE[stream]['label']}, {agg.replace('_', ' ')}")
            if i == len(streams) - 1:
                ax.set_xlabel("time from onset (s)")
            if j == 0:
                ax.set_ylabel("% signal change")
            ax.legend(frameon=False, fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


def plot_metrics_by_condition(mt: pd.DataFrame, stats_df: pd.DataFrame, target: str, cfg: dict, out,
                              title="") -> None:
    """Metric per condition: grey line per subject (paired), group mean +- SEM; p vs reference above each bar."""
    plt = _plt()
    label, order, ref = cfg["label"], cfg["order"], cfg["reference"]
    sm = subject_condition_means(mt[mt.target == target], label)
    if sm.empty:
        return
    agg = "average_before" if "average_before" in set(sm.aggregation) else sm.aggregation.iloc[0]
    sm = sm[sm.aggregation == agg]
    streams = [s for s in STREAM_STYLE if s in set(sm.stream)]
    if not streams:
        return
    cols = _condition_colors(order)
    x = {c: i for i, c in enumerate(order)}
    ms = [m for m in METRICS if m in sm]
    fig, axes = plt.subplots(len(streams), len(ms), figsize=(3.4 * len(ms), 3.3 * len(streams)),
                             squeeze=False)
    for i, stream in enumerate(streams):
        s = sm[sm.stream == stream]
        st = stats_df[(stats_df.target == target) & (stats_df.stream == stream) & (stats_df.aggregation == agg)]
        for j, m in enumerate(ms):
            ax = axes[i, j]
            w = s.pivot_table(index="sub", columns=label, values=m).reindex(columns=[c for c in order if c in set(s[label])])
            for _, row in w.iterrows():
                ax.plot([x[c] for c in w.columns], row.values, color="0.7", lw=0.8, marker="o", ms=2.5, zorder=1)
            for c in w.columns:
                v = w[c].dropna()
                sem = v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else np.nan
                ax.errorbar(x[c], v.mean(), yerr=sem, color=cols[c], marker="s", ms=7, capsize=4, lw=2, zorder=3)
                srow = st[(st.metric == m) & (st[label] == c)]
                if ref and c != ref and len(srow) and "p_uncorrected" in srow and np.isfinite(srow.p_uncorrected.iloc[0]):
                    ax.annotate(f"p={srow.p_uncorrected.iloc[0]:.2g}", (x[c], 1.0), xycoords=("data", "axes fraction"),
                                ha="center", va="top", fontsize=7)
            ax.set_xticks(range(len(order)), order)
            ax.set_xlim(-0.5, len(order) - 0.5)
            ax.set_title(f"{STREAM_STYLE[stream]['label']}: {METRIC_LABELS[m]}", fontsize=9)
    ref_txt = f"; p: paired t vs {ref}, uncorrected" if ref else ""
    fig.suptitle(f"{title} ({agg.replace('_', ' ')}; grey = subjects{ref_txt})")
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Multi-condition tasks (e.g. CTS)
# ---------------------------------------------------------------------------
def _task_condition_colors(names):
    import matplotlib

    cmap = matplotlib.colormaps["plasma"]
    return {c: cmap(x) for c, x in zip(names, np.linspace(0.05, 0.9, max(len(names), 2)))}


def _subject_means(df: pd.DataFrame, value: str, keys: list[str]) -> pd.DataFrame:
    """Average sessions within subject first, then mean +- SEM over subjects."""
    s = df.groupby(keys + ["sub"])[value].mean().reset_index()
    g = s.groupby(keys)[value]
    return pd.DataFrame({"mean": g.mean(), "sem": g.std(ddof=1) / np.sqrt(g.count()), "n": g.count()}).reset_index()


def plot_task_conditions(tc: pd.DataFrame, mt: pd.DataFrame, target: str, names: list[str], out, title="") -> None:
    """Top: group curves per condition, one panel per stream. Bottom: AUC and peak against condition per stream."""
    plt = _plt()
    d = tc[(tc.target == target) & (tc.fold == "all")]
    m = mt[(mt.target == target) & (mt.aggregation != "voxel")]
    if d.empty or m.empty:
        return
    agg = "average_before" if "average_before" in set(d.aggregation) else d.aggregation.iloc[0]
    d, m = d[d.aggregation == agg], m[m.aggregation == agg]
    streams = [s for s in STREAM_STYLE if s in set(d.stream)]
    if not streams:
        return
    cols = _task_condition_colors(names)
    ncol = max(len(streams), 2)
    fig, axes = plt.subplots(2, ncol, figsize=(4.2 * ncol, 7.4), squeeze=False)
    for j, stream in enumerate(streams):
        ax = axes[0, j]
        g = _subject_means(d[d.stream == stream], "value", ["condition", "time"])
        for c in names:
            gc = g[g.condition == c].sort_values("time")
            if gc.empty:
                continue
            ax.plot(gc.time, gc["mean"], color=cols[c], lw=1.6, label=c)
            ax.fill_between(gc.time, gc["mean"] - gc["sem"], gc["mean"] + gc["sem"], color=cols[c], alpha=0.15, lw=0)
        fir_t = d[d.stream == "fir"].time
        if len(fir_t):
            ax.set_xlim(fir_t.min() - 0.5, fir_t.max() + 0.5)
        ax.axhline(0, color="k", lw=0.5)
        ax.axvline(0, color="k", lw=0.5)
        ax.set(title=STREAM_STYLE[stream]["label"], xlabel="time from onset (s)")
        if j == 0:
            ax.set_ylabel("% signal change")
            ax.legend(frameon=False, fontsize=7, ncol=2)
    for j in range(len(streams), ncol):
        axes[0, j].axis("off")
    x = {c: i for i, c in enumerate(names)}
    for j, metric in enumerate(("auc", "peak")):
        ax = axes[1, j]
        g = _subject_means(m, metric, ["stream", "condition"])
        for stream in streams:
            gs = g[g.stream == stream].assign(x=lambda t: t.condition.map(x)).dropna(subset=["x"]).sort_values("x")
            st = STREAM_STYLE[stream]
            ax.errorbar(gs.x, gs["mean"], yerr=gs["sem"], color=st["color"], ls=st["ls"], marker="o", ms=4,
                        capsize=3, label=st["label"])
        ax.set_xticks(range(len(names)), names, rotation=45, ha="right")
        ax.axhline(0, color="k", lw=0.5)
        ax.set(title=METRIC_LABELS[metric], xlabel="condition")
    axes[1, 0].legend(frameon=False, fontsize=7)
    for j in range(2, ncol):
        axes[1, j].axis("off")
    fig.suptitle(f"{title} ({agg.replace('_', ' ')}; mean +- SEM over subjects)")
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


def plot_task_conditions_by_dose(mt: pd.DataFrame, target: str, names: list[str], cfg: dict, out, title="",
                                 measure: str = "peak") -> None:
    """Response measure against task condition, one line per dose, one panel per stream."""
    plt = _plt()
    label = cfg["label"]
    m = mt[(mt.target == target) & (mt.aggregation != "voxel") & mt[label].notna()]
    if m.empty:
        return
    agg = "average_before" if "average_before" in set(m.aggregation) else m.aggregation.iloc[0]
    m = m[m.aggregation == agg]
    streams = [s for s in STREAM_STYLE if s in set(m.stream)]
    if not streams:
        return
    dcols = _condition_colors(cfg["order"])
    x = {c: i for i, c in enumerate(names)}
    fig, axes = plt.subplots(1, len(streams), figsize=(4.4 * len(streams), 3.8), squeeze=False, sharey=True)
    for ax, stream in zip(axes[0], streams):
        g = _subject_means(m[m.stream == stream], measure, [label, "condition"])
        for dose in cfg["order"]:
            gd = g[g[label] == dose].assign(x=lambda t: t.condition.map(x)).dropna(subset=["x"]).sort_values("x")
            if gd.empty:
                continue
            ax.errorbar(gd.x, gd["mean"], yerr=gd["sem"], color=dcols[dose], marker="o", ms=4, capsize=3,
                        label=f"{dose} (n={int(gd.n.max())})")
        ax.set_xticks(range(len(names)), names, rotation=45, ha="right")
        ax.axhline(0, color="k", lw=0.5)
        ax.set_title(STREAM_STYLE[stream]["label"])
    axes[0, 0].set_ylabel(METRIC_LABELS[measure])
    axes[0, 0].legend(frameon=False, fontsize=7)
    fig.suptitle(f"{title} ({agg.replace('_', ' ')}; {measure} by {label}, mean +- SEM over subjects)")
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Response against stimulus duration (CTS)
# ---------------------------------------------------------------------------
def _durations(settings: dict) -> tuple[dict, dict]:
    """Total stimulus duration (s) and number of pulses per condition."""
    conds = settings["data"].get("conditions") or {}
    return ({c: float(sum(p[1] for p in ps)) for c, ps in conds.items()},
            {c: len(ps) for c, ps in conds.items()})


def plot_duration_response(mt: pd.DataFrame, target: str, settings: dict, out, title="", by: str | None = None,
                           order: list | None = None, measure: str | None = None) -> None:
    """Response measure (group.duration_metric) against total stimulus duration (log axis), the measure
    normalised to the longest single pulse (+ model predictions), and measure / duration.

    Single-pulse conditions form the line; multi-pulse conditions (e.g. isi_64) are open markers at their total
    duration; conditions without pulses (dur_0) are a dashed baseline. Mean +- SEM over subjects (sessions are
    averaged within subject first). With ``by`` (e.g. dose), one panel row per stream and one line per level.
    """
    plt = _plt()
    measure = measure or duration_measures(settings)[0]
    mlab = METRIC_LABELS[measure]
    dur, npulse = _durations(settings)
    m = mt[(mt.target == target) & (mt.aggregation != "voxel") & mt.condition.isin(list(dur))]
    if by:
        m = m[m[by].notna()]
    if m.empty or measure not in m:
        return
    agg = "average_before" if "average_before" in set(m.aggregation) else m.aggregation.iloc[0]
    m = m[m.aggregation == agg]
    streams = [s for s in STREAM_STYLE if s in set(m.stream)]
    if not streams:
        return
    single = sorted([c for c in dur if npulse[c] == 1], key=dur.get)
    multi = [c for c in dur if npulse[c] > 1]
    null = [c for c in dur if npulse[c] == 0]
    ref = single[-1] if single else None
    preds = settings["data"].get("predictions") or {}

    def series(df):
        g = _subject_means(df, measure, ["condition"]).set_index("condition")
        return g

    def draw(ax_auc, ax_norm, ax_gain, g, color, ls, label):
        xs = [dur[c] for c in single if c in g.index]
        ys = np.array([g.loc[c, "mean"] for c in single if c in g.index])
        es = np.array([g.loc[c, "sem"] for c in single if c in g.index])
        ax_auc.errorbar(xs, ys, yerr=es, color=color, ls=ls, marker="o", ms=4, capsize=3, label=label)
        for c in multi:
            if c in g.index:
                ax_auc.errorbar(dur[c], g.loc[c, "mean"], yerr=g.loc[c, "sem"], color=color, marker="o", ms=7,
                                mfc="white", capsize=3, ls="none")
        for c in null:
            if c in g.index:
                ax_auc.axhline(g.loc[c, "mean"], color=color, ls="--", lw=0.8)
        if ref in g.index and g.loc[ref, "mean"] != 0:
            s = g.loc[ref, "mean"]
            ax_norm.plot(xs, ys / s, color=color, ls=ls, marker="o", ms=4, label=label)
            for c in multi:
                if c in g.index:
                    ax_norm.plot(dur[c], g.loc[c, "mean"] / s, color=color, marker="o", ms=7, mfc="white", ls="none")
        ax_gain.plot(xs, ys / np.array(xs), color=color, ls=ls, marker="o", ms=4, label=label)
        for c in multi:
            if c in g.index:
                ax_gain.plot(dur[c], g.loc[c, "mean"] / dur[c], color=color, marker="o", ms=7, mfc="white", ls="none")

    rows = streams if by else [None]
    fig, axes = plt.subplots(len(rows), 3, figsize=(14, 3.8 * len(rows)), squeeze=False)
    for i, stream in enumerate(rows):
        ax_auc, ax_norm, ax_gain = axes[i]
        if by:
            cols = _condition_colors(order)
            for lev in order:
                g = series(m[(m.stream == stream) & (m[by] == lev)])
                if len(g):
                    draw(ax_auc, ax_norm, ax_gain, g, cols[lev], "-", f"{lev} (n={int(g.n.max())})")
            ax_auc.set_title(f"{STREAM_STYLE[stream]['label']}: {measure}")
        else:
            for stream_ in streams:
                st = STREAM_STYLE[stream_]
                draw(ax_auc, ax_norm, ax_gain, series(m[m.stream == stream_]), st["color"], st["ls"], st["label"])
            ax_auc.set_title(mlab)
        if preds and ref in preds and preds[ref]:
            xs = [dur[c] for c in single if c in preds]
            ax_norm.plot(xs, [preds[c] / preds[ref] for c in single if c in preds], color="0.4", lw=1, marker="D",
                         ms=3, label="Zhou 2018 model prediction")
            for c in multi:
                if c in preds:
                    ax_norm.plot(dur[c], preds[c] / preds[ref], color="0.4", marker="D", ms=6, mfc="white", ls="none")
        from matplotlib.ticker import NullFormatter, NullLocator

        ticks = sorted({round(dur[c], 4) for c in single + multi})
        for ax in (ax_auc, ax_norm, ax_gain):
            ax.set_xscale("log")
            ax.xaxis.set_minor_locator(NullLocator())
            ax.xaxis.set_minor_formatter(NullFormatter())
            ax.set_xticks(ticks, [f"{1000 * t:.0f}" for t in ticks])
            ax.set_xlabel("total stimulus duration (ms)")
        ax_auc.set_ylabel(mlab)
        ax_norm.set(title=f"{measure} relative to {ref}", ylabel=f"relative {measure}")
        ax_norm.axhline(1, color="k", lw=0.4)
        ax_gain.set_yscale("log")
        ax_gain.set(title=f"{measure} / duration (flat = linear summation)", ylabel=f"{measure} per s of stimulation")
        ax_auc.legend(frameon=False, fontsize=7)
        if i == 0:
            ax_norm.legend(frameon=False, fontsize=7)
    note = "open markers: " + ", ".join(multi) if multi else ""
    if null:
        note += ("; " if note else "") + "dashed: " + ", ".join(null)
    fig.suptitle(f"{title} ({agg.replace('_', ' ')}; mean +- SEM over subjects; {note})")
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Dose summary: power-law fit of the duration curve
# ---------------------------------------------------------------------------
def fit_power_law(d: np.ndarray, y: np.ndarray) -> tuple[float, float, float]:
    """Fit y = A * d**n (least squares on the linear scale, started from a log-log fit). Returns A, n, r^2."""
    from scipy.optimize import curve_fit

    d, y = np.asarray(d, float), np.asarray(y, float)
    ok = np.isfinite(d) & np.isfinite(y) & (d >= 0)
    d, y = d[ok], y[ok]
    if (d > 0).sum() < 3:
        return np.nan, np.nan, np.nan
    zero = (d == 0).any()                 # a d = 0 point (null trial): the model predicts 0 there, needs n > 0
    pos = (y > 0) & (d > 0)
    if pos.sum() >= 2:
        n0, logA0 = np.polyfit(np.log(d[pos]), np.log(y[pos]), 1)
        p0 = (np.exp(logA0), n0)
    else:
        p0 = (max(y.mean(), 1e-3), 0.5)
    lo_n = 1e-3 if zero else -2
    p0 = (p0[0], float(np.clip(p0[1], lo_n + 1e-3, 2.99)))
    model = lambda x, A, n: A * np.where(x > 0, np.abs(x) ** n, 0.0)
    try:
        (A, n), _ = curve_fit(model, d, y, p0=p0, bounds=([0, lo_n], [np.inf, 3]), maxfev=10000)
    except (RuntimeError, ValueError):
        return np.nan, np.nan, np.nan
    pred = model(d, A, n)
    ss = ((y - y.mean()) ** 2).sum()
    return float(A), float(n), float(1 - ((y - pred) ** 2).sum() / ss) if ss > 0 else np.nan


def _null_conditions(settings: dict) -> list:
    """Conditions without pulses (null trials, e.g. dur_0) used as a d = 0 point (durationmaps.include_null)."""
    if not (settings.get("durationmaps") or {}).get("include_null", True):
        return []
    dur, npulse = _durations(settings)
    return [c for c in dur if npulse[c] == 0]


def _null_value(a: pd.Series, c: str, stream: str):
    """Amplitude of null condition c: measured (FIR / two-stage), 0 for GLMsingle streams (not modelled), else None."""
    if c in a.index and np.isfinite(a[c]):
        return float(a[c])
    return 0.0 if stream.startswith("glmsingle") else None


def _xlog(dvals, d_min: float):
    """Positions on a log duration axis: d = 0 drawn at d_min / 2.5 (labelled 0)."""
    return np.where(np.asarray(dvals, float) > 0, dvals, d_min / 2.5)


def power_law_table(mt: pd.DataFrame, settings: dict, label: str | None) -> pd.DataFrame:
    """Per target x stream x subject x dose x measure: power-law fit over single-pulse conditions (+ the null trial
    as a d = 0 point: measured for FIR / two-stage, 0 for GLMsingle), + isi/single ratio.

    Measures: ``group.duration_metrics`` (peak, auc, early); ``measure`` column.

    Sessions of the same dose are averaged within subject first. Without dose labels, level 'all' (all sessions).
    """
    dur, npulse = _durations(settings)
    single = [c for c in dur if npulse[c] == 1]
    multi = [c for c in dur if npulse[c] > 1]
    null = _null_conditions(settings)
    m = mt[(mt.aggregation != "voxel") & mt.condition.isin(list(dur))].copy()
    measures = [x for x in duration_measures(settings)[1] if x in m]
    if not measures or m.empty:
        return pd.DataFrame()
    lab = label or "_level"
    if not label:
        m[lab] = "all"
    m = m[m[lab].notna()]
    g = m.groupby(["target", "stream", "aggregation", "sub", lab, "condition"], as_index=False)[measures].mean()
    rows = []
    for (target, stream, agg, sub, lev), d in g.groupby(["target", "stream", "aggregation", "sub", lab]):
        for measure in measures:
            a = d.set_index("condition")[measure]
            cs = [c for c in single if c in a.index]
            xs, ys = [dur[c] for c in cs], [a[c] for c in cs]
            nulls = [(c, _null_value(a, c, stream)) for c in null]
            nulls = [(c, v) for c, v in nulls if v is not None]
            xs, ys = [0.0] * len(nulls) + xs, [v for _, v in nulls] + ys
            A, n, r2 = fit_power_law(xs, ys)
            row = {"target": target, "stream": stream, "aggregation": agg, "sub": sub, lab: lev, "measure": measure,
                   "A": A, "n": n, "fit_r2": r2, "n_conditions": len(xs), "includes_null": bool(nulls)}
            for c in multi:        # ratio to the single pulse of the same total duration (e.g. isi_64 / dur_32)
                same = [s for s in single if abs(dur[s] - dur[c]) < 1e-3]
                if c in a.index and same and same[0] in a.index and a[same[0]] != 0:
                    row[f"ratio_{c}_over_{same[0]}"] = float(a[c] / a[same[0]])
            rows.append(row)
    out = pd.DataFrame(rows)
    return out.rename(columns={"_level": "level"}) if not label else out


def plot_dose_summary(mt: pd.DataFrame, pl: pd.DataFrame, target: str, settings: dict, cfg: dict | None, out,
                      title="") -> None:
    """Rows: streams. Columns: primary measure vs duration per dose with power-law fit; exponent n; scale A;
    isi/single ratio; exponent n per dose for every measure (robustness: peak / AUC / early window)."""
    from scipy import stats

    plt = _plt()
    measure, measures = duration_measures(settings)
    p_all = pl[pl.target == target]
    dur, npulse = _durations(settings)
    single = sorted([c for c in dur if npulse[c] == 1], key=dur.get)
    null = _null_conditions(settings)
    label = cfg["label"] if cfg else None
    lab = label or "level"
    levels = cfg["order"] if cfg else ["all"]
    ref = cfg["reference"] if cfg else None
    p = p_all[p_all.measure == measure] if "measure" in p_all else p_all
    if p.empty:
        return
    agg = "average_before" if "average_before" in set(p.aggregation) else p.aggregation.iloc[0]
    p, p_all = p[p.aggregation == agg], p_all[p_all.aggregation == agg]
    m = mt[(mt.target == target) & (mt.aggregation == agg) & mt.condition.isin(single + null)]
    if label:
        m = m[m[label].notna()]
    else:
        m = m.assign(level="all")
    streams = [s for s in STREAM_STYLE if s in set(p.stream)]
    if not streams:
        return
    ratio_col = next((c for c in p.columns if c.startswith("ratio_") and p[c].notna().any()), None)
    ncol = (4 if ratio_col else 3) + 2          # + veridical-axis panel + exponent-by-measure panel
    cols = _condition_colors(levels)
    x = {lev: i for i, lev in enumerate(levels)}
    fig, axes = plt.subplots(len(streams), ncol, figsize=(4.0 * ncol, 3.3 * len(streams)), squeeze=False)
    ticks = [dur[c] for c in single]
    dd = np.geomspace(min(ticks), max(ticks), 50)
    dd_lin = np.linspace(0, max(ticks) * 1.05, 200)
    for i, stream in enumerate(streams):
        ps, ms = p[p.stream == stream], m[m.stream == stream]
        ax = axes[i, 0]
        ax_lin = axes[i, 1]
        lin_ref = None
        for lev in levels:
            g = _subject_means(ms[ms[lab] == lev], measure, ["condition"]).set_index("condition")
            cs = [c for c in single if c in g.index]
            if not cs:
                continue
            for c in null:            # d = 0 point (0 for GLMsingle streams)
                if c not in g.index and stream.startswith("glmsingle"):
                    g.loc[c, ["mean", "sem"]] = [0.0, 0.0]
            cs = [c for c in null if c in g.index] + cs
            xs, ys = np.array([dur[c] for c in cs]), g.loc[cs, "mean"].to_numpy(float)
            A, n, _ = fit_power_law(xs, ys)
            ax.errorbar(_xlog(xs, min(ticks)), ys, yerr=g.loc[cs, "sem"].to_numpy(float), color=cols[lev], ls="none",
                        marker="o", ms=4, capsize=3)
            ax_lin.errorbar(1000 * xs, ys, yerr=g.loc[cs, "sem"].to_numpy(float), color=cols[lev], ls="none",
                            marker="o", ms=4, capsize=3)
            if np.isfinite(n):
                ax.plot(dd, A * dd ** n, color=cols[lev], lw=1.5, label=f"{lev}: n={n:.2f}")
                ax_lin.plot(1000 * dd_lin, A * dd_lin ** n, color=cols[lev], lw=1.5, label=f"{lev}: n={n:.2f}")
                if lin_ref is None or lev == ref:
                    lin_ref = A * max(ticks) ** n                       # linear reference through the longest pulse
        ax.set_xscale("log")
        xt = ([min(ticks) / 2.5] if null else []) + ticks
        ax.set_xticks(xt, (["0"] if null else []) + [f"{1000 * t:.0f}" for t in ticks], minor=False)
        ax.minorticks_off()
        ax.set(title=f"{STREAM_STYLE[stream]['label']}: {measure} = A d^n", xlabel="duration (ms)",
               ylabel=METRIC_LABELS[measure])
        ax.legend(frameon=False, fontsize=7)
        # same fits on a veridical (linear) duration axis: the curvature is the exponent
        if lin_ref is not None:
            ax_lin.plot(1000 * dd_lin, lin_ref * dd_lin / max(ticks), color="0.5", ls="--", lw=1, label="n = 1 (linear)")
        ax_lin.set_xlim(0, 1000 * max(ticks) * 1.05)
        ax_lin.set_ylim(bottom=0)
        ax_lin.set(title=f"{measure} = A d^n, linear duration axis", xlabel="duration (ms)",
                   ylabel=METRIC_LABELS[measure])
        ax_lin.legend(frameon=False, fontsize=7)
        for j, (col, ylab) in enumerate((("n", "exponent n (1 = linear)"), ("A", f"scale A ({measure} at 1 s)"),
                                         (ratio_col, f"{measure} ratio " + ratio_col.removeprefix("ratio_")
                                          .replace("_over_", " / ") if ratio_col else ""))[: ncol - 3], start=2):
            ax = axes[i, j]
            w = ps.pivot_table(index="sub", columns=lab, values=col).reindex(columns=[lv for lv in levels
                                                                                     if lv in set(ps[lab])])
            for _, row in w.iterrows():
                ax.plot([x[c] for c in w.columns], row.values, color="0.75", lw=0.8, marker="o", ms=2.5, zorder=1)
            for lev in w.columns:
                v = w[lev].dropna()
                sem = v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else np.nan
                ax.errorbar(x[lev], v.mean(), yerr=sem, color=cols[lev], marker="s", ms=7, capsize=4, lw=2, zorder=3)
                if ref and lev != ref and ref in w:
                    pair = w[[lev, ref]].dropna()
                    if len(pair) > 2:
                        pv = stats.ttest_rel(pair[lev], pair[ref]).pvalue
                        ax.annotate(f"p={pv:.2g}", (x[lev], 1.0), xycoords=("data", "axes fraction"), ha="center",
                                    va="top", fontsize=7)
            if col == "n":
                ax.axhline(1, color="k", lw=0.5, ls="--")
            if col == ratio_col:
                ax.axhline(1, color="k", lw=0.5, ls="--")
            ax.set_xticks(range(len(levels)), levels)
            ax.set_xlim(-0.5, len(levels) - 0.5)
            ax.set_title(ylab, fontsize=9)
        # robustness: exponent per dose for each measure (mean +- SEM over subjects)
        ax = axes[i, -1]
        pa = p_all[p_all.stream == stream]
        mstyle = {"peak": "-", "auc": "--", "auc10": "-.", "early": ":"}
        for mm in measures:
            pm = pa[pa.measure == mm] if "measure" in pa else pa
            gm = pm.groupby(lab)["n"].agg(["mean", "std", "count"]).reindex([lv for lv in levels if lv in set(pm[lab])])
            ax.errorbar([x[lv] for lv in gm.index], gm["mean"], yerr=gm["std"] / np.sqrt(gm["count"]), color="k",
                        ls=mstyle.get(mm, "-"), marker="o", ms=4, capsize=3, label=mm, lw=2 if mm == measure else 1)
        ax.axhline(1, color="k", lw=0.5, ls="--")
        ax.set_xticks(range(len(levels)), levels)
        ax.set_xlim(-0.5, len(levels) - 0.5)
        ax.set_title("exponent n by measure", fontsize=9)
        ax.legend(frameon=False, fontsize=7)
    ref_txt = f"; p: paired t vs {ref}, uncorrected" if ref else ""
    fig.suptitle(f"{title} ({agg.replace('_', ' ')}; measure: {measure}; fits per subject x {lab} on single pulses"
                 f"{' + ' + null[0] + ' at d = 0' if null else ''}; "
                 f"grey = subjects{ref_txt})")
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)



# ---------------------------------------------------------------------------
# Compressive temporal summation model (Zhou et al. 2018) at region level
# ---------------------------------------------------------------------------
def _cts_model_inputs(settings: dict):
    """Single-pulse conditions (by duration), the multi-pulse condition (isi), their pulses and the model config."""
    from .durationmaps import condition_pulses

    dur, npulse = _durations(settings)
    single = sorted([c for c in dur if npulse[c] == 1], key=dur.get)
    multi = [c for c in dur if npulse[c] > 1]
    cfg = dict(settings.get("durationmaps") or {})
    cfg["zhou"] = {**(cfg.get("zhou") or {}), **((settings.get("group") or {}).get("zhou") or {})}
    sp, ip = condition_pulses(settings, single)
    use_isi = bool(cfg["zhou"].get("include_isi", True)) and ip is not None and multi
    return dur, single, (multi[0] if use_isi else None), sp + ([ip] if use_isi else []), cfg


def _cts_sets(null_used: list, sets: list) -> list:
    """Model pulse sets with the null conditions (no pulses: summed response 0) in front."""
    return [[] for _ in null_used] + sets


def cts_model_table(mt: pd.DataFrame, settings: dict, label: str | None) -> pd.DataFrame:
    """Per target x stream x subject x dose x measure: CTS-model fit (tau, sigma, n, gain g, R2) to the region-level
    amplitudes of the single pulses (+ isi_64, + the null trial as a d = 0 point: measured for FIR / two-stage, 0 for
    GLMsingle). Same grid / settings as the voxel maps (``durationmaps.zhou``,
    overridable with ``group.zhou``). Sessions of the same dose are averaged within subject first."""
    from .durationmaps import fit_zhou_grid, zhou_bank

    dur, single, isi, sets, cfg = _cts_model_inputs(settings)
    null = _null_conditions(settings)
    conds = single + ([isi] if isi else [])
    m = mt[(mt.aggregation != "voxel") & mt.condition.isin(conds + null)].copy()
    measures = [x for x in duration_measures(settings)[1] if x in m]
    if not measures or m.empty or len(single) < 3:
        return pd.DataFrame()
    lab = label or "_level"
    if not label:
        m[lab] = "all"
    m = m[m[lab].notna()]
    g = m.groupby(["target", "stream", "aggregation", "sub", lab, "condition"], as_index=False)[measures].mean()
    batches = {}                     # number of null points used -> (keys, amplitude columns)
    for k, d in g.groupby(["target", "stream", "aggregation", "sub", lab]):
        for measure in measures:
            a = d.set_index("condition")[measure]
            if not all(c in a.index for c in conds):
                continue
            nv = [v for v in (_null_value(a, c, k[1]) for c in null) if v is not None]
            b = batches.setdefault(len(nv), ([], []))
            b[0].append((*k, measure))
            b[1].append(np.concatenate([nv, a.loc[conds].to_numpy(float)]))
    rows = []
    for n_null, (keys, cols) in batches.items():
        params, S = zhou_bank(_cts_sets(null[:n_null], sets), cfg)
        f = fit_zhou_grid(np.array(cols).T, params, S)
        for i, (target, stream, agg, sub, lev, measure) in enumerate(keys):
            rows.append({"target": target, "stream": stream, "aggregation": agg, "sub": sub, lab: lev,
                         "measure": measure, "tau_ms": f["tau"][i], "sigma": f["sigma"][i], "n_cts": f["n"][i],
                         "g": f["g"][i], "fit_r2": f["r2"][i], "n_conditions": len(conds) + n_null,
                         "includes_isi": bool(isi), "includes_null": bool(n_null)})
    if not rows:
        return pd.DataFrame()
    out = pd.DataFrame(rows)
    return out.rename(columns={"_level": "level"}) if not label else out


def plot_cts_model_summary(mt: pd.DataFrame, zt: pd.DataFrame, pl: pd.DataFrame, target: str, settings: dict,
                           cfg: dict | None, out, title="") -> None:
    """Rows: streams. Columns: data vs CTS-model fit per dose (log and linear duration axis; isi_64 as an open
    symbol at its total duration, the model's isi prediction as a cross); per-subject tau, sigma, gain, n (if free)
    and fit R2 (with the power law's R2 for comparison) by dose."""
    from scipy import stats

    from .durationmaps import fit_zhou_grid, zhou_bank, zhou_predict

    plt = _plt()
    measure = duration_measures(settings)[0]
    dur, single, isi, sets, zcfg = _cts_model_inputs(settings)
    null = _null_conditions(settings)
    conds = single + ([isi] if isi else [])
    label = cfg["label"] if cfg else None
    lab = label or "level"
    levels = cfg["order"] if cfg else ["all"]
    ref = cfg["reference"] if cfg else None
    z = zt[(zt.target == target) & (zt.measure == measure)]
    if z.empty:
        return
    agg = "average_before" if "average_before" in set(z.aggregation) else z.aggregation.iloc[0]
    z = z[z.aggregation == agg]
    p = pl[(pl.target == target) & (pl.aggregation == agg)]
    p = p[p.measure == measure] if "measure" in p else p
    m = mt[(mt.target == target) & (mt.aggregation == agg) & mt.condition.isin(conds + null)]
    m = m[m[label].notna()] if label else m.assign(level="all")
    streams = [s for s in STREAM_STYLE if s in set(z.stream)]
    if not streams:
        return
    n_free = z["n_cts"].nunique() > 1
    pcols = [("tau_ms", "time constant tau (ms)", True), ("sigma", "semi-saturation sigma", True),
             ("g", f"gain g ({measure} per s of summed response)", False)]
    if n_free:
        pcols.append(("n_cts", "exponent n", False))
    pcols.append(("fit_r2", "fit R2 (CTS model; power law dashed)", False))
    ncol = 2 + len(pcols)
    colors = _condition_colors(levels)
    x = {lev: i for i, lev in enumerate(levels)}
    ticks = [dur[c] for c in single]
    dd = np.geomspace(min(ticks), max(ticks), 40)
    dd_lin = np.linspace(0.0, max(ticks), 60)          # linear axis: from d = 0 (model prediction 0 there)
    curve_sets = [[[0.0, float(t)]] for t in dd]
    curve_sets_lin = [[[0.0, float(t)]] if t > 0 else [] for t in dd_lin]
    fig, axes = plt.subplots(len(streams), ncol, figsize=(4.0 * ncol, 3.4 * len(streams)), squeeze=False)
    for i, stream in enumerate(streams):
        zs, ms, ps = z[z.stream == stream], m[m.stream == stream], p[p.stream == stream]
        ax_log, ax_lin = axes[i, 0], axes[i, 1]
        for lev in levels:
            gm = _subject_means(ms[ms[lab] == lev], measure, ["condition"]).set_index("condition")
            if not all(c in gm.index for c in conds):
                continue
            for c in null:
                if c not in gm.index and stream.startswith("glmsingle"):
                    gm.loc[c, ["mean", "sem"]] = [0.0, 0.0]
            nulls = [c for c in null if c in gm.index]
            # fit to the group-mean curve of this dose (display); parameters panels use per-subject fits
            params, S = zhou_bank(_cts_sets(nulls, sets), zcfg)
            f = fit_zhou_grid(gm.loc[nulls + conds, "mean"].to_numpy(float)[:, None], params, S)
            tau, sg, nn, gg = f["tau"][0] / 1000, f["sigma"][0], f["n"][0], f["g"][0]
            xs = np.array(ticks)
            for ax, is_log in ((ax_log, True), (ax_lin, False)):
                ax.errorbar(1000 * xs, gm.loc[single, "mean"], yerr=gm.loc[single, "sem"], color=colors[lev],
                            ls="none", marker="o", ms=4, capsize=3)
                for c in nulls:       # d = 0 point
                    ax.errorbar(1000 * (min(ticks) / 2.5 if is_log else 0.0), gm.loc[c, "mean"],
                                yerr=gm.loc[c, "sem"], color=colors[lev], ls="none", marker="o", ms=4, capsize=3)
                if np.isfinite(tau):
                    xx, cs_ = (dd, curve_sets) if is_log else (dd_lin, curve_sets_lin)
                    pred = gg * zhou_predict(cs_, tau, sg, nn, zcfg)
                    ax.plot(1000 * xx, pred, color=colors[lev], lw=1.5,
                            label=f"{lev}: tau={1000 * tau:.0f} ms, sigma={sg:.2g}" + (f", n={nn:.1f}" if n_free else ""))
                    if is_log and nulls:      # model prediction at d = 0 (always 0) at the '0' position
                        ax.plot(1000 * min(ticks) / 2.5, 0.0, marker="x", color=colors[lev], ms=7, ls="none")
                if isi:
                    xi = 1000 * dur[isi]
                    ax.errorbar(xi * 1.04, gm.loc[isi, "mean"], yerr=gm.loc[isi, "sem"], color=colors[lev],
                                ls="none", marker="o", mfc="white", ms=5, capsize=3)
                    if np.isfinite(tau):
                        ax.plot(xi * 1.04, gg * zhou_predict([sets[-1]], tau, sg, nn, zcfg)[0], marker="x",
                                color=colors[lev], ms=7, ls="none")
        ax_log.set_xscale("log")
        ax_log.set_xticks([1000 * t for t in ([min(ticks) / 2.5] if null else []) + ticks],
                          (["0"] if null else []) + [f"{1000 * t:.0f}" for t in ticks])
        ax_log.minorticks_off()
        ax_log.set(title=f"{STREAM_STYLE[stream]['label']}: CTS model fit", xlabel="duration (ms)",
                   ylabel=METRIC_LABELS.get(measure, measure))
        ax_log.legend(frameon=False, fontsize=6.5)
        ax_lin.set_xlim(0, 1000 * max(ticks) * 1.1), ax_lin.set_ylim(bottom=0)
        ax_lin.set(title="linear duration axis" + (" (open: isi_64, x: model)" if isi else ""),
                   xlabel="duration (ms)", ylabel=METRIC_LABELS.get(measure, measure))
        for j, (col, ylab, logy) in enumerate(pcols, start=2):
            ax = axes[i, j]
            w = zs.pivot_table(index="sub", columns=lab, values=col).reindex(
                columns=[lv for lv in levels if lv in set(zs[lab])])
            for _, row in w.iterrows():
                ax.plot([x[c] for c in w.columns], row.values, color="0.75", lw=0.8, marker="o", ms=2.5, zorder=1)
            for lev in w.columns:
                v = w[lev].dropna()
                if logy:       # geometric mean +- SEM on the log scale
                    lv_ = np.log10(v)
                    c_, e_ = lv_.mean(), lv_.std(ddof=1) / np.sqrt(len(lv_)) if len(lv_) > 1 else np.nan
                    ax.errorbar(x[lev], 10 ** c_, yerr=[[10 ** c_ - 10 ** (c_ - e_)], [10 ** (c_ + e_) - 10 ** c_]]
                                if np.isfinite(e_) else None, color=colors[lev], marker="s", ms=7, capsize=4, lw=2,
                                zorder=3)
                else:
                    sem = v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else np.nan
                    ax.errorbar(x[lev], v.mean(), yerr=sem, color=colors[lev], marker="s", ms=7, capsize=4, lw=2,
                                zorder=3)
                if ref and lev != ref and ref in w:
                    pair = w[[lev, ref]].dropna()
                    if len(pair) > 2:
                        a_, b_ = (np.log10(pair[lev]), np.log10(pair[ref])) if logy else (pair[lev], pair[ref])
                        ax.annotate(f"p={stats.ttest_rel(a_, b_).pvalue:.2g}", (x[lev], 1.0),
                                    xycoords=("data", "axes fraction"), ha="center", va="top", fontsize=7)
            if col == "fit_r2" and len(ps):
                pr = ps.groupby(lab)["fit_r2"].mean().reindex([lv for lv in levels if lv in set(ps[lab])])
                ax.plot([x[lv] for lv in pr.index], pr.values, color="k", ls="--", lw=1, marker="", label="power law")
                ax.legend(frameon=False, fontsize=7)
            if logy:
                ax.set_yscale("log")
            ax.set_xticks(range(len(levels)), levels)
            ax.set_xlim(-0.5, len(levels) - 0.5)
            ax.set_title(ylab, fontsize=9)
    zc = zcfg["zhou"]
    nfix = "n free" if n_free else f"n = {zc.get('n', 2)}"
    ref_txt = f"; p: paired t vs {ref} (log scale for tau, sigma), uncorrected" if ref else ""
    fig.suptitle(f"{title}: compressive temporal summation (Zhou et al. 2018; {nfix}; "
                 f"{'single pulses + ' + isi if isi else 'single pulses'}{' + ' + null[0] + ' at d = 0 (x: model)' if null else ''}; "
                 f"{agg.replace('_', ' ')}; measure: "
                 f"{measure}; fits per subject x {lab}; grey = subjects{ref_txt})", fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


# ---------------------------------------------------------------------------
# ROI grids (settings roi_grids: 3 x 3 panels, one per region target)
# ---------------------------------------------------------------------------
def _roi_label(target: str) -> str:
    return target.removesuffix("_before").removesuffix("_after").removesuffix("lv")


def plot_roi_grids(tc: pd.DataFrame, mt: pd.DataFrame, zt: pd.DataFrame, pl: pd.DataFrame, settings: dict,
                   cfg: dict | None, fig_dir, n_sub: int) -> None:
    """Per roi_grid and method (stream): (1) modeled responses per condition (mean over subjects; sessions averaged
    within subject), (2) CTS-model fits per dose (data: mean +- SEM over subjects; curve: model fitted to the group
    mean of each dose), and (3) per grid, power-law exponent and CTS-model parameters across ROIs by dose."""
    from .durationmaps import fit_zhou_grid, zhou_bank, zhou_predict

    plt = _plt()
    task = settings["data"]["task"]
    measure = duration_measures(settings)[0]
    dur, npulse = _durations(settings)
    conds_all = [c for c in condition_names(settings)]
    single = sorted([c for c in dur if npulse[c] == 1], key=dur.get)
    null = _null_conditions(settings)
    _, _, isi, sets, zcfg = _cts_model_inputs(settings)
    conds_fit = single + ([isi] if isi else [])
    label = cfg["label"] if cfg else None
    lab = label or "level"
    levels = cfg["order"] if cfg else ["all"]
    colors = _condition_colors(levels)
    ccol = {c: plt.cm.viridis(i / max(len(single) - 1, 1)) for i, c in enumerate(single)}
    ticks = [dur[c] for c in single]
    x0 = min(ticks) / 2.5
    dd = np.geomspace(min(ticks), max(ticks), 40)
    curve_sets = [[[0.0, float(t)]] for t in dd]
    dd_lin = np.linspace(0.0, max(ticks), 60)
    curve_sets_lin = [[[0.0, float(t)]] if t > 0 else [] for t in dd_lin]
    agg = "average_before"
    for grid in settings["roi_grids"]:
        tg = [t for t in grid["targets"] if t in set(mt.target)]
        if not tg:
            continue
        streams = [s for s in STREAM_STYLE if s in set(mt[mt.target.isin(tg)].stream)]
        pre = fig_dir / f"group_task-{task}_grid-{grid['name']}"
        nr = int(np.ceil(len(tg) / 3))
        for stream in streams:
            # (1) modeled responses
            fig, axes = plt.subplots(nr, 3, figsize=(15, 3.6 * nr), squeeze=False, sharex=True)
            for ax, t in zip(axes.flat, tg):
                d = tc[(tc.target == t) & (tc.stream == stream) & (tc.aggregation == agg) & (tc.fold == "all")]
                for c in conds_all:
                    dc = d[d.condition == c]
                    if dc.empty:
                        continue
                    m = dc.groupby(["sub", "time"])["value"].mean().groupby("time").mean()
                    style = dict(color=ccol.get(c, "0.5" if npulse.get(c) == 0 else "tab:red"),
                                 ls="--" if npulse.get(c, 1) != 1 else "-", lw=1.4)
                    ax.plot(m.index, m.values, label=c, **style)
                nv = mt[(mt.target == t) & (mt.stream == stream)]["n_voxels"].median()
                ax.set_title(f"{_roi_label(t)} (median {nv:.0f} voxels over subjects)", fontsize=10)
                ax.axhline(0, color="k", lw=0.5), ax.axvline(0, color="k", lw=0.5)
            for ax in axes.flat[len(tg):]:
                ax.axis("off")
            for ax in axes[-1]:
                ax.set_xlabel("time from onset (s)")
            for ax in axes[:, 0]:
                ax.set_ylabel("% signal change")
            axes.flat[0].legend(fontsize=7, frameon=False, ncol=2)
            fig.suptitle(f"group (n={n_sub}) {task} {grid.get('title', grid['name'])}: modeled responses, "
                         f"{STREAM_STYLE[stream]['label']} (sessions averaged)", fontsize=11)
            fig.tight_layout()
            fig.savefig(f"{pre}_stream-{stream}_responses.png", dpi=110)
            plt.close(fig)
            # (1b) modeled responses split by dose: rows = doses, columns = ROIs (shared y per column)
            if label:
                levs = [lv for lv in levels if lv in set(tc[label].dropna())]
                fig, axes = plt.subplots(len(levs), len(tg), figsize=(2.6 * len(tg), 2.4 * len(levs)), squeeze=False,
                                         sharex=True, sharey="col")
                for j, t in enumerate(tg):
                    d = tc[(tc.target == t) & (tc.stream == stream) & (tc.aggregation == agg) & (tc.fold == "all")]
                    for i, lev in enumerate(levs):
                        ax = axes[i, j]
                        dl = d[d[label] == lev]
                        for c in conds_all:
                            dc = dl[dl.condition == c]
                            if dc.empty:
                                continue
                            subj = dc.groupby(["sub", "time"])["value"].mean().unstack("time")   # subject curves
                            m = subj.mean(0)
                            colr = ccol.get(c, "0.5" if npulse.get(c) == 0 else "tab:red")
                            ax.plot(m.index, m.values, color=colr, ls="--" if npulse.get(c, 1) != 1 else "-", lw=1.1,
                                    label=c)
                            n_s = subj.notna().sum(0)
                            if (n_s > 1).any():           # +- SEM over subjects
                                half = (subj.std(0, ddof=1) / np.sqrt(n_s)).where(n_s > 1)
                                ax.fill_between(m.index, m - half, m + half, color=colr, alpha=0.15, lw=0)
                        ax.axhline(0, color="k", lw=0.4), ax.axvline(0, color="k", lw=0.4)
                        if i == 0:
                            ax.set_title(_roi_label(t), fontsize=10)
                        if j == 0:
                            ax.set_ylabel(f"{lev}\n% signal change", fontsize=9)
                        if i == len(levs) - 1:
                            ax.set_xlabel("time (s)", fontsize=8)
                        ax.tick_params(labelsize=7)
                h, lb = axes[0, 0].get_legend_handles_labels()
                fig.legend(h, lb, loc="upper center", ncol=len(lb), fontsize=8, frameon=False, bbox_to_anchor=(0.5, 0.995))
                fig.suptitle(f"group (n={n_sub}) {task} {grid.get('title', grid['name'])}: modeled responses by {label}, "
                             f"{STREAM_STYLE[stream]['label']}"
                             + ("; shaded: +- SEM over subjects" if n_sub > 1 else ""), fontsize=11, y=1.03)
                fig.tight_layout(rect=(0, 0, 1, 0.96))
                fig.savefig(f"{pre}_stream-{stream}_responses_by-{label}.png", dpi=110, bbox_inches="tight")
                plt.close(fig)
            # (2) CTS-model fits per dose, on a log and on a linear duration axis
            for lg in (True, False):
                fig, axes = plt.subplots(nr, 3, figsize=(15, 3.6 * nr), squeeze=False)
                for ax, t in zip(axes.flat, tg):
                    ms = mt[(mt.target == t) & (mt.stream == stream) & (mt.aggregation == agg)
                            & mt.condition.isin(conds_fit + null)]
                    ms = ms[ms[label].notna()] if label else ms.assign(level="all")
                    for lev in levels:
                        gm = _subject_means(ms[ms[lab] == lev], measure, ["condition"]).set_index("condition")
                        if not all(c in gm.index for c in conds_fit):
                            continue
                        for c in null:
                            if c not in gm.index and stream.startswith("glmsingle"):
                                gm.loc[c, ["mean", "sem"]] = [0.0, 0.0]
                        nulls = [c for c in null if c in gm.index]
                        params, S = zhou_bank(_cts_sets(nulls, sets), zcfg)
                        f = fit_zhou_grid(gm.loc[nulls + conds_fit, "mean"].to_numpy(float)[:, None], params, S)
                        ax.errorbar([1000 * dur[c] for c in single], gm.loc[single, "mean"], yerr=gm.loc[single, "sem"],
                                    color=colors[lev], ls="none", marker="o", ms=3.5, capsize=2)
                        for c in nulls:
                            ax.errorbar(1000 * (x0 if lg else 0.0), gm.loc[c, "mean"], yerr=gm.loc[c, "sem"], color=colors[lev], ls="none",
                                        marker="o", ms=3.5, capsize=2)
                        if isi:
                            ax.errorbar(1000 * dur[isi] * 1.04, gm.loc[isi, "mean"], yerr=gm.loc[isi, "sem"],
                                        color=colors[lev], ls="none", marker="o", mfc="white", ms=4, capsize=2)
                        if np.isfinite(f["tau"][0]):
                            tau, sg, nn, gg = f["tau"][0] / 1000, f["sigma"][0], f["n"][0], f["g"][0]
                            ax.plot(1000 * (dd if lg else dd_lin), gg * zhou_predict(curve_sets if lg else curve_sets_lin, tau, sg, nn, zcfg),
                                    color=colors[lev], lw=1.3,
                                    label=f"{lev}: tau {1000 * tau:.0f} ms, sigma {sg:.2g}, R2 {f['r2'][0]:.2f}")
                            if isi:
                                ax.plot(1000 * dur[isi] * 1.04, gg * zhou_predict([sets[-1]], tau, sg, nn, zcfg)[0],
                                        marker="x", color=colors[lev], ms=6, ls="none")
                            if nulls:
                                ax.plot(1000 * (x0 if lg else 0.0), 0.0, marker="x", color=colors[lev], ms=6, ls="none")
                    if lg:
                        ax.set_xscale("log")
                        ax.set_xticks([1000 * v for v in ([x0] if null else []) + ticks],
                                      (["0"] if null else []) + [f"{1000 * v:.0f}" for v in ticks])
                        ax.minorticks_off()
                    else:
                        ax.set_xlim(-15, 1000 * max(ticks) * 1.08)
                        ax.set_ylim(bottom=min(0, ax.get_ylim()[0]))
                    ax.set_title(_roi_label(t), fontsize=10)
                    ax.legend(fontsize=6, frameon=False)
                for ax in axes.flat[len(tg):]:
                    ax.axis("off")
                for ax in axes[-1]:
                    ax.set_xlabel("duration (ms)")
                for ax in axes[:, 0]:
                    ax.set_ylabel(METRIC_LABELS.get(measure, measure))
                fig.suptitle(f"group (n={n_sub}) {task} {grid.get('title', grid['name'])}: CTS model (Zhou et al. 2018), "
                             f"{STREAM_STYLE[stream]['label']}; measure {measure}"
                             + (f"; open: {isi}, x: model" if isi else "") + ("" if lg else "; linear duration axis"), fontsize=11)
                fig.tight_layout()
                fig.savefig(f"{pre}_stream-{stream}_ctsmodel{'' if lg else '_linear'}.png", dpi=110)
                plt.close(fig)
        # (3) parameters across ROIs by dose, rows = methods
        z = zt[(zt.target.isin(tg)) & (zt.measure == measure) & (zt.aggregation == agg)] if len(zt) else zt
        p = pl[(pl.target.isin(tg)) & (pl.aggregation == agg)] if len(pl) else pl
        if "measure" in p:
            p = p[p.measure == measure]
        cols = [("power law n", p, "n", False), ("CTS tau (ms)", z, "tau_ms", True), ("CTS sigma", z, "sigma", True),
                ("CTS fit R2", z, "fit_r2", False)]
        fig, axes = plt.subplots(len(streams), len(cols), figsize=(4.2 * len(cols), 2.9 * len(streams)), squeeze=False)
        xr = np.arange(len(tg))
        for i, stream in enumerate(streams):
            for j, (ttl, df, col, logy) in enumerate(cols):
                ax = axes[i, j]
                if df is None or not len(df):
                    ax.axis("off")
                    continue
                dfs = df[df.stream == stream]
                for k, lev in enumerate(levels):
                    v = dfs[dfs[lab] == lev].groupby(["target", "sub"])[col].mean()
                    if logy:
                        v = np.log10(v)
                    g = v.groupby("target").agg(["mean", "std", "count"]).reindex(tg)
                    off = (k - (len(levels) - 1) / 2) * 0.12
                    yv, ye = g["mean"], g["std"] / np.sqrt(g["count"])
                    if logy:
                        yv, ye = 10 ** yv, None
                    ax.errorbar(xr + off, yv, yerr=ye, color=colors[lev], marker="o", ms=4, lw=1, capsize=2,
                                label=str(lev))
                if logy:
                    ax.set_yscale("log")
                ax.set_xticks(xr, [_roi_label(t) for t in tg], fontsize=8)
                if i == 0:
                    ax.set_title(ttl, fontsize=10)
                if j == 0:
                    ax.set_ylabel(STREAM_STYLE[stream]["label"], fontsize=9)
        axes[0, 0].legend(fontsize=7, frameon=False)
        fig.suptitle(f"group (n={n_sub}) {task} {grid.get('title', grid['name'])}: duration-curve parameters across ROIs "
                     f"(measure {measure}; mean +- SEM over subjects; tau, sigma: geometric mean)", fontsize=11)
        fig.tight_layout()
        fig.savefig(f"{pre}_parameters.png", dpi=110)
        plt.close(fig)
    log.info("ROI grid figures (%d grids) -> %s", len(settings["roi_grids"]), fig_dir)


# ---------------------------------------------------------------------------
# Sub-additivity ratio: R(d) / (2 R(d/2)), averaged over all duration pairs
# ---------------------------------------------------------------------------
def _duration_pairs(settings: dict) -> list[tuple[str, str]]:
    """(condition d, condition d/2) for all single-pulse conditions whose half duration is also tested."""
    dur, npulse = _durations(settings)
    single = sorted([c for c in dur if npulse[c] == 1], key=dur.get)
    return [(c, h) for c in single for h in single if abs(dur[c] - 2 * dur[h]) < 1e-3 * max(dur[c], 1e-6)]


def subadditivity_table(mt: pd.DataFrame, settings: dict, label: str | None) -> pd.DataFrame:
    """Per target x stream x aggregation x subject x dose x measure: ratio_<d>_<d/2> = R(d) / (2 R(d/2)) for every
    duration pair and their mean (``subadditivity``; 1 = linear summation, < 1 sub-additive). Sessions of the same
    dose are averaged within subject first. Pairs with R(d/2) <= ``group.subadditivity_min_frac`` (default 0.1) x
    the largest amplitude of that curve are left out (a near-zero denominator makes the ratio explode)."""
    pairs = _duration_pairs(settings)
    if not pairs:
        return pd.DataFrame()
    min_frac = float((settings.get("group") or {}).get("subadditivity_min_frac", 0.1))
    conds = sorted({c for p in pairs for c in p})
    m = mt[(mt.aggregation != "voxel") & mt.condition.isin(conds)].copy()
    measures = [x for x in duration_measures(settings)[1] if x in m]
    if not measures or m.empty:
        return pd.DataFrame()
    lab = label or "_level"
    if not label:
        m[lab] = "all"
    m = m[m[lab].notna()]
    g = m.groupby(["target", "stream", "aggregation", "sub", lab, "condition"], as_index=False)[measures].mean()
    rows = []
    for (target, stream, agg, sub, lev), d in g.groupby(["target", "stream", "aggregation", "sub", lab]):
        for measure in measures:
            a = d.set_index("condition")[measure]
            row = {"target": target, "stream": stream, "aggregation": agg, "sub": sub, lab: lev, "measure": measure}
            vals = []
            amax = float(np.nanmax(a.values)) if len(a) else np.nan
            for c, h in pairs:
                ok = c in a.index and h in a.index and a[h] > min_frac * amax     # near-zero R(d/2): ratio unstable
                r = float(a[c] / (2 * a[h])) if ok else np.nan
                row[f"ratio_{c}_{h}"] = r
                vals.append(r)
            row["subadditivity"] = float(np.nanmean(vals)) if np.isfinite(vals).any() else np.nan
            row["n_pairs"] = int(np.isfinite(vals).sum())
            rows.append(row)
    out = pd.DataFrame(rows)
    return out.rename(columns={"_level": "level"}) if not label else out


def plot_subadditivity(sat: pd.DataFrame, settings: dict, cfg: dict | None, fig_dir, n_sub: int) -> None:
    """Per roi_grid and measure in ``group.subadditivity_measures`` (default: group.duration_metric), for the methods
    in ``group.subadditivity_streams`` (default two-stage FIR-HRF, FIR):

    - ``…_subadditivity.png``: mean ratio over the duration pairs per ROI by dose (one panel per method);
    - ``…_subadditivity_pairs.png``: the ratio of every duration pair (rows) per ROI by dose, methods as columns.
    Mean +- SEM over subjects; ``*``: paired t vs the reference dose, p < 0.05 uncorrected (needs > 2 subjects)."""
    from scipy import stats

    plt = _plt()
    task = settings["data"]["task"]
    g_cfg = settings.get("group") or {}
    measure = duration_measures(settings)[0]
    dur, _ = _durations(settings)
    pairs = _duration_pairs(settings)
    label = cfg["label"] if cfg else None
    lab = label or "level"
    levels = cfg["order"] if cfg else ["all"]
    colors = _condition_colors(levels)
    ref = cfg["reference"] if cfg else None
    mf = float(g_cfg.get("subadditivity_min_frac", 0.1))
    want = g_cfg.get("subadditivity_streams", ["twostage_fir", "fir"])
    measures = [m for m in (g_cfg.get("subadditivity_measures") or [measure]) if m in set(sat.measure)]

    def panel(ax, ss, tg, col):
        xr = np.arange(len(tg))
        for k, lev in enumerate(levels):
            v = ss[ss[lab] == lev].groupby(["target", "sub"])[col].mean()
            g = v.groupby("target").agg(["mean", "std", "count"]).reindex(tg)
            off = (k - (len(levels) - 1) / 2) * 0.12
            ax.errorbar(xr + off, g["mean"], yerr=g["std"] / np.sqrt(g["count"]), color=colors[lev], marker="o",
                        ms=4, lw=1, capsize=2, label=str(lev))
        if ref:
            for j, t in enumerate(tg):
                w = ss[ss.target == t].pivot_table(index="sub", columns=lab, values=col)
                for lev in [lv for lv in levels if lv != ref and lv in w and ref in w]:
                    pr = w[[lev, ref]].dropna()
                    if len(pr) > 2 and stats.ttest_rel(pr[lev], pr[ref]).pvalue < 0.05:
                        ax.annotate("*", (j, 1.0), xycoords=("data", "axes fraction"), ha="center", va="top",
                                    color=colors[lev], fontsize=12)
        ax.axhline(1, color="k", lw=0.6, ls="--")
        ax.set_xticks(xr, [_roi_label(t) for t in tg], fontsize=8)

    for grid, measure in [(g_, m_) for g_ in settings.get("roi_grids") or [] for m_ in measures]:
        st = sat[sat.target.isin(grid["targets"]) & (sat.measure == measure) & (sat.aggregation == "average_before")]
        tg = [t for t in grid["targets"] if t in set(st.target)]
        streams = [s for s in want if s in set(st.stream)]
        if not tg or not streams:
            continue
        head = (f"group (n={n_sub}) {task} {grid.get('title', grid['name'])}: sub-additivity R(d) / (2 R(d/2)), "
                f"1 = linear\nmeasure {measure}; pairs with R(d/2) < {mf:g} x max left out; mean +- SEM over subjects"
                + (f"; *: p < 0.05 paired t vs {ref}, uncorrected" if ref else ""))
        # mean over pairs
        fig, axes = plt.subplots(1, len(streams), figsize=(6.5 * len(streams), 3.4), squeeze=False, sharey=True)
        for ax, stream in zip(axes[0], streams):
            panel(ax, st[st.stream == stream], tg, "subadditivity")
            ax.set_title(f"{STREAM_STYLE[stream]['label']}: mean over duration pairs", fontsize=10)
        axes[0, 0].set_ylabel("R(d) / 2R(d/2)")
        axes[0, 0].legend(fontsize=7, frameon=False)
        fig.suptitle(head, fontsize=10)
        fig.tight_layout()
        fig.savefig(fig_dir / f"group_task-{task}_grid-{grid['name']}_measure-{measure}_subadditivity.png", dpi=110)
        plt.close(fig)
        # every pair: rows = pairs, columns = methods
        fig, axes = plt.subplots(len(pairs), len(streams), figsize=(6.5 * len(streams), 2.5 * len(pairs)),
                                 squeeze=False, sharey="row")
        for i, (c, h) in enumerate(pairs):
            for j, stream in enumerate(streams):
                ax = axes[i, j]
                panel(ax, st[st.stream == stream], tg, f"ratio_{c}_{h}")
                if i == 0:
                    ax.set_title(STREAM_STYLE[stream]["label"], fontsize=11)
                if j == 0:
                    ax.set_ylabel(f"{1000 * dur[c]:.0f} / 2 x {1000 * dur[h]:.0f} ms", fontsize=9)
        axes[0, 0].legend(fontsize=7, frameon=False)
        fig.suptitle(head.replace("sub-additivity", "sub-additivity per duration pair"), fontsize=10)
        fig.tight_layout()
        fig.savefig(fig_dir / f"group_task-{task}_grid-{grid['name']}_measure-{measure}_subadditivity_pairs.png", dpi=110)
        plt.close(fig)


# ---------------------------------------------------------------------------
# Response relative to the longest single pulse: 100 x R(d) / R(longest)
# ---------------------------------------------------------------------------
def _relative_reference(settings: dict) -> str | None:
    dur, npulse = _durations(settings)
    single = [c for c in dur if npulse[c] == 1]
    return (settings.get("group") or {}).get("relative_reference") or (max(single, key=dur.get) if single else None)


def relative_table(mt: pd.DataFrame, settings: dict, label: str | None) -> pd.DataFrame:
    """Per target x stream x aggregation x subject x dose x measure x condition: ``pct_of_ref`` = 100 x R(condition)
    / R(reference) (``group.relative_reference``, default the longest single pulse, dur_64). Sessions of the same dose
    are averaged within subject first; left out where R(reference) <= 0."""
    ref = _relative_reference(settings)
    dur, npulse = _durations(settings)
    if ref is None:
        return pd.DataFrame()
    conds = [c for c in dur]
    m = mt[(mt.aggregation != "voxel") & mt.condition.isin(conds)].copy()
    measures = [x for x in duration_measures(settings)[1] if x in m]
    if not measures or m.empty:
        return pd.DataFrame()
    lab = label or "_level"
    if not label:
        m[lab] = "all"
    m = m[m[lab].notna()]
    g = m.groupby(["target", "stream", "aggregation", "sub", lab, "condition"], as_index=False)[measures].mean()
    rows = []
    for (target, stream, agg, sub, lev), d in g.groupby(["target", "stream", "aggregation", "sub", lab]):
        a = d.set_index("condition")
        if ref not in a.index:
            continue
        for measure in measures:
            r0 = a.loc[ref, measure]
            if not (np.isfinite(r0) and r0 > 0):
                continue
            for c in a.index:
                rows.append({"target": target, "stream": stream, "aggregation": agg, "sub": sub, lab: lev,
                             "measure": measure, "condition": c, "duration_s": dur.get(c, np.nan),
                             "n_pulses": npulse.get(c, np.nan), "pct_of_ref": 100 * a.loc[c, measure] / r0,
                             "reference": ref})
    out = pd.DataFrame(rows)
    return out.rename(columns={"_level": "level"}) if not label else out


def plot_relative(rel: pd.DataFrame, settings: dict, cfg: dict | None, fig_dir, n_sub: int) -> None:
    """Per roi_grid and measure (group.subadditivity_measures): % of the reference response per condition by dose;
    rows = methods (group.subadditivity_streams), columns = ROIs + all ROIs (each subject's mean over the grid's ROIs).
    Mean +- SEM over subjects; dashed: linear summation (100 x d / d_ref)."""
    plt = _plt()
    task = settings["data"]["task"]
    g_cfg = settings.get("group") or {}
    ref = _relative_reference(settings)
    dur, npulse = _durations(settings)
    single = sorted([c for c in dur if npulse[c] == 1], key=dur.get)
    null = _null_conditions(settings)
    multi = [c for c in dur if npulse[c] > 1]
    label = cfg["label"] if cfg else None
    lab = label or "level"
    levels = cfg["order"] if cfg else ["all"]
    colors = _condition_colors(levels)
    want = g_cfg.get("subadditivity_streams", ["twostage_fir", "fir"])
    measures = [m for m in (g_cfg.get("subadditivity_measures") or [duration_measures(settings)[0]])
                if m in set(rel.measure)]
    ticks = [dur[c] for c in single]
    x0 = min(ticks) / 2.5
    xpos = {c: dur[c] for c in single} | {c: x0 for c in null} | {c: dur[c] * 1.06 for c in multi}
    for grid, measure in [(g_, m_) for g_ in settings.get("roi_grids") or [] for m_ in measures]:
        r = rel[rel.target.isin(grid["targets"]) & (rel.measure == measure) & (rel.aggregation == "average_before")]
        tg = [t for t in grid["targets"] if t in set(r.target)]
        streams = [s for s in want if s in set(r.stream)]
        if not tg or not streams:
            continue
        cols = tg + ["__all__"]
        fig, axes = plt.subplots(len(streams), len(cols), figsize=(2.5 * len(cols), 2.8 * len(streams)), squeeze=False,
                                 sharey=True)
        for i, stream in enumerate(streams):
            rs = r[r.stream == stream]
            for j, t in enumerate(cols):
                ax = axes[i, j]
                if t == "__all__":      # per subject: mean over the grid's ROIs first
                    d = rs.groupby(["sub", lab, "condition"], as_index=False)["pct_of_ref"].mean()
                else:
                    d = rs[rs.target == t]
                for k, lev in enumerate(levels):
                    v = d[d[lab] == lev].groupby(["condition", "sub"])["pct_of_ref"].mean()
                    g = v.groupby("condition").agg(["mean", "std", "count"])
                    for grp, style in (([c for c in null + single if c in g.index], dict(ls="-")),
                                       ([c for c in multi if c in g.index], dict(ls="none", mfc="white"))):
                        if not grp:
                            continue
                        ax.errorbar([1000 * xpos[c] for c in grp], g.loc[grp, "mean"],
                                    yerr=g.loc[grp, "std"] / np.sqrt(g.loc[grp, "count"]), color=colors[lev],
                                    marker="o", ms=3, lw=1, capsize=2, label=str(lev) if style["ls"] == "-" else None,
                                    **style)
                ax.plot([1000 * c for c in ticks], [100 * c / dur[ref] for c in ticks], color="0.5", ls="--", lw=0.8)
                ax.axhline(100, color="k", lw=0.4)
                ax.set_xscale("log")
                ax.set_xticks([1000 * v for v in ([x0] if null else []) + ticks],
                              (["0"] if null else []) + [f"{1000 * v:.0f}" for v in ticks], fontsize=6)
                ax.minorticks_off()
                ax.set_ylim(-10, 140)
                ax.tick_params(labelsize=7)
                if i == 0:
                    ax.set_title("all ROIs" if t == "__all__" else _roi_label(t), fontsize=10,
                                 fontweight="bold" if t == "__all__" else None)
                if j == 0:
                    ax.set_ylabel(f"{STREAM_STYLE[stream]['label']}\n% of {ref}", fontsize=8)
                if i == len(streams) - 1:
                    ax.set_xlabel("duration (ms)", fontsize=8)
        axes[0, 0].legend(fontsize=6, frameon=False)
        fig.suptitle(f"group (n={n_sub}) {task} {grid.get('title', grid['name'])}: response as % of {ref} ({measure}; "
                     f"mean +- SEM over subjects; open: {', '.join(multi)}; dashed: linear summation)", fontsize=10)
        fig.tight_layout()
        fig.savefig(fig_dir / f"group_task-{task}_grid-{grid['name']}_measure-{measure}_relative.png", dpi=110)
        plt.close(fig)


# ---------------------------------------------------------------------------
# HRF task in the ROI grids (stream hrftask_fir: HRF-task FIR over exactly the target's voxels, per session)
# ---------------------------------------------------------------------------
def plot_roi_hrf(tc: pd.DataFrame, mt: pd.DataFrame, settings: dict, cfg: dict | None, fig_dir, n_sub: int,
                 stream: str = "hrftask_fir", condition: str | None = None) -> None:
    """Per roi_grid: ``…_hrf_by-<dose>.png`` (one panel per ROI, doses overlaid; group-mean HRF-task response with
    +- SEM over subjects) and ``…_hrf_metrics.png`` (peak, time to peak, FWHM, undershoot by
    dose; mean +- SEM, subjects grey, paired t vs the reference dose). The voxels are those of the CTS targets; when
    those were selected on HRF-task cvR2, the HRF amplitude is mildly circular (shapes and dose differences much less).

    ``stream``: hrftask_fir (CTS group step: HRF task over the CTS targets' voxels) or a stream of the HRF task's own
    region fits (``fir`` / ``glmsingle``, HRF group step; file names then carry ``_stream-<stream>``). The aggregation
    (average_before / average_after) is that of each target."""
    from scipy import stats

    plt = _plt()
    task = settings["data"]["task"]
    d0 = tc[(tc.stream == stream) & (tc.fold == "all") & tc.aggregation.isin(["average_before", "average_after"])]
    m0 = mt[(mt.stream == stream) & mt.aggregation.isin(["average_before", "average_after"])]
    if condition is not None:
        d0, m0 = d0[d0.condition == condition], m0[m0.condition == condition]
    tag = "" if stream == "hrftask_fir" else f"_stream-{stream}"
    what = "HRF task (FIR)" if stream == "hrftask_fir" else f"HRF task ({STREAM_STYLE.get(stream, {}).get('label', stream)})"
    if d0.empty:
        return
    label = cfg["label"] if cfg else None
    lab = label or "level"
    if not label:
        d0, m0 = d0.assign(level="all"), m0.assign(level="all")
    levels = [lv for lv in (cfg["order"] if cfg else ["all"]) if lv in set(d0[lab].dropna())]
    ref = cfg["reference"] if cfg else None
    colors = _condition_colors(levels)

    def curves(d):
        subj = d.groupby(["sub", "time"])["value"].mean().unstack("time")
        mu, n = subj.mean(0), subj.notna().sum(0)
        half = (subj.std(0, ddof=1) / np.sqrt(n)).where(n > 1)          # +- SEM over subjects
        return mu, half

    for grid in settings["roi_grids"]:
        tg = [t for t in grid["targets"] if t in set(d0.target)]
        if not tg:
            continue
        pre = fig_dir / f"group_task-{task}_grid-{grid['name']}"
        # responses: one panel per region, doses overlaid (+- SEM over subjects)
        nr = int(np.ceil(len(tg) / 3))
        fig, axes = plt.subplots(nr, 3, figsize=(13, 3.4 * nr), squeeze=False, sharex=True)
        for ax, t in zip(axes.flat, tg):
            dt_ = d0[d0.target == t]
            for lev in levels:
                dl = dt_[dt_[lab] == lev]
                if dl.empty:
                    continue
                mu, half = curves(dl)
                ax.plot(mu.index, mu.values, color=colors[lev], lw=1.6, label=str(lev))
                ax.fill_between(mu.index, mu - half, mu + half, color=colors[lev], alpha=0.2, lw=0)
            ax.axhline(0, color="k", lw=0.4), ax.axvline(0, color="k", lw=0.4)
            nv = m0[m0.target == t]["n_voxels"].median()
            ax.set_title(f"{_roi_label(t)} (median {nv:.0f} voxels over subjects)", fontsize=10)
        for ax in axes.flat[len(tg):]:
            ax.axis("off")
        for ax in axes[-1]:
            ax.set_xlabel("time from onset (s)")
        for ax in axes[:, 0]:
            ax.set_ylabel("% signal change")
        axes.flat[0].legend(fontsize=8, frameon=False)
        fig.suptitle(f"group (n={n_sub}) {what}, {grid.get('title', grid['name'])}: response by {lab}"
                     + ("; shaded: +- SEM over subjects" if n_sub > 1 else ""), fontsize=11)
        fig.tight_layout()
        fig.savefig(f"{pre}{tag}_hrf_by-{lab}.png", dpi=110)
        plt.close(fig)
        # metrics by dose
        mets = [("peak", "peak (% signal change)"), ("time_to_peak", "time to peak (s)"), ("fwhm", "FWHM (s)"),
                ("undershoot", "undershoot (% signal change)")]
        fig, axes = plt.subplots(len(mets), len(tg), figsize=(2.3 * len(tg), 2.2 * len(mets)), squeeze=False,
                                 sharey="row")
        x = {lv: k for k, lv in enumerate(levels)}
        for j, t in enumerate(tg):
            mt_ = m0[m0.target == t]
            for i, (col, ttl) in enumerate(mets):
                ax = axes[i, j]
                w = mt_.pivot_table(index="sub", columns=lab, values=col).reindex(columns=levels)
                for _, row in w.iterrows():
                    ax.plot(range(len(levels)), row.values, color="0.75", lw=0.8, marker="o", ms=2.5, zorder=1)
                for lv in levels:
                    v = w[lv].dropna()
                    if not len(v):
                        continue
                    ax.errorbar(x[lv], v.mean(), yerr=v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else None,
                                color=colors[lv], marker="s", ms=6, capsize=3, lw=1.5, zorder=3)
                    if ref and lv != ref and ref in w:
                        pr = w[[lv, ref]].dropna()
                        if len(pr) > 2:
                            ax.annotate(f"p={stats.ttest_rel(pr[lv], pr[ref]).pvalue:.2g}", (x[lv], 1.0),
                                        xycoords=("data", "axes fraction"), ha="center", va="top", fontsize=6)
                ax.set_xticks(range(len(levels)), levels, fontsize=7)
                ax.set_xlim(-0.5, len(levels) - 0.5)
                ax.tick_params(labelsize=7)
                if i == 0:
                    ax.set_title(_roi_label(t), fontsize=10)
                if j == 0:
                    ax.set_ylabel(ttl, fontsize=8)
        fig.suptitle(f"group (n={n_sub}) {what}, {grid.get('title', grid['name'])}: HRF metrics by {lab} "
                     f"(mean +- SEM; grey = subjects" + (f"; p: paired t vs {ref}, uncorrected)" if ref else ")"),
                     fontsize=11)
        fig.tight_layout()
        fig.savefig(f"{pre}{tag}_hrf_metrics.png", dpi=110)
        plt.close(fig)


# ---------------------------------------------------------------------------
# HRF task: double-gamma fits of the region FIR curves (as in the two-stage model) + per-subject figures
# ---------------------------------------------------------------------------
def _dg_fit(times: np.ndarray, y: np.ndarray, stimdur: float, dt: float):
    """Best double gamma (grid of twostage.gamma_bank, convolved with the stimulus) for one FIR curve; amplitude and
    offset by least squares on t >= 0. Returns (index, r2, scale, offset, predicted curve on a fine grid, fine t)."""
    from .twostage import fit_fir_shapes, gamma_bank, pulse_response

    idx, r2 = fit_fir_shapes(times, y[:, None], dt, stimdur)
    _, bank = gamma_bank(dt)
    pred = pulse_response(bank[idx[0]], [[0.0, stimdur]], dt)
    tf = np.arange(len(pred)) * dt
    use = times >= 0
    p = np.interp(times[use], tf, pred)
    X = np.column_stack([p, np.ones_like(p)])
    (a, b), *_ = np.linalg.lstsq(X, y[use], rcond=None)
    return int(idx[0]), float(r2[0]), float(a), float(b), a * pred + b, tf


def hrf_fit_table(tc: pd.DataFrame, settings: dict, label: str | None, condition: str) -> pd.DataFrame:
    """Per subject x session x roi_grids target (stream fir, HRF task): double-gamma fit to the region FIR curve
    (twostage grid: delay 3-9 s, dispersion, undershoot ratio; amplitude free), its R2 (correlation^2 on t >= 0), and the
    time to peak of the fitted impulse HRF."""
    from .twostage import gamma_bank

    dt = float(settings["twostage"].get("dt", 0.05))
    stimdur = float(settings["data"]["stimdur"])
    params, bank = gamma_bank(dt)
    tnames = {t for g in settings.get("roi_grids") or [] for t in g["targets"]}
    d = tc[(tc.stream == "fir") & (tc.fold == "all") & (tc.condition == condition) & tc.target.isin(tnames)]
    rows = []
    for (sub, ses, target), g in d.groupby(["sub", "ses", "target"]):
        g = g.sort_values("time")
        times, y = g.time.to_numpy(float), g.value.to_numpy(float)
        if not np.isfinite(y).all():
            continue
        i, r2, a, b, _, _ = _dg_fit(times, y, stimdur, dt)
        rows.append({"sub": sub, "ses": ses, "target": target, label or "level": g[label].iloc[0] if label else "all",
                     "delay": params[i, 0], "dispersion": params[i, 1], "undershoot_ratio": params[i, 2],
                     "impulse_ttp": float(np.argmax(bank[i]) * dt), "fit_r2": r2, "scale": a, "offset": b})
    return pd.DataFrame(rows)


def plot_hrf_fit_params(fits: pd.DataFrame, settings: dict, cfg: dict | None, fig_dir, n_sub: int) -> None:
    """Per roi_grid: double-gamma parameters by dose (rows) x ROIs (columns), like the HRF metrics figure."""
    from scipy import stats

    plt = _plt()
    task = settings["data"]["task"]
    label = cfg["label"] if cfg else None
    lab = label or "level"
    levels = [lv for lv in (cfg["order"] if cfg else ["all"]) if lv in set(fits[lab])]
    ref = cfg["reference"] if cfg else None
    colors = _condition_colors(levels)
    rows_ = [("impulse_ttp", "impulse-HRF time to peak (s)"), ("delay", "delay parameter (s)"),
             ("dispersion", "dispersion"), ("undershoot_ratio", "undershoot ratio"), ("fit_r2", "fit R2")]
    x = {lv: k for k, lv in enumerate(levels)}
    for grid in settings.get("roi_grids") or []:
        tg = [t for t in grid["targets"] if t in set(fits.target)]
        if not tg:
            continue
        fig, axes = plt.subplots(len(rows_), len(tg), figsize=(2.3 * len(tg), 2.1 * len(rows_)), squeeze=False,
                                 sharey="row")
        for j, t in enumerate(tg):
            ft = fits[fits.target == t]
            for i, (col, ttl) in enumerate(rows_):
                ax = axes[i, j]
                w = ft.pivot_table(index="sub", columns=lab, values=col).reindex(columns=levels)
                for _, row in w.iterrows():
                    ax.plot(range(len(levels)), row.values, color="0.75", lw=0.8, marker="o", ms=2.5, zorder=1)
                for lv in levels:
                    v = w[lv].dropna()
                    if not len(v):
                        continue
                    ax.errorbar(x[lv], v.mean(), yerr=v.std(ddof=1) / np.sqrt(len(v)) if len(v) > 1 else None,
                                color=colors[lv], marker="s", ms=6, capsize=3, lw=1.5, zorder=3)
                    if ref and lv != ref and ref in w:
                        pr = w[[lv, ref]].dropna()
                        if len(pr) > 2:
                            ax.annotate(f"p={stats.ttest_rel(pr[lv], pr[ref]).pvalue:.2g}", (x[lv], 1.0),
                                        xycoords=("data", "axes fraction"), ha="center", va="top", fontsize=6)
                ax.set_xticks(range(len(levels)), levels, fontsize=7)
                ax.set_xlim(-0.5, len(levels) - 0.5)
                ax.tick_params(labelsize=7)
                if i == 0:
                    ax.set_title(_roi_label(t), fontsize=10)
                if j == 0:
                    ax.set_ylabel(ttl, fontsize=8)
        fig.suptitle(f"group (n={n_sub}) HRF task, {grid.get('title', grid['name'])}: double-gamma fit to the region FIR "
                     f"(two-stage grid; mean +- SEM; grey = subjects" + (f"; p: paired t vs {ref}, uncorrected)" if ref
                                                                        else ")"), fontsize=11)
        fig.tight_layout()
        fig.savefig(fig_dir / f"group_task-{task}_grid-{grid['name']}_hrf_doublegamma_params.png", dpi=110)
        plt.close(fig)


def plot_subject_hrf(tc: pd.DataFrame, fits: pd.DataFrame, settings: dict, cfg: dict | None, condition: str) -> None:
    """Per subject and roi_grid: 3 x 3 (one panel per ROI, doses overlaid) FIR estimates (points) with
    (a) the cubic spline the HRF measures are read from (``…_spline.png``) and (b) the fitted double gamma
    (``…_doublegamma.png``). Sessions of the same dose are averaged (curves and fits per session, then averaged)."""
    from scipy.interpolate import CubicSpline

    plt = _plt()
    task = settings["data"]["task"]
    dt = float(settings["twostage"].get("dt", 0.05))
    stimdur = float(settings["data"]["stimdur"])
    label = cfg["label"] if cfg else None
    lab = label or "level"
    d = tc[(tc.stream == "fir") & (tc.fold == "all") & (tc.condition == condition)]
    if not label:
        d = d.assign(level="all")
    levels = [lv for lv in (cfg["order"] if cfg else ["all"]) if lv in set(d[lab].dropna())]
    colors = _condition_colors(levels)
    for sub in sorted(d["sub"].unique()):
        ds = d[d["sub"] == sub]
        fdir = out_dir(settings, "figures", sub) / f"{sub}_hrf"
        fdir.mkdir(parents=True, exist_ok=True)
        for grid in settings.get("roi_grids") or []:
            tg = [t for t in grid["targets"] if t in set(ds.target)]
            if not tg:
                continue
            nr = int(np.ceil(len(tg) / 3))
            for kind in ("spline", "doublegamma"):
                fig, axes = plt.subplots(nr, 3, figsize=(13, 3.4 * nr), squeeze=False, sharex=True)
                for ax, t in zip(axes.flat, tg):
                    for lev in levels:
                        dl = ds[(ds.target == t) & (ds[lab] == lev)]
                        if dl.empty:
                            continue
                        curves, fines = [], []
                        for _, g in dl.groupby("ses"):
                            g = g.sort_values("time")
                            tt, y = g.time.to_numpy(float), g.value.to_numpy(float)
                            curves.append(y)
                            if kind == "spline":
                                tf = np.arange(tt[0], tt[-1] + 1e-9, 0.1)
                                fines.append((tf, CubicSpline(tt, y)(tf)))
                            else:
                                _, r2, _, _, pred, tf = _dg_fit(tt, y, stimdur, dt)
                                keep = tf <= tt[-1]
                                fines.append((tf[keep], pred[keep]))
                        y_m = np.mean(curves, 0)
                        ax.plot(tt, y_m, "o", color=colors[lev], ms=3.5)
                        tf0 = fines[0][0]
                        yf = np.mean([np.interp(tf0, a, b) for a, b in fines], 0)
                        lbl = str(lev)
                        if kind == "doublegamma":
                            fr = fits[(fits["sub"] == sub) & (fits.target == t) & (fits[lab] == lev)]
                            if len(fr):
                                lbl += (f": ttp {fr.impulse_ttp.mean():.2f} s, disp {fr.dispersion.mean():.1f}, "
                                        f"u {fr.undershoot_ratio.mean():.2f}, R2 {fr.fit_r2.mean():.2f}")
                        ax.plot(tf0, yf, color=colors[lev], lw=1.4, ls="-" if kind == "spline" else "--", label=lbl)
                    ax.axhline(0, color="k", lw=0.4), ax.axvline(0, color="k", lw=0.4)
                    ax.set_title(_roi_label(t), fontsize=10)
                    ax.legend(fontsize=6 if kind == "doublegamma" else 7, frameon=False)
                for ax in axes.flat[len(tg):]:
                    ax.axis("off")
                for ax in axes[-1]:
                    ax.set_xlabel("time from onset (s)")
                for ax in axes[:, 0]:
                    ax.set_ylabel("% signal change")
                what = ("cubic spline (HRF measures are read from it)" if kind == "spline"
                        else f"double gamma fitted to t >= 0\n(stimulus {stimdur} s; ttp = impulse-HRF time to peak, "
                             f"disp = dispersion, u = undershoot ratio; amplitude and offset free)")
                fig.suptitle(f"{sub} HRF task (FIR), {grid.get('title', grid['name'])}: FIR estimates (points) and {what}",
                             fontsize=11)
                fig.tight_layout()
                fig.savefig(fdir / f"{sub}_task-{task}_grid-{grid['name']}_hrf_{kind}.png", dpi=110)
                plt.close(fig)


def plot_group_hrf_fits(tc: pd.DataFrame, settings: dict, cfg: dict | None, fig_dir, n_sub: int, condition: str) -> None:
    """Per roi_grid: 3 x 3 (one panel per ROI, doses overlaid) group-mean FIR estimates (points; each subject's sessions
    of a dose averaged first, then the mean over subjects) with (a) the cubic spline through the group mean
    (``…_hrf_spline.png``) and (b) the double gamma fitted to the group mean (``…_hrf_doublegamma.png``)."""
    from scipy.interpolate import CubicSpline

    from .twostage import gamma_bank

    plt = _plt()
    task = settings["data"]["task"]
    dt = float(settings["twostage"].get("dt", 0.05))
    stimdur = float(settings["data"]["stimdur"])
    params, bank = gamma_bank(dt)
    label = cfg["label"] if cfg else None
    lab = label or "level"
    d = tc[(tc.stream == "fir") & (tc.fold == "all") & (tc.condition == condition)]
    if not label:
        d = d.assign(level="all")
    levels = [lv for lv in (cfg["order"] if cfg else ["all"]) if lv in set(d[lab].dropna())]
    colors = _condition_colors(levels)
    for grid in settings.get("roi_grids") or []:
        tg = [t for t in grid["targets"] if t in set(d.target)]
        if not tg:
            continue
        nr = int(np.ceil(len(tg) / 3))
        for kind in ("spline", "doublegamma"):
            fig, axes = plt.subplots(nr, 3, figsize=(13, 3.4 * nr), squeeze=False, sharex=True)
            for ax, t in zip(axes.flat, tg):
                for lev in levels:
                    dl = d[(d.target == t) & (d[lab] == lev)]
                    if dl.empty:
                        continue
                    m = dl.groupby(["sub", "time"])["value"].mean().groupby("time").mean().sort_index()
                    tt, y = m.index.to_numpy(float), m.to_numpy(float)
                    ax.plot(tt, y, "o", color=colors[lev], ms=3.5)
                    if kind == "spline":
                        tf = np.arange(tt[0], tt[-1] + 1e-9, 0.1)
                        ax.plot(tf, CubicSpline(tt, y)(tf), color=colors[lev], lw=1.4, label=str(lev))
                    else:
                        i, r2, _, _, pred, tf = _dg_fit(tt, y, stimdur, dt)
                        keep = tf <= tt[-1]
                        ax.plot(tf[keep], pred[keep], color=colors[lev], lw=1.4, ls="--",
                                label=f"{lev}: ttp {np.argmax(bank[i]) * dt:.2f} s, disp {params[i, 1]:.1f}, "
                                      f"u {params[i, 2]:.2f}, R2 {r2:.2f}")
                ax.axhline(0, color="k", lw=0.4), ax.axvline(0, color="k", lw=0.4)
                ax.set_title(_roi_label(t), fontsize=10)
                ax.legend(fontsize=6 if kind == "doublegamma" else 7, frameon=False)
            for ax in axes.flat[len(tg):]:
                ax.axis("off")
            for ax in axes[-1]:
                ax.set_xlabel("time from onset (s)")
            for ax in axes[:, 0]:
                ax.set_ylabel("% signal change")
            what = ("cubic spline through the group mean" if kind == "spline"
                    else f"double gamma fitted to the group mean\n(t >= 0, stimulus {stimdur} s; ttp = impulse-HRF time "
                         f"to peak, disp = dispersion, u = undershoot ratio)")
            fig.suptitle(f"group (n={n_sub}) HRF task (FIR), {grid.get('title', grid['name'])}: group-mean FIR (points) "
                         f"and {what}", fontsize=11)
            fig.tight_layout()
            fig.savefig(fig_dir / f"group_task-{task}_grid-{grid['name']}_hrf_{kind}.png", dpi=110)
            plt.close(fig)


# ---------------------------------------------------------------------------
# Per-run R2 of the region fits (from the roiseries step)
# ---------------------------------------------------------------------------
RUN_R2 = [("r2_fir", "FIR"), ("r2_twostage", "two-stage"), ("r2_ctsmodel", "CTS model (taken back)"),
          ("r2_doublegamma", "double gamma (taken back)")]


def plot_run_r2(settings: dict, cfg: dict | None, fig_dir) -> None:
    """Per roi_grid: R2 of each run (data with nuisance removed vs the model's task prediction), one point per run of
    every subject, coloured by dose, x = ROIs; one panel per method (``group.run_r2_methods``, default FIR and
    two-stage for CTS, FIR and double gamma for HRF); black ticks: median per ROI and dose.
    Input: summary/sub-XX/…_desc-roiseries.tsv (roiseries step)."""
    plt = _plt()
    task = settings["data"]["task"]
    files = sorted((settings["paths"]["output"] / "summary").glob(f"sub-*/sub-*_task-{task}_desc-roiseries.tsv"))
    if not files:
        log.info("no roiseries tables for %s: no per-run R2 figure", task)
        return
    tabs = []
    for f in files:
        try:
            t = pd.read_csv(f, sep="\t")
        except pd.errors.EmptyDataError:
            t = pd.DataFrame()
        if t.empty:
            log.warning("%s is empty (no region targets for that subject), skipped", f.name)
            continue
        tabs.append(t)
    if not tabs:
        log.info("no non-empty roiseries tables for %s: no per-run R2 figure", task)
        return
    rs = pd.concat(tabs, ignore_index=True)
    rs["dose"] = rs["dose"].astype(str)
    n_sub = rs["sub"].nunique()
    default = ["r2_fir", "r2_twostage"] if "r2_twostage" in rs else ["r2_fir", "r2_doublegamma"]
    want = (settings.get("group") or {}).get("run_r2_methods") or default
    levels = [lv for lv in (cfg["order"] if cfg else sorted(rs.dose.unique())) if lv in set(rs.dose)]
    colors = _condition_colors(levels)
    rng = np.random.default_rng(0)
    for (grid, kind) in [(g_, k_) for g_ in settings.get("roi_grids") or [] for k_ in ("r2", "cvr2")]:
        methods = [(c.replace("r2_", f"{kind}_", 1), lab) for c, lab in RUN_R2
                   if c in want and c.replace("r2_", f"{kind}_", 1) in rs]
        tg = [t for t in grid["targets"] if t in set(rs.target)]
        if not tg or not methods:
            continue
        fig, axes = plt.subplots(len(methods), 1, figsize=(max(8, 1.25 * len(tg)), 3.0 * len(methods)), squeeze=False,
                                 sharey=True)
        for i, (col, lab) in enumerate(methods):
            ax = axes[i, 0]
            for j, t in enumerate(tg):
                for k, lev in enumerate(levels):
                    v = rs[(rs.target == t) & (rs.dose == lev)][col].dropna().to_numpy()
                    if not len(v):
                        continue
                    x0 = j + (k - (len(levels) - 1) / 2) * 0.25
                    ax.scatter(x0 + rng.uniform(-0.07, 0.07, len(v)), v, s=9, color=colors[lev], alpha=0.7,
                               edgecolors="none", label=str(lev) if j == 0 else None)
                    ax.plot([x0 - 0.1, x0 + 0.1], [np.median(v)] * 2, color="k", lw=1.5)
            ax.axhline(0, color="k", lw=0.5)
            ax.set_xticks(range(len(tg)), [_roi_label(t) for t in tg])
            ax.set_ylabel(f"{lab}\n{'cvR2 (held-out run)' if kind == 'cvr2' else 'R2'} per run", fontsize=9)
            if i == 0:
                ax.legend(fontsize=7, frameon=False, ncol=len(levels), loc="upper right")
        n_runs = rs[rs.target == tg[0]].groupby("sub").size().median()
        what = ("leave-one-run-out cvR2 of the region fits (fitted without the run, evaluated on it)" if kind == "cvr2"
                else "R2 of the region fits per run")
        fig.suptitle(f"group (n={n_sub}) {task} {grid.get('title', grid['name'])}: {what}\n"
                     f"(data with nuisance removed; one point per run, median {n_runs:.0f} runs per subject over all "
                     f"sessions; black: median per ROI and dose)", fontsize=10)
        fig.tight_layout()
        fig.savefig(fig_dir / f"group_task-{task}_grid-{grid['name']}_run_{kind}.png", dpi=110)
        plt.close(fig)


# ---------------------------------------------------------------------------
# V1-likeness: mean over conditions of |R_roi(c) - R_V1(c)| (same subject, dose, method, measure)
# ---------------------------------------------------------------------------
def v1_likeness_table(mt: pd.DataFrame, settings: dict, label: str | None) -> pd.DataFrame:
    """Per roi_grid target x stream x subject x dose x measure: ``v1_dist`` = mean over conditions of
    |100 R(c) / R(ref) - 100 R_V1(c) / R_V1(ref)| (percentage points), each region's responses relative to its own
    reference condition (``group.relative_reference``, default the longest single pulse, dur_64; left out of the
    mean, it is 100 for every region). V1: the grid's target labelled ``group.v1_reference`` (default V1). Sessions
    of the same dose are averaged within subject first; NaN where a reference response is <= 0."""
    ref_lab = (settings.get("group") or {}).get("v1_reference", "V1")
    rel_ref = _relative_reference(settings)
    conds = [c for c in condition_names(settings) if c in set(mt.condition) and c != rel_ref]
    measures = [x for x in duration_measures(settings)[1] if x in mt]
    lab = label or "_level"
    rows = []
    if rel_ref is None:
        return pd.DataFrame()
    for grid in settings.get("roi_grids") or []:
        ref = next((t for t in grid["targets"] if _roi_label(t) == ref_lab), None)
        if ref is None:
            continue
        m = mt[mt.target.isin(grid["targets"]) & mt.condition.isin(conds + [rel_ref])
               & (mt.aggregation != "voxel")].copy()
        if m.empty:
            continue
        if not label:
            m[lab] = "all"
        m = m[m[lab].notna()]
        g = m.groupby(["target", "stream", "sub", lab, "condition"], as_index=False)[measures].mean()
        for (stream, sub, lev), d in g.groupby(["stream", "sub", lab]):
            r0 = d[d.target == ref].set_index("condition")
            if r0.empty:
                continue
            for t in grid["targets"]:
                if t == ref:
                    continue
                rt = d[d.target == t].set_index("condition")
                cs = [c for c in conds if c in rt.index and c in r0.index]
                if not cs or rel_ref not in rt.index or rel_ref not in r0.index:
                    continue
                for meas in measures:
                    na, nb = float(rt.loc[rel_ref, meas]), float(r0.loc[rel_ref, meas])
                    if not (na > 0 and nb > 0):
                        dist = np.nan
                    else:
                        a = 100 * rt.loc[cs, meas].to_numpy(float) / na
                        b = 100 * r0.loc[cs, meas].to_numpy(float) / nb
                        dist = float(np.nanmean(np.abs(a - b)))
                    rows.append({"grid": grid["name"], "target": t, "reference": ref, "stream": stream, "sub": sub,
                                 lab: lev, "measure": meas, "relative_to": rel_ref, "v1_dist": dist,
                                 "n_conditions": len(cs)})
    out = pd.DataFrame(rows)
    return out.rename(columns={"_level": "level"}) if not label and len(out) else out


def plot_v1_likeness(v1l: pd.DataFrame, settings: dict, cfg: dict | None, fig_dir, n_sub: int) -> None:
    """Per roi_grid and measure (group.subadditivity_measures): one panel per method (group.subadditivity_streams);
    distance to V1 of the responses relative to dur_64 (percentage points); x = ROIs + all ROIs (each subject's mean over the
    non-V1 ROIs); doses as offset points, mean +- SEM over subjects; paired t vs the reference dose with > 2 subjects."""
    from scipy import stats

    plt = _plt()
    task = settings["data"]["task"]
    g_cfg = settings.get("group") or {}
    label = cfg["label"] if cfg else None
    lab = label or "level"
    levels = [lv for lv in (cfg["order"] if cfg else ["all"]) if lv in set(v1l[lab])]
    colors = _condition_colors(levels)
    ref = cfg["reference"] if cfg else None
    want = g_cfg.get("subadditivity_streams", ["twostage_fir", "fir"])
    measures = [m for m in (g_cfg.get("subadditivity_measures") or [duration_measures(settings)[0]])
                if m in set(v1l.measure)]
    rel_ref = _relative_reference(settings)
    col = "v1_dist"
    for grid in settings.get("roi_grids") or []:
        for meas in measures:
            d0 = v1l[(v1l.grid == grid["name"]) & (v1l.measure == meas)]
            streams = [s_ for s_ in want if s_ in set(d0.stream)]
            tg = [t for t in grid["targets"] if t in set(d0.target)]
            if not streams or not tg:
                continue
            xs = tg + ["__all__"]
            fig, axes = plt.subplots(1, len(streams), figsize=(7.5 * len(streams), 3.6), squeeze=False, sharey=True)
            for i, stream in enumerate(streams):
                ds = d0[d0.stream == stream]
                for j in (0,):
                    ax = axes[0, i]
                    for k, lev in enumerate(levels):
                        dl = ds[ds[lab] == lev]
                        per = {t: dl[dl.target == t].groupby("sub")[col].mean() for t in tg}
                        per["__all__"] = dl.groupby(["sub", "target"])[col].mean().groupby("sub").mean()
                        off = (k - (len(levels) - 1) / 2) * 0.12
                        mu = [per[x].mean() for x in xs]
                        se = [per[x].std(ddof=1) / np.sqrt(per[x].count()) if per[x].count() > 1 else np.nan
                              for x in xs]
                        ax.errorbar(np.arange(len(xs)) + off, mu, yerr=se, color=colors[lev], marker="o", ms=4, lw=0,
                                    elinewidth=1, capsize=2, label=str(lev))
                        if ref and lev != ref:
                            dref = ds[ds[lab] == ref]
                            for xi, x in enumerate(xs):
                                pr = pd.concat([per[x].rename("a"), (dref[dref.target == x].groupby("sub")[col].mean()
                                                if x != "__all__" else dref.groupby(["sub", "target"])[col].mean()
                                                .groupby("sub").mean()).rename("b")], axis=1).dropna()
                                if len(pr) > 2 and stats.ttest_rel(pr.a, pr.b).pvalue < 0.05:
                                    ax.annotate("*", (xi + off, 1.0), xycoords=("data", "axes fraction"), ha="center",
                                                va="top", color=colors[lev], fontsize=12)
                    ax.axvline(len(tg) - 0.5, color="0.7", lw=0.8)
                    ax.set_xticks(range(len(xs)), [_roi_label(t) for t in tg] + ["all ROIs"], fontsize=8)
                    ax.set_ylim(bottom=0)
                    ax.set_title(STREAM_STYLE[stream]["label"], fontsize=10)
                    if i == 0:
                        ax.set_ylabel(f"|%{rel_ref} - %{rel_ref} of V1|\n(percentage points)", fontsize=9)
            axes[0, 0].legend(fontsize=7, frameon=False)
            fig.suptitle(f"group (n={n_sub}) {task} {grid.get('title', grid['name'])}: distance to V1 of the responses "
                         f"as % of {rel_ref} (same subject, dose and method), mean over the other conditions\n"
                         f"measure {meas}; mean +- SEM over subjects"
                         + (f"; *: p < 0.05 paired t vs {ref}" if ref else ""), fontsize=10)
            fig.tight_layout()
            fig.savefig(fig_dir / f"group_task-{task}_grid-{grid['name']}_measure-{meas}_v1likeness.png", dpi=110)
            plt.close(fig)

# ---------------------------------------------------------------------------
# Dose effects on CTS vs dose effects on the HRF (same voxels)
# ---------------------------------------------------------------------------
HRF_METRICS = ("time_to_peak", "fwhm", "undershoot", "peak")


def hrf_change_table(mt: pd.DataFrame, pl: pd.DataFrame, cfg: dict, measure: str) -> pd.DataFrame:
    """Per target x stream x subject x dose (not the reference): change from the reference dose in the power-law
    exponent n (CTS, ``measure``) and in HRF-task metrics of the same voxels (stream hrftask_fir)."""
    label, ref = cfg["label"], cfg["reference"]
    h = mt[(mt.stream == "hrftask_fir") & mt[label].notna()]
    if h.empty or pl.empty or not ref:
        return pd.DataFrame()
    hm = h.groupby(["target", "sub", label])[list(HRF_METRICS)].mean()
    p = pl[pl.measure == measure] if "measure" in pl else pl
    rows = []
    for (target, stream, sub), d in p.groupby(["target", "stream", "sub"]):
        nn = d.set_index(label)["n"]
        if ref not in nn or (target, sub, ref) not in hm.index:
            continue
        for lev in nn.index:
            if lev == ref or (target, sub, lev) not in hm.index:
                continue
            row = {"target": target, "stream": stream, "sub": sub, label: lev, "delta_n": nn[lev] - nn[ref]}
            for mtr in HRF_METRICS:
                row[f"delta_{mtr}"] = hm.loc[(target, sub, lev), mtr] - hm.loc[(target, sub, ref), mtr]
            rows.append(row)
    return pd.DataFrame(rows)


def plot_hrf_correlation(ch: pd.DataFrame, target: str, cfg: dict, measure: str, out, title="") -> None:
    """Delta exponent (dose - reference) vs delta HRF-task metric, per stream (rows) and HRF metric (columns)."""
    from scipy import stats

    plt = _plt()
    d = ch[ch.target == target] if len(ch) else ch
    if d.empty:
        return
    label, ref = cfg["label"], cfg["reference"]
    streams = [s for s in STREAM_STYLE if s in set(d.stream)]
    if not streams:
        return
    levels = [lv for lv in cfg["order"] if lv != ref and lv in set(d[label])]
    cols = _condition_colors(cfg["order"])
    fig, axes = plt.subplots(len(streams), len(HRF_METRICS), figsize=(3.6 * len(HRF_METRICS), 3.2 * len(streams)),
                             squeeze=False)
    for i, stream in enumerate(streams):
        s = d[d.stream == stream]
        for j, mtr in enumerate(HRF_METRICS):
            ax = axes[i, j]
            xcol = f"delta_{mtr}"
            txt = []
            for lev in levels:
                sl = s[s[label] == lev]
                ax.scatter(sl[xcol], sl["delta_n"], s=18, color=cols[lev], alpha=0.85, label=lev)
                ok = sl[[xcol, "delta_n"]].dropna()
                if len(ok) > 2:
                    r, pv = stats.pearsonr(ok[xcol], ok["delta_n"])
                    txt.append(f"{lev}: r={r:.2f} (p={pv:.2g}, n={len(ok)})")
            ok = s[[xcol, "delta_n"]].dropna()
            if len(ok) > 2:
                r, pv = stats.pearsonr(ok[xcol], ok["delta_n"])
                txt.insert(0, f"all: r={r:.2f} (p={pv:.2g})")
                b = np.polyfit(ok[xcol], ok["delta_n"], 1)
                xx = np.linspace(ok[xcol].min(), ok[xcol].max(), 10)
                ax.plot(xx, np.polyval(b, xx), color="k", lw=0.8)
            ax.text(0.02, 0.98, "\n".join(txt), transform=ax.transAxes, va="top", fontsize=6.5)
            ax.axhline(0, color="k", lw=0.4)
            ax.axvline(0, color="k", lw=0.4)
            ax.set_xlabel(f"delta HRF-task {METRIC_LABELS[mtr]}", fontsize=8)
            if j == 0:
                ax.set_ylabel(f"{STREAM_STYLE[stream]['label']}\ndelta exponent n", fontsize=8)
        axes[i, 0].legend(frameon=False, fontsize=7, loc="lower right")
    fig.suptitle(f"{title} (change vs {ref} per subject; n from {measure}; HRF task in the same voxels; 'all' pools "
                 f"doses, 2 points per subject: not independent)")
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


def plot_task_conditions_split(tc: pd.DataFrame, mt: pd.DataFrame, target: str, names: list[str], cfg: dict,
                               measure: str, out, title="") -> None:
    """Like plot_task_conditions, one row per dose: curves per condition (one column per stream), then the primary
    measure and AUC against condition (one line per stream). Shared axes across doses for direct comparison."""
    plt = _plt()
    label = cfg["label"]
    d = tc[(tc.target == target) & (tc.fold == "all") & tc[label].notna()]
    m = mt[(mt.target == target) & (mt.aggregation != "voxel") & mt[label].notna()]
    if d.empty or m.empty:
        return
    agg = "average_before" if "average_before" in set(d.aggregation) else d.aggregation.iloc[0]
    d, m = d[d.aggregation == agg], m[m.aggregation == agg]
    streams = [s for s in STREAM_STYLE if s in set(d.stream)]
    if not streams:
        return
    levels = [lv for lv in cfg["order"] if lv in set(d[label])]
    metrics = list(dict.fromkeys([measure, "auc"]))
    ccols = _task_condition_colors(names)
    ncol = len(streams) + len(metrics)
    fig, axes = plt.subplots(len(levels), ncol, figsize=(3.6 * ncol, 3.1 * len(levels)), squeeze=False)
    x = {c: i for i, c in enumerate(names)}
    fir_t = d[d.stream == "fir"].time
    for i, lev in enumerate(levels):
        dl, ml = d[d[label] == lev], m[m[label] == lev]
        for j, stream in enumerate(streams):
            ax = axes[i, j]
            g = _subject_means(dl[dl.stream == stream], "value", ["condition", "time"])
            n_sub = int(g.n.max()) if len(g) else 0
            for c in names:
                gc = g[g.condition == c].sort_values("time")
                if gc.empty:
                    continue
                ax.plot(gc.time, gc["mean"], color=ccols[c], lw=1.5, label=c)
                ax.fill_between(gc.time, gc["mean"] - gc["sem"], gc["mean"] + gc["sem"], color=ccols[c], alpha=0.15,
                                lw=0)
            if len(fir_t):
                ax.set_xlim(fir_t.min() - 0.5, fir_t.max() + 0.5)
            ax.axhline(0, color="k", lw=0.5)
            ax.axvline(0, color="k", lw=0.5)
            ax.set_title(f"{lev}: {STREAM_STYLE[stream]['label']} (n={n_sub})", fontsize=9)
            if j == 0:
                ax.set_ylabel("% signal change")
            if i == len(levels) - 1:
                ax.set_xlabel("time from onset (s)")
            if i == 0 and j == 0:
                ax.legend(frameon=False, fontsize=6, ncol=2)
        for k, metric in enumerate(metrics):
            ax = axes[i, len(streams) + k]
            g = _subject_means(ml, metric, ["stream", "condition"])
            for stream in streams:
                gs = g[g.stream == stream].assign(x=lambda t: t.condition.map(x)).dropna(subset=["x"]).sort_values("x")
                st = STREAM_STYLE[stream]
                ax.errorbar(gs.x, gs["mean"], yerr=gs["sem"], color=st["color"], ls=st["ls"], marker="o", ms=3,
                            capsize=2, label=st["label"])
            ax.set_xticks(range(len(names)), names if i == len(levels) - 1 else [], rotation=45, ha="right")
            ax.axhline(0, color="k", lw=0.5)
            ax.set_title(f"{lev}: {METRIC_LABELS[metric]}", fontsize=9)
            if i == 0 and k == 0:
                ax.legend(frameon=False, fontsize=6)
    # shared y per column type across doses
    for j in range(ncol):
        lims = [axes[i, j].get_ylim() for i in range(len(levels))]
        lo, hi = min(l[0] for l in lims), max(l[1] for l in lims)
        for i in range(len(levels)):
            axes[i, j].set_ylim(lo, hi)
    curve_lims = [axes[i, j].get_ylim() for i in range(len(levels)) for j in range(len(streams))]
    lo, hi = min(l[0] for l in curve_lims), max(l[1] for l in curve_lims)
    for i in range(len(levels)):
        for j in range(len(streams)):
            axes[i, j].set_ylim(lo, hi)
    fig.suptitle(f"{title} ({agg.replace('_', ' ')}; split by {label}; mean +- SEM over subjects)")
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)
