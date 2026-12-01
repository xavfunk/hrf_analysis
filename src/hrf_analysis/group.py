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

from .config import REPO_ROOT, out_dir

log = logging.getLogger(__name__)

METRICS = ("peak", "time_to_peak", "fwhm", "undershoot")
METRIC_LABELS = {"peak": "peak (% signal change)", "time_to_peak": "time to peak (s)", "fwhm": "FWHM (s)",
                 "undershoot": "undershoot (% signal change)"}
STREAM_STYLE = {"fir": dict(color="#1f4e9c", ls="-", label="FIR"),
                "glmsingle": dict(color="#c2410c", ls="--", label="GLMsingle")}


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
        tcs.append(t)
        mts.append(m)
    if not mts:
        raise FileNotFoundError(f"no usable subject summaries in {root}")
    tc, mt = pd.concat(tcs, ignore_index=True), pd.concat(mts, ignore_index=True)
    for df in (tc, mt):
        if "condition" in df:
            df["condition"] = df["condition"].fillna(0).astype(int)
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


def subject_condition_means(mt: pd.DataFrame, label: str) -> pd.DataFrame:
    """Region-target metrics averaged over sessions of the same condition within a subject."""
    d = mt[(mt.aggregation != "voxel") & mt[label].notna()]
    keys = ["target", "stream", "aggregation", "sub", label]
    dup = d.groupby(keys).ses.nunique()
    dup = dup[dup > 1].reset_index()[["sub", label]].drop_duplicates()
    if len(dup):
        log.info("averaging repeated sessions of the same %s within subject: %s", label,
                 ", ".join(f"{a} ({b})" for a, b in dup.itertuples(index=False)))
    return d.groupby(keys, as_index=False)[list(METRICS)].mean()


def condition_stats(mt: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Per condition: group mean +- SEM over subjects; paired difference vs the reference condition."""
    from scipy import stats

    label, ref = cfg["label"], cfg["reference"]
    sm = subject_condition_means(mt, label)
    rows = []
    for (target, stream, agg), d in sm.groupby(["target", "stream", "aggregation"]):
        for m in METRICS:
            w = d.pivot_table(index="sub", columns=label, values=m)
            for c in cfg["order"]:
                if c not in w:
                    continue
                v = w[c].dropna()
                row = {"target": target, "stream": stream, "aggregation": agg, "metric": m, label: c,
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
    region = mt[mt.aggregation != "voxel"]
    for (target, stream, agg), d in region.groupby(["target", "stream", "aggregation"]):
        for m in METRICS:
            icc, sdb, sdw, n = icc1(d, m)
            row = {"target": target, "stream": stream, "aggregation": agg, "metric": m,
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


def plot_group_curves(tc: pd.DataFrame, target: str, out, title="") -> None:
    """Per-subject curves (session mean, thin) and group mean +- SEM across subjects, per aggregation."""
    plt = _plt()
    d = tc[(tc.target == target) & (tc.fold == "all") & (tc.condition == 0)]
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
    """Metric per subject: one dot per session (FIR left, GLMsingle right of each subject), subject mean as bar."""
    plt = _plt()
    d = mt[(mt.target == target) & (mt.aggregation != "voxel")]
    if d.empty:
        return
    agg = "average_before" if "average_before" in set(d.aggregation) else d.aggregation.iloc[0]
    d = d[d.aggregation == agg]
    subs = sorted(d["sub"].unique())
    x = {s: i for i, s in enumerate(subs)}
    fig, axes = plt.subplots(1, len(METRICS), figsize=(3.6 * len(METRICS), 3.6), squeeze=False)
    for ax, m in zip(axes[0], METRICS):
        for k, (stream, st) in enumerate(STREAM_STYLE.items()):
            s = d[d.stream == stream]
            if s.empty:
                continue
            off = -0.15 if k == 0 else 0.15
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
    fig, axes = plt.subplots(len(aggs), len(METRICS), figsize=(3.4 * len(METRICS), 3.0 * len(aggs)), squeeze=False)
    for i, agg in enumerate(aggs):
        for j, m in enumerate(METRICS):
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
    w = w.pivot_table(index=idx, columns="stream", values=list(METRICS))
    if "fir" not in w.columns.get_level_values(1) or "glmsingle" not in w.columns.get_level_values(1):
        return
    fig, axes = plt.subplots(1, len(METRICS), figsize=(3.4 * len(METRICS), 3.4), squeeze=False)
    for ax, m in zip(axes[0], METRICS):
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
    log.info("group: %d subjects, %d sessions, %d targets", n_sub, mt[["sub", "ses"]].drop_duplicates().shape[0],
             mt.target.nunique())
    fig_dir = out_dir(settings, "figures") / "group"
    fig_dir.mkdir(parents=True, exist_ok=True)
    targets = sorted(mt.loc[mt.aggregation != "voxel", "target"].unique())
    if not targets:
        log.warning("no region targets in any subject summary: group figures need targets with aggregation "
                    "average_before or average_after in settings.yml (only voxel-level tables were written)")
        return
    for t in targets:
        title = f"group (n={n_sub}) {t}"
        pre = fig_dir / f"group_task-{task}_target-{t}"
        plot_group_curves(tc, t, f"{pre}_hrf.png", title)
        plot_group_metrics(mt, t, f"{pre}_metrics.png", title)
        plot_reliability(rel, t, f"{pre}_reliability.png", title)
        plot_stream_agreement(mt, t, f"{pre}_streams.png", title, cfg if label else None)
        if label:
            plot_curves_by_condition(tc, t, cfg, f"{pre}_hrf_by-{label}.png", title)
            plot_metrics_by_condition(mt, cstats, t, cfg, f"{pre}_metrics_by-{label}.png", title)
    log.info("group figures for %d targets -> %s", len(targets), fig_dir)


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


def plot_curves_by_condition(tc: pd.DataFrame, target: str, cfg: dict, out, title="") -> None:
    """Group mean +- SEM per condition (rows: stream, columns: aggregation); subject = mean of its sessions."""
    plt = _plt()
    label, order = cfg["label"], cfg["order"]
    d = tc[(tc.target == target) & (tc.fold == "all") & (tc.condition == 0) & tc[label].notna()]
    aggs = [a for a in ("average_before", "average_after") if a in set(d.aggregation)]
    streams = [s for s in STREAM_STYLE if s in set(d.stream)]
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
    cols = _condition_colors(order)
    x = {c: i for i, c in enumerate(order)}
    fig, axes = plt.subplots(len(streams), len(METRICS), figsize=(3.4 * len(METRICS), 3.3 * len(streams)),
                             squeeze=False)
    for i, stream in enumerate(streams):
        s = sm[sm.stream == stream]
        st = stats_df[(stats_df.target == target) & (stats_df.stream == stream) & (stats_df.aggregation == agg)]
        for j, m in enumerate(METRICS):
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
