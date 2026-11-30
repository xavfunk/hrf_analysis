"""Group level: concatenate per-subject summaries, reliability statistics, group figures.

Inputs: ``<output>/summary/sub-*/sub-*_task-<task>_desc-{timecourses,metrics}.tsv`` (from ``summarize``).
Outputs: ``<output>/group/`` tables and ``<output>/figures/group/`` figures, one set per region target.

Reliability per metric (target x stream x aggregation): between-subject SD of the subject means, within-subject SD
across sessions (pooled), and a one-way random-effects ICC(1) with sessions as repeated measurements (unbalanced
designs handled with the usual k0 correction).
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from .config import out_dir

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
        if tc.exists() and mt.exists():
            tcs.append(pd.read_csv(tc, sep="\t"))
            mts.append(pd.read_csv(mt, sep="\t"))
        else:
            log.warning("%s: no summary tables (run summarize first)", d.name)
    if not mts:
        raise FileNotFoundError(f"no subject summaries in {root}")
    tc, mt = pd.concat(tcs, ignore_index=True), pd.concat(mts, ignore_index=True)
    for df in (tc, mt):
        if "condition" in df:
            df["condition"] = df["condition"].fillna(0).astype(int)
    return tc, mt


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


def reliability(mt: pd.DataFrame) -> pd.DataFrame:
    rows = []
    region = mt[mt.aggregation != "voxel"]
    for (target, stream, agg), d in region.groupby(["target", "stream", "aggregation"]):
        for m in METRICS:
            icc, sdb, sdw, n = icc1(d, m)
            rows.append({"target": target, "stream": stream, "aggregation": agg, "metric": m,
                         "group_mean": d.groupby("sub")[m].mean().mean(), "sd_between": sdb, "sd_within": sdw,
                         "icc1": icc, "n_subjects": d["sub"].nunique(), "n_subjects_repeated": n,
                         "n_sessions": len(d)})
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


def plot_stream_agreement(mt: pd.DataFrame, target: str, out, title="") -> None:
    """FIR vs GLMsingle per metric, one dot per subject x session."""
    plt = _plt()
    d = mt[(mt.target == target) & (mt.aggregation != "voxel")]
    agg = "average_before" if "average_before" in set(d.aggregation) else (d.aggregation.iloc[0] if len(d) else None)
    if agg is None:
        return
    d = d[d.aggregation == agg]
    w = d.pivot_table(index=["sub", "ses"], columns="stream", values=list(METRICS))
    if "fir" not in w.columns.get_level_values(1) or "glmsingle" not in w.columns.get_level_values(1):
        return
    fig, axes = plt.subplots(1, len(METRICS), figsize=(3.4 * len(METRICS), 3.4), squeeze=False)
    for ax, m in zip(axes[0], METRICS):
        xf, yg = w[(m, "fir")], w[(m, "glmsingle")]
        ok = xf.notna() & yg.notna()
        ax.scatter(xf[ok], yg[ok], s=14, color="k", alpha=0.7)
        if ok.any():
            lo, hi = np.nanmin([xf[ok].min(), yg[ok].min()]), np.nanmax([xf[ok].max(), yg[ok].max()])
            pad = 0.05 * (hi - lo + 1e-9)
            ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], "b--", lw=0.8)
            if ok.sum() > 2:
                ax.text(0.04, 0.92, f"r = {np.corrcoef(xf[ok], yg[ok])[0, 1]:.2f}", transform=ax.transAxes, fontsize=8)
        ax.set(xlabel=f"FIR {METRIC_LABELS[m]}", ylabel="GLMsingle")
    fig.suptitle(f"{title} ({agg.replace('_', ' ')}; dots = subject x session)")
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


def run_group(settings: dict) -> None:
    tc, mt = collect(settings)
    gd = group_dir(settings)
    task = settings["data"]["task"]
    tc.to_csv(gd / f"group_task-{task}_desc-timecourses.tsv", sep="\t", index=False)
    mt.to_csv(gd / f"group_task-{task}_desc-metrics.tsv", sep="\t", index=False)
    rel = reliability(mt)
    rel.to_csv(gd / f"group_task-{task}_desc-reliability.tsv", sep="\t", index=False)
    n_sub = mt["sub"].nunique()
    log.info("group: %d subjects, %d sessions, %d targets", n_sub, mt[["sub", "ses"]].drop_duplicates().shape[0],
             mt.target.nunique())
    fig_dir = out_dir(settings, "figures") / "group"
    fig_dir.mkdir(parents=True, exist_ok=True)
    targets = sorted(mt.loc[mt.aggregation != "voxel", "target"].unique())
    for t in targets:
        title = f"group (n={n_sub}) {t}"
        pre = fig_dir / f"group_task-{task}_target-{t}"
        plot_group_curves(tc, t, f"{pre}_hrf.png", title)
        plot_group_metrics(mt, t, f"{pre}_metrics.png", title)
        plot_reliability(rel, t, f"{pre}_reliability.png", title)
        plot_stream_agreement(mt, t, f"{pre}_streams.png", title)
    log.info("group figures for %d targets -> %s", len(targets), fig_dir)
