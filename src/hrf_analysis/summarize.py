"""Per-subject summary: all targets x aggregations x streams x sessions -> tidy tables, maps and plots.

Tables (``<output>/summary/sub-XX/``):
  *_desc-timecourses.tsv  stream, ses, target, aggregation, condition, time, value, sem
  *_desc-metrics.tsv      stream, ses, target, aggregation, n_voxels, fit quality, HRF metrics
                          (voxel aggregation: median over voxels; per-voxel values are written as maps)
Units: FIR betas are % signal change (PSC data); GLMsingle curves are beta (% BOLD) x library HRF (peak 1 at TR).
"""

from __future__ import annotations

import json
import logging

import nibabel as nib
import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline

from . import io
from .config import discover_sessions, file_prefix, out_dir, result_path, sub_label

log = logging.getLogger(__name__)

METRICS = ("peak", "time_to_peak", "fwhm", "undershoot", "undershoot_time", "auc", "auc10", "early")
EARLY_WINDOW = (2.0, 5.0)   # s; overwritten from summary.early_window_s in summarize_subject
AUC10_WINDOW = (0.0, 10.0)  # s; overwritten from summary.auc10_window_s in summarize_subject


# ---------------------------------------------------------------------------
# HRF metrics
# ---------------------------------------------------------------------------
def hrf_metrics(times: np.ndarray, Y: np.ndarray, dt: float = 0.1, peak_window=(0.0, 15.0)) -> dict:
    """Metrics of response curves Y (n_t, n) sampled at ``times``, after cubic-spline upsampling.

    peak / time_to_peak: maximum within ``peak_window``; fwhm: width at half the peak (NaN if the curve does
    not drop below half the peak on both sides); undershoot / undershoot_time: minimum after the peak;
    auc: signed area under the curve from 0 s to the end of ``peak_window`` (% signal change x s);
    auc10: signed area under the curve over ``AUC10_WINDOW`` (default 0-10 s: the positive response, without the
    undershoot);
    early: mean over ``EARLY_WINDOW`` (the rising phase, less exposed to late / undershoot / venous effects).
    """
    Y = np.asarray(Y, float)
    squeeze = Y.ndim == 1
    if squeeze:
        Y = Y[:, None]
    tf = np.arange(times[0], times[-1] + dt / 2, dt)
    Yf = CubicSpline(times, Y, axis=0)(tf)
    in_win = (tf >= peak_window[0]) & (tf <= peak_window[1])
    masked = np.where(in_win[:, None], Yf, -np.inf)
    ipk = masked.argmax(0)
    cols = np.arange(Y.shape[1])
    peak = Yf[ipk, cols]
    idx = np.arange(len(tf))[:, None]
    below = Yf < peak / 2
    left = np.where(below & (idx < ipk), idx, -1).max(0)
    right = np.where(below & (idx > ipk), idx, len(tf)).min(0)
    fwhm = np.where((left >= 0) & (right < len(tf)) & (peak > 0), (right - left) * dt, np.nan)
    after = np.where(idx > ipk, Yf, np.inf)
    iund = after.argmin(0)
    und = np.where(ipk < len(tf) - 1, Yf[iund, cols], np.nan)
    in_auc = (tf >= 0) & (tf <= peak_window[1])
    auc = np.trapezoid(Yf[in_auc], tf[in_auc], axis=0) if in_auc.sum() > 1 else np.full(Y.shape[1], np.nan)
    out = {"peak": peak, "time_to_peak": tf[ipk], "fwhm": fwhm, "undershoot": und,
           "undershoot_time": np.where(np.isfinite(und), tf[iund], np.nan), "auc": auc}
    in_a10 = (tf >= AUC10_WINDOW[0]) & (tf <= AUC10_WINDOW[1])
    out["auc10"] = (np.trapezoid(Yf[in_a10], tf[in_a10], axis=0) if in_a10.sum() > 1
                    else np.full(Y.shape[1], np.nan))
    in_early = (tf >= EARLY_WINDOW[0]) & (tf <= EARLY_WINDOW[1])
    out["early"] = Yf[in_early].mean(0) if in_early.any() else np.full(Y.shape[1], np.nan)
    return {k: v[0] for k, v in out.items()} if squeeze else out


def hrf_metrics_chunked(times, Y, dt, chunk=20000) -> dict:
    parts = [hrf_metrics(times, Y[:, i:i + chunk], dt) for i in range(0, Y.shape[1], chunk)]
    return {k: np.concatenate([p[k] for p in parts]) for k in METRICS} if parts else {k: np.array([]) for k in METRICS}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _load(path) -> np.ndarray:
    return np.asanyarray(nib.load(path).dataobj, dtype=np.float32)


def _sem(Y: np.ndarray) -> np.ndarray:
    return Y.std(1, ddof=1) / np.sqrt(Y.shape[1]) if Y.shape[1] > 1 else np.full(Y.shape[0], np.nan)


TC_COLUMNS = ["stream", "sub", "ses", "target", "aggregation", "condition", "fold", "time", "value", "sem"]
MT_COLUMNS = ["stream", "sub", "ses", "target", "aggregation", "n_voxels", "r2", "cvr2", "condition", *METRICS]


class _Collector:
    def __init__(self, sub):
        self.sub, self.tc, self.metrics = sub, [], []

    def curve(self, stream, ses, target, agg, times, values, sem=None, condition=0, fold="all"):
        sem = np.full(len(times), np.nan) if sem is None else sem
        self.tc += [{"stream": stream, "sub": self.sub, "ses": ses, "target": target, "aggregation": agg,
                     "condition": condition, "fold": fold, "time": float(t), "value": float(v), "sem": float(s)}
                    for t, v, s in zip(times, values, sem)]

    def metric(self, stream, ses, target, agg, n_voxels, metrics: dict, **fit):
        self.metrics.append({"stream": stream, "sub": self.sub, "ses": ses, "target": target, "aggregation": agg,
                             "n_voxels": n_voxels, **fit, **{k: float(metrics[k]) for k in METRICS}})


def _save_maps(settings, sub, ses, stream, target, mask, metrics: dict, ref):
    d = out_dir(settings, "summary", sub, ses)
    for k, v in metrics.items():
        io.save_nifti(v, mask, ref, d / f"{file_prefix(settings, sub, ses)}_stream-{stream}_target-{target}_"
                      f"stat-{k.replace('_', '')}.nii.gz", fill=np.nan)


def _save_selections(settings, sub, ses, targets, ctx) -> None:
    """Region targets: selected voxels (and low-intensity exclusions) as NIfTI masks + a QC figure."""
    d = out_dir(settings, "summary", sub, ses)
    pre = file_prefix(settings, sub, ses)
    plots = settings["summary"].get("plots", True)
    for t in targets:
        if t.aggregation == "voxel" and t.excluded is None:
            continue
        io.save_nifti(np.ones(t.n_voxels, np.float32), t.mask, ctx.ref,
                      d / f"{pre}_target-{t.name}_desc-selection_mask.nii.gz")
        if t.excluded is not None:
            io.save_nifti(np.ones(int(t.excluded.sum()), np.float32), t.excluded, ctx.ref,
                          d / f"{pre}_target-{t.name}_desc-lowintensity_mask.nii.gz")
        if plots:
            from .plotting import plot_selection

            region = None
            if t.spec.get("roi"):
                region = ctx.named_mask(t.spec["roi"])
            title = f"{sub} {ses} {t.name}: {t.n_voxels} voxels"
            if t.excluded is not None:
                title += f", {int(t.excluded.sum())} excluded (darkest {t.spec['exclude_low_intensity']}%)"
            plot_selection(ctx.mean_epi(), ctx.ref.affine, t.mask, t.excluded, region,
                           out_dir(settings, "figures", sub) / f"{pre}_target-{t.name}_selection.png", title)


# ---------------------------------------------------------------------------
# Streams
# ---------------------------------------------------------------------------
def _map_metrics(m: dict, n_cond: int) -> dict:
    """All metrics as maps for single-condition tasks; only AUC and peak per condition otherwise."""
    return m if n_cond == 1 else {k: m[k] for k in ("auc", "auc10", "peak", "early")}


def _summarize_fir(settings, sub, ses, targets, ref, col: _Collector):
    meta_p = result_path(settings, "fir", sub, ses, "fir", "json", create=False)
    if not meta_p.exists():
        log.warning("%s %s: no FIR outputs", sub, ses)
        return
    meta = json.loads(meta_p.read_text())
    times, n_cond = np.array(meta["times"]), meta["n_cond"]
    names = meta.get("conditions") or (["stim"] if n_cond == 1 else [str(c) for c in range(n_cond)])
    nb, dt = len(times), settings["summary"]["upsample_dt"]
    betas_p = result_path(settings, "fir", sub, ses, "betas", create=False)
    if betas_p.exists():
        betas = _load(betas_p)
        fitmask = _load(result_path(settings, "fir", sub, ses, "fitmask", create=False)) > 0
        r2 = _load(result_path(settings, "fir", sub, ses, "r2", create=False))
        cvr2 = _load(result_path(settings, "fir", sub, ses, "cvr2", create=False))
        for t in targets:
            if t.aggregation == "average_before":
                continue
            sel = t.mask & fitmask
            if not sel.any():
                continue
            fit = {"r2": float(np.nanmedian(r2[sel])), "cvr2": float(np.nanmedian(cvr2[sel]))}
            for c, cname in enumerate(names):
                Y = betas[sel][:, c * nb:(c + 1) * nb].T  # (n_t, n_vox)
                if t.aggregation == "voxel":
                    m = hrf_metrics_chunked(times, Y, dt)
                    tag = t.name if n_cond == 1 else f"{t.name}_cond-{cname}"
                    _save_maps(settings, sub, ses, "fir", tag, sel, _map_metrics(m, n_cond), ref)
                    col.metric("fir", ses, t.name, "voxel", int(sel.sum()),
                               {k: np.nanmedian(v) for k, v in m.items()}, **fit, condition=cname)
                else:
                    mean = Y.mean(1)
                    col.curve("fir", ses, t.name, t.aggregation, times, mean, _sem(Y), condition=cname)
                    col.metric("fir", ses, t.name, t.aggregation, int(sel.sum()), hrf_metrics(times, mean, dt),
                               **fit, condition=cname)
    reg_p = result_path(settings, "fir", sub, ses, "regions", "tsv", create=False)
    if reg_p.exists():
        reg = pd.read_csv(reg_p, sep="\t")
        if pd.api.types.is_numeric_dtype(reg["condition"]):          # older outputs: condition index
            reg["condition"] = reg["condition"].map(lambda c: names[int(c)])
        regm = pd.read_csv(result_path(settings, "fir", sub, ses, "regionmetrics", "tsv", create=False),
                           sep="\t").set_index("target")
        for (target, cond), df in reg.groupby(["target", "condition"], sort=False):
            for fold, dff in df.groupby("fold"):
                dff = dff.sort_values("time")
                col.curve("fir", ses, target, "average_before", dff.time.to_numpy(), dff.beta.to_numpy(),
                          condition=cond, fold=fold)
            allf = df[df.fold == "all"].sort_values("time")
            col.metric("fir", ses, target, "average_before", int(regm.loc[target, "n_voxels"]),
                       hrf_metrics(allf.time.to_numpy(), allf.beta.to_numpy(), dt),
                       r2=float(regm.loc[target, "r2"]), cvr2=float(regm.loc[target, "cvr2"]), condition=cond)


def _summarize_glmsingle(settings, sub, ses, targets, ref, col: _Collector, stream: str = "glmsingle",
                         gsettings: dict | None = None, only: list[str] | None = None):
    """GLMsingle curves = library HRF (chosen per voxel) x mean amplitude per condition.

    ``gsettings``: settings of the task whose GLMsingle outputs are read (e.g. the joint pseudo-task); defaults to
    ``settings``. ``stream`` is the label in the tables.
    """
    from .glmsingle_run import hrf_library

    gs = gsettings or settings
    hp = result_path(gs, "glmsingle", sub, ses, "hrfindex", create=False)
    if not hp.exists():
        log.warning("%s %s: no %s outputs (task %s)", sub, ses, stream, gs["data"]["task"])
        return
    meta = json.loads(result_path(gs, "glmsingle", sub, ses, "glmsingle", "json", create=False).read_text())
    d, dt = gs["data"], settings["summary"]["upsample_dt"]
    lt, lib = hrf_library(d["stimdur"], dt, d["tr"])           # (n_t,), (20, n_t)
    lib_m = hrf_metrics(lt, lib.T, dt)                          # metrics per library HRF (amplitude 1)
    idx = _load(hp).astype(int)                                 # 1-based, 0 outside fit mask
    names = meta.get("conditions") or ["stim"]
    cb_p = result_path(gs, "glmsingle", sub, ses, "condbetas", create=False)
    if cb_p.exists():
        cb = _load(cb_p)
        cb = cb[..., None] if cb.ndim == 3 else cb               # (X, Y, Z, n_cond)
    else:                                                       # older single-condition outputs
        cb = _load(result_path(gs, "glmsingle", sub, ses, "meanbeta", create=False))[..., None]
    r2 = _load(result_path(gs, "glmsingle", sub, ses, "r2", create=False))
    fitmask = idx > 0
    scaled = ("peak", "undershoot", "auc", "auc10", "early")
    for t in targets:
        if t.aggregation == "average_before":
            continue
        sel = t.mask & fitmask
        if not sel.any():
            continue
        ii = idx[sel] - 1
        fit = {"r2": float(np.nanmedian(r2[sel])), "hrfindex_mode": int(np.bincount(ii + 1).argmax())}
        for c, cname in enumerate(names):
            if only is not None and cname not in only:
                continue
            bb = cb[..., c][sel]
            if t.aggregation == "voxel":
                m = {k: lib_m[k][ii] * (bb if k in scaled else 1.0) for k in METRICS}
                tag = t.name if len(names) == 1 else f"{t.name}_cond-{cname}"
                _save_maps(settings, sub, ses, stream, tag, sel, _map_metrics(m, len(names)), ref)
                col.metric(stream, ses, t.name, "voxel", int(sel.sum()), {k: np.nanmedian(m[k]) for k in METRICS},
                           **fit, condition=cname)
            else:
                Y = lib[ii].T * bb                                   # (n_t, n_vox)
                mean = Y.mean(1)
                col.curve(stream, ses, t.name, t.aggregation, lt, mean, _sem(Y), condition=cname)
                col.metric(stream, ses, t.name, t.aggregation, int(sel.sum()), hrf_metrics(lt, mean, dt), **fit,
                           condition=cname)
    reg_p = result_path(gs, "glmsingle", sub, ses, "regions", "tsv", create=False)
    if reg_p.exists():
        reg = pd.read_csv(reg_p, sep="\t")
        if "condition" not in reg:
            reg["condition"] = names[0]
        if only is not None:
            reg = reg[reg.condition.isin(only)]
        for _, row in reg.iterrows():
            h = lib[int(row.hrfindex) - 1]
            curve = h * row.meanbeta
            col.curve(stream, ses, row.target, "average_before", lt, curve, np.abs(h * row.sembeta),
                      condition=row.condition)
            col.metric(stream, ses, row.target, "average_before", int(row.n_voxels), hrf_metrics(lt, curve, dt),
                       r2=float(row.r2), hrfindex_mode=int(row.hrfindex), condition=row.condition)


def _summarize_twostage(settings, sub, ses, targets, ref, col: _Collector, source: str):
    """Two-stage curves: gain x (condition pulses convolved with the voxel's impulse HRF)."""
    from .twostage import pulse_response

    meta_p = result_path(settings, "twostage", sub, ses, source, "json", create=False)
    if not meta_p.exists():
        log.warning("%s %s: no two-stage (%s) outputs", sub, ses, source)
        return
    meta = json.loads(meta_p.read_text())
    stream, names, dt = f"twostage_{source}", meta["conditions"], meta["dt"]
    bank = np.load(result_path(settings, "twostage", sub, ses, f"{source}hrfbank", "npy", create=False))
    n_t = int(round(24.0 / dt)) + 1
    times = np.arange(n_t) * dt
    unit = {}                                                       # (hrf id, condition) -> unit response

    def resp(g, cname):
        if (g, cname) not in unit:
            unit[(g, cname)] = pulse_response(bank[g], meta["pulses"][cname], dt)[:n_t]
        return unit[(g, cname)]

    betas = _load(result_path(settings, "twostage", sub, ses, f"{source}betas", create=False))
    betas = betas[..., None] if betas.ndim == 3 else betas
    hid = _load(result_path(settings, "twostage", sub, ses, f"{source}hrfid", create=False)).astype(int) - 1
    r2 = _load(result_path(settings, "twostage", sub, ses, f"{source}r2", create=False))
    cvr2 = _load(result_path(settings, "twostage", sub, ses, f"{source}cvr2", create=False))
    valid = hid >= 0
    dsum = settings["summary"]["upsample_dt"]
    scaled = ("peak", "undershoot", "auc", "auc10", "early")
    for t in targets:
        if t.aggregation == "average_before":
            continue
        sel = t.mask & valid
        if not sel.any():
            continue
        gg = hid[sel]
        fit = {"r2": float(np.nanmedian(r2[sel])), "cvr2": float(np.nanmedian(cvr2[sel]))}
        for c, cname in enumerate(names):
            bb = betas[..., c][sel]
            if t.aggregation == "voxel":
                ug = np.unique(gg)
                um = {g: hrf_metrics(times, resp(g, cname), dsum) for g in ug}
                m = {k: np.array([um[g][k] for g in gg]) * (bb if k in scaled else 1.0) for k in METRICS}
                tag = t.name if len(names) == 1 else f"{t.name}_cond-{cname}"
                _save_maps(settings, sub, ses, stream, tag, sel, _map_metrics(m, len(names)), ref)
                col.metric(stream, ses, t.name, "voxel", int(sel.sum()), {k: np.nanmedian(m[k]) for k in METRICS},
                           **fit, condition=cname)
            else:
                Y = np.stack([resp(g, cname) for g in gg], 1) * bb      # (n_t, n_vox)
                mean = np.nanmean(Y, 1)
                col.curve(stream, ses, t.name, t.aggregation, times, mean, _sem(Y), condition=cname)
                col.metric(stream, ses, t.name, t.aggregation, int(sel.sum()), hrf_metrics(times, mean, dsum),
                           **fit, condition=cname)
    reg_p = result_path(settings, "twostage", sub, ses, f"{source}regions", "tsv", create=False)
    if reg_p.exists():
        for _, row in pd.read_csv(reg_p, sep="\t").iterrows():
            u = resp(int(row.hrf_id) - 1, row.condition)
            curve = u * row.beta
            col.curve(stream, ses, row.target, "average_before", times, curve, np.abs(u * row.beta_loro_sd),
                      condition=row.condition)
            col.metric(stream, ses, row.target, "average_before", int(row.n_voxels), hrf_metrics(times, curve, dsum),
                       r2=float(row.r2), cvr2=float(row.cvr2), condition=row.condition)


def _summarize_hrftask(settings, sub, ses, targets, col: _Collector):
    """HRF-task FIR response averaged over each region target's voxels (stream 'hrftask_fir', condition 'stim').

    For the target task of the two-stage fit (CTS): the HRF shape of exactly the voxels its results come from,
    per session, e.g. to relate dose effects on CTS to dose effects on the HRF.
    """
    from .config import select_task

    hsettings = select_task(settings, settings["twostage"]["hrf_task"])
    meta_p = result_path(hsettings, "fir", sub, ses, "fir", "json", create=False)
    betas_p = result_path(hsettings, "fir", sub, ses, "betas", create=False)
    if not (meta_p.exists() and betas_p.exists()):
        log.warning("%s %s: no HRF-task FIR outputs for the hrftask_fir stream", sub, ses)
        return
    times = np.array(json.loads(meta_p.read_text())["times"])
    betas = _load(betas_p)[..., : len(times)]                                 # first (only) HRF condition
    fitmask = _load(result_path(hsettings, "fir", sub, ses, "fitmask", create=False)) > 0
    dt = settings["summary"]["upsample_dt"]
    cname = (list(hsettings["data"]["conditions"]) or ["stim"])[0]
    for t in targets:
        if t.aggregation == "voxel":
            continue
        sel = t.mask & fitmask
        if not sel.any():
            continue
        Y = betas[sel].T
        mean = Y.mean(1)
        col.curve("hrftask_fir", ses, t.name, t.aggregation, times, mean, _sem(Y), condition=cname)
        col.metric("hrftask_fir", ses, t.name, t.aggregation, int(sel.sum()), hrf_metrics(times, mean, dt),
                   condition=cname)


def summarize_subject(settings: dict, sub) -> tuple[pd.DataFrame, pd.DataFrame]:
    from .masks import load_session_masks
    from .targets import Context, resolve_targets

    global EARLY_WINDOW, AUC10_WINDOW
    EARLY_WINDOW = tuple(settings["summary"].get("early_window_s", EARLY_WINDOW))
    AUC10_WINDOW = tuple(settings["summary"].get("auc10_window_s", AUC10_WINDOW))
    sub = sub_label(sub, settings)
    col = _Collector(sub)
    epochs = []
    for _, ses in discover_sessions(settings, [sub]):
        sess = io.load_session(settings, sub, ses)
        ctx = Context(settings, sub, ses, sess.ref_img, load_session_masks(settings, sub, ses))
        targets, _ = resolve_targets(ctx)
        _save_selections(settings, sub, ses, targets, ctx)
        _summarize_fir(settings, sub, ses, targets, sess.ref_img, col)
        _summarize_glmsingle(settings, sub, ses, targets, sess.ref_img, col)
        joint = settings.get("joint") or {}
        task = settings["data"]["task"]
        if task in joint.get("tasks", []):
            from .config import condition_names, select_task

            _summarize_glmsingle(settings, sub, ses, targets, sess.ref_img, col, stream="glmsingle_joint",
                                 gsettings=select_task(settings, joint.get("name", "HRFCTS")),
                                 only=condition_names(settings))
        if task == (settings.get("twostage") or {}).get("target_task"):
            for source in settings["twostage"].get("sources", []):
                _summarize_twostage(settings, sub, ses, targets, sess.ref_img, col, source)
            _summarize_hrftask(settings, sub, ses, targets, col)
        ep = result_path(settings, "fir", sub, ses, "epochs", "tsv", create=False)
        if ep.exists():
            epochs.append(pd.read_csv(ep, sep="\t").assign(ses=ses))

    d = out_dir(settings, "summary", sub)
    # fixed columns so the tables are readable (with a header) even when empty
    tc = pd.DataFrame(col.tc, columns=TC_COLUMNS)
    mt = pd.DataFrame(col.metrics)
    mt = mt.reindex(columns=MT_COLUMNS + [c for c in mt.columns if c not in MT_COLUMNS])
    if tc.empty:
        log.warning("%s: no region-target time courses. Are any targets with aggregation average_before/"
                    "average_after defined in settings.yml, and do their ROIs/metrics resolve?", sub)
    tc.to_csv(d / f"{file_prefix(settings, sub)}_desc-timecourses.tsv", sep="\t", index=False)
    mt.to_csv(d / f"{file_prefix(settings, sub)}_desc-metrics.tsv", sep="\t", index=False)
    log.info("%s: %d timecourse rows, %d metric rows", sub, len(tc), len(mt))
    if settings["summary"].get("plots", True) and len(tc):
        from .plotting import plot_target_curves

        from .config import condition_names
        from .group import plot_duration_response, plot_task_conditions

        ep_df = pd.concat(epochs) if epochs else None
        fig_dir = out_dir(settings, "figures", sub)
        names = [c for c in condition_names(settings) if c in set(tc.condition)]
        focus = (settings.get("group") or {}).get("focus_condition") or names[-1]
        pre = file_prefix(settings, sub)
        for target, df in tc.groupby("target"):
            plot_target_curves(df, None if ep_df is None else ep_df[ep_df.target == target],
                               fig_dir / f"{pre}_target-{target}_hrf.png",
                               title=f"{sub} {target}" + (f" [{focus}]" if len(names) > 1 else ""), focus=focus)
            if len(names) > 1:
                plot_task_conditions(df, mt[mt.target == target], target, names,
                                     fig_dir / f"{pre}_target-{target}_conditions.png", title=f"{sub} {target}")
                plot_duration_response(mt, target, settings, fig_dir / f"{pre}_target-{target}_duration.png",
                                       title=f"{sub} {target} (mean over sessions)")
    return tc, mt
