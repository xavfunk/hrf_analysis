"""FIR deconvolution (nideconv design, OLS fit) for one session.

Design = [FIR (shared over runs) | per-run block-diagonal nuisance: intercept, DCT drift, aCompCor].
nideconv builds the FIR basis per run, so events at the end of a run never spill into the next run.
The fit itself is plain OLS (identical to ``nideconv.ResponseFitter.fit``) so it can be chunked over
hundreds of thousands of voxels.

R2 is the partial R2 of the FIR part (variance explained beyond the nuisance model). cvR2 is the same quantity
for a left-out run (leave-one-run-out), with the held-out run's nuisance projected out of data and prediction.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import io
from .confounds import canonical_regressor, dct_basis, load_confounds, orthogonalize
from .config import condition_names, result_path
from .epochs import epoch_average

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Design
# ---------------------------------------------------------------------------
def n_bins(window, tr) -> int:
    n = (window[1] - window[0]) / tr
    if abs(n - round(n)) > 1e-6:
        raise ValueError(f"FIR window {window} is not a whole number of TRs ({tr} s)")
    return int(round(n))


def fir_times(window, tr) -> np.ndarray:
    return window[0] + np.arange(n_bins(window, tr)) * tr


def fir_basis_run(onsets: list[np.ndarray], n_vols: int, tr: float, window) -> np.ndarray:
    """FIR regressors for one run (n_vols, n_cond * n_bins), built with nideconv."""
    import nideconv

    rf = nideconv.ResponseFitter(input_signal=np.zeros((n_vols, 1)), sample_rate=1.0 / tr)
    nb = n_bins(window, tr)
    names = []
    for c, ons in enumerate(onsets):
        name = f"cond{c}"
        rf.add_event(name, onsets=np.asarray(ons, float), basis_set="fir", interval=list(window), n_regressors=nb)
        names.append(name)
    X = np.column_stack([rf.X[name].to_numpy() for name in names])
    if X.shape != (n_vols, nb * len(onsets)):
        raise RuntimeError(f"unexpected nideconv design shape {X.shape}")
    return X


@dataclass
class Design:
    X: np.ndarray            # (T, p)
    n_fir: int               # first n_fir columns are FIR
    run_idx: np.ndarray      # (T,) run index (0..n_runs-1)
    nuis_cols: list[np.ndarray]  # per run: column indices of its nuisance block
    times: np.ndarray
    n_cond: int
    preclean_nuisance: list[np.ndarray] | None = None  # per run (T_r, k) when strategy == preclean


def build_design(settings: dict, sess: io.Session, confounds: list[np.ndarray] | None) -> Design:
    d, c, f = settings["data"], settings["confounds"], settings["fir"]
    tr, window = d["tr"], f["window_s"]
    firs, drift, confs = [], [], []
    for r, dm in enumerate(sess.designs):
        n = dm.shape[0]
        X_fir = fir_basis_run(io.onsets_from_design(dm, tr, d.get("onset_shift_s", 0.0)), n, tr, window)
        conf = confounds[r] if confounds is not None else np.zeros((n, 0))
        mode = c.get("orthogonalize", "none")
        if mode == "canonical":
            conf = orthogonalize(conf, canonical_regressor(dm, tr)[:, None])
        elif mode == "fir_design":
            conf = orthogonalize(conf, X_fir)
        elif mode != "none":
            raise ValueError(f"Unknown confounds.orthogonalize {mode!r}")
        firs.append(X_fir)
        drift.append(np.column_stack([np.ones(n), dct_basis(n, tr, c["highpass_hz"])]))
        confs.append(conf)

    T = sum(x.shape[0] for x in firs)
    run_idx = np.concatenate([np.full(x.shape[0], r) for r, x in enumerate(firs)])
    strategy = c.get("strategy", "in_model")
    if strategy not in ("in_model", "preclean"):
        raise ValueError(f"Unknown confounds.strategy {strategy!r}")
    preclean = strategy == "preclean"
    # Intercept + drift always stay in the FIR model: regressing drift out before modelling the task removes
    # low-frequency task variance (~20 % peak loss in simulations). 'preclean' only pre-removes the confounds.
    blocks = drift if preclean else [np.column_stack([dr, cf]) for dr, cf in zip(drift, confs)]
    pre = [np.column_stack([np.ones(len(cf)), cf]) for cf in confs] if preclean else None
    p_n = sum(b.shape[1] for b in blocks)
    n_fir = firs[0].shape[1]
    X = np.zeros((T, n_fir + p_n))
    X[:, :n_fir] = np.vstack(firs)
    col, cols = n_fir, []
    for r, b in enumerate(blocks):
        rows = run_idx == r
        X[rows, col:col + b.shape[1]] = b
        cols.append(np.arange(col, col + b.shape[1]))
        col += b.shape[1]
    rank = np.linalg.matrix_rank(X)
    if rank < X.shape[1]:
        log.warning("FIR design is rank deficient (%d < %d columns)", rank, X.shape[1])
    return Design(X, n_fir, run_idx, cols, fir_times(window, tr), sess.designs[0].shape[1], preclean_nuisance=pre)


def preclean(y: np.ndarray, design: Design) -> np.ndarray:
    """Regress each run's confounds (+ intercept) out of y; returns residuals (mean 0 per run)."""
    out = np.empty_like(y)
    for r, N in enumerate(design.preclean_nuisance):
        rows = design.run_idx == r
        out[rows] = y[rows] - N @ (np.linalg.pinv(N) @ y[rows])
    return out


# ---------------------------------------------------------------------------
# Fitting
# ---------------------------------------------------------------------------
def _resid_proj(N: np.ndarray) -> np.ndarray:
    return np.eye(len(N)) - N @ np.linalg.pinv(N)


def _r2(resid: np.ndarray, ref: np.ndarray) -> np.ndarray:
    ss_tot = (ref ** 2).sum(0)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(ss_tot > 0, 1.0 - (resid ** 2).sum(0) / ss_tot, np.nan)


def fit(design: Design, y: np.ndarray, cv: bool = True) -> dict:
    """OLS fit for y (T, n_targets). Returns FIR betas (n_fir, n), r2, cvr2 and per-fold FIR betas."""
    X, nf = design.X, design.n_fir
    P = np.linalg.pinv(X)
    betas = P @ y
    resid = y - X @ betas
    N_all = X[:, nf:]
    y_n = _resid_proj(N_all) @ y  # data with nuisance removed
    out = {"betas": betas[:nf].astype(np.float32), "r2": _r2(resid, y_n).astype(np.float32)}

    runs = np.unique(design.run_idx)
    if cv and len(runs) > 1:
        cvr2, fold_betas = [], []
        for k in runs:
            train, test = design.run_idx != k, design.run_idx == k
            b = np.linalg.pinv(X[train]) @ y[train]  # held-out run's nuisance columns are all zero here
            fold_betas.append(b[:nf].astype(np.float32))
            R = _resid_proj(X[test][:, design.nuis_cols[k]])
            yt = R @ y[test]
            pred = R @ (X[test, :nf] @ b[:nf])
            cvr2.append(_r2(yt - pred, yt))
        out["cvr2"] = np.nanmean(np.stack(cvr2), 0).astype(np.float32)
        out["fold_betas"] = np.stack(fold_betas)  # (n_runs, n_fir, n)
    else:
        out["cvr2"] = np.full(y.shape[1], np.nan, np.float32)
        out["fold_betas"] = None
    return out


def fit_chunked(design: Design, y: np.ndarray, chunk: int) -> dict:
    parts = [fit(design, y[:, i:i + chunk]) for i in range(0, y.shape[1], chunk)]
    return {k: np.concatenate([p[k] for p in parts], axis=-1) if parts[0][k] is not None else None
            for k in ("betas", "r2", "cvr2", "fold_betas")}


# ---------------------------------------------------------------------------
# Session runner
# ---------------------------------------------------------------------------
def load_session_data(settings: dict, sess: io.Session, brain: np.ndarray) -> list[np.ndarray]:
    """PSC data per run, (T_r, n_brain_voxels)."""
    runs = []
    for p in sess.bold_paths:
        log.info("loading %s", p.name)
        runs.append(io.psc(io.load_masked(p, brain), settings["psc"]["method"]))
    return runs


def run_fir(settings: dict, sub, ses, overwrite: bool = False, target_names=None, skip_voxel: bool = False) -> None:
    from .masks import load_session_masks
    from .targets import Context, average_timeseries, resolve_targets

    out_betas = result_path(settings, "fir", sub, ses, "betas")
    sess = io.load_session(settings, sub, ses)
    masks = load_session_masks(settings, sub, ses)
    brain = masks["brain"]
    ctx = Context(settings, sess.sub, sess.ses, sess.ref_img, masks)

    confs = None
    if settings["confounds"].get("n_acompcor", 0):
        confs = [load_confounds(settings, sub, ses, r) for r in sess.runs]
    design = build_design(settings, sess, confs)
    log.info("%s %s: FIR design %s (%d FIR columns, %d runs, strategy=%s, orthogonalize=%s)",
             sess.sub, sess.ses, design.X.shape, design.n_fir, sess.n_runs,
             settings["confounds"]["strategy"], settings["confounds"]["orthogonalize"])
    np.save(result_path(settings, "fir", sub, ses, "design", "npy"), design.X.astype(np.float32))

    runs = load_session_data(settings, sess, brain)
    y = np.vstack(runs)
    if design.preclean_nuisance is not None:
        y = preclean(y, design)

    meta = {
        "times": design.times.tolist(), "n_cond": design.n_cond, "conditions": condition_names(settings),
        "tr": settings["data"]["tr"],
        "runs": sess.runs, "bold": [p.name for p in sess.bold_paths],
        "confounds": settings["confounds"], "fir": settings["fir"], "psc": settings["psc"],
    }
    result_path(settings, "fir", sub, ses, "fir", "json").write_text(json.dumps(meta, indent=2, default=str))

    # --- voxelwise -------------------------------------------------------
    if not skip_voxel and (overwrite or not out_betas.exists()):
        fit_name = settings["fir"].get("fit_mask", "brain")
        fit_mask = ctx.named_mask(fit_name)
        if fit_mask is None:
            raise FileNotFoundError(f"fir.fit_mask {fit_name!r} not found")
        fit_mask = fit_mask & brain
        sel = fit_mask[brain]
        log.info("voxelwise FIR on %d voxels (%s)", int(sel.sum()), fit_name)
        res = fit_chunked(design, y[:, sel], settings["fir"]["voxel_chunk"])
        io.save_nifti(res["betas"].T, fit_mask, sess.ref_img, out_betas)
        io.save_nifti(res["r2"], fit_mask, sess.ref_img, result_path(settings, "fir", sub, ses, "r2"), fill=np.nan)
        io.save_nifti(res["cvr2"], fit_mask, sess.ref_img, result_path(settings, "fir", sub, ses, "cvr2"), fill=np.nan)
        io.save_nifti(fit_mask.astype(np.float32)[fit_mask], fit_mask, sess.ref_img,
                      result_path(settings, "fir", sub, ses, "fitmask"))
        log.info("median r2 %.3f, median cvr2 %.3f", np.nanmedian(res["r2"]), np.nanmedian(res["cvr2"]))
    elif not skip_voxel:
        log.info("voxelwise FIR exists (%s), skipping; use --overwrite to refit", out_betas.name)

    # --- average_before region targets -----------------------------------
    targets, skipped = resolve_targets(ctx, aggregations=("average_before",), names=target_names)
    if not targets:
        return
    y_reg = average_timeseries(y, brain, targets)
    res = fit(design, y_reg)
    rows, metrics = [], []
    labels = _bin_labels(design, condition_names(settings))
    for j, t in enumerate(targets):
        for (cond, time), b in zip(labels, res["betas"][:, j]):
            rows.append({"target": t.name, "condition": cond, "time": time, "fold": "all", "beta": b})
        if res["fold_betas"] is not None:
            for k, run in enumerate(sess.runs):
                for (cond, time), b in zip(labels, res["fold_betas"][k, :, j]):
                    rows.append({"target": t.name, "condition": cond, "time": time,
                                 "fold": f"loro-run-{run:02d}", "beta": b})
        metrics.append({"target": t.name, "n_voxels": t.n_voxels, "r2": res["r2"][j], "cvr2": res["cvr2"][j]})
    pd.DataFrame(rows).to_csv(result_path(settings, "fir", sub, ses, "regions", "tsv"), sep="\t", index=False)
    pd.DataFrame(metrics).to_csv(result_path(settings, "fir", sub, ses, "regionmetrics", "tsv"), sep="\t", index=False)

    # epoch averages of the same region time series after removing the fitted nuisance (QC)
    B = np.linalg.pinv(design.X) @ y_reg
    y_clean = y_reg - design.X[:, design.n_fir:] @ B[design.n_fir:]
    ep_rows = []
    y_runs = np.split(y_clean, np.cumsum([r.shape[0] for r in runs])[:-1])
    for j, t in enumerate(targets):
        for c, cname in enumerate(condition_names(settings)):
            times, mean, sem, n = epoch_average([yr[:, j] for yr in y_runs], sess.designs, settings, condition=c)
            ep_rows += [{"target": t.name, "condition": cname, "time": tt, "mean": m, "sem": s, "n_epochs": n}
                        for tt, m, s in zip(times, mean, sem)]
    pd.DataFrame(ep_rows).to_csv(result_path(settings, "fir", sub, ses, "epochs", "tsv"), sep="\t", index=False)
    log.info("region FIR written for %s", [t.name for t in targets])


def _bin_labels(design: Design, names: list[str]) -> list[tuple[str, float]]:
    if len(names) != design.n_cond:
        raise ValueError(f"{design.n_cond} design conditions but {len(names)} condition names")
    return [(names[c], float(t)) for c in range(design.n_cond) for t in design.times]
