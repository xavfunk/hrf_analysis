"""Two-stage fit: per-voxel HRF from the HRF task, then a fixed-HRF GLM of the target task (e.g. CTS).

Stage 1, the HRF of each voxel, as an impulse response h (unit integral), from one of two sources:

- ``glmsingle``: the library index GLMsingle chose for the voxel in the HRF-task fit. h is that library HRF at a
  near-zero stimulus duration (GLMsingle's library family, evaluated as an impulse response).
- ``fir``: a double gamma fitted to the voxel's HRF-task FIR (a response to the 1.6 s stimulus) by grid search over
  peak delay, dispersion and undershoot ratio (correlation, amplitude free). Voxels whose best fit has
  r^2 < ``twostage.fir_fit_r2_min`` get the most common shape of the well-fit voxels.

Stage 2: for every condition, the event's actual pulses (conditions without pulses, e.g. the null trial dur_0: a
nominal ``twostage.null_event_s`` event at trial onset) (``tasks.<task>.conditions``, e.g. two 133 ms pulses for
isi_64) are convolved with h and sampled at the volumes. With the same nuisance model as FIR (per-run intercept,
DCT drift, aCompCor), OLS gives one gain per condition. Voxels are grouped by HRF shape so each group shares a
design. R2 / LORO-cvR2 as in the FIR stream (partial, beyond nuisance).

Units: h has unit integral and the regressor of a pulse lasting d seconds has area d, so ``beta`` is a gain in
% signal change per second of stimulation. The predicted response of a condition is beta x (pulses * h). Its area
(AUC) is beta x total pulse duration. A sub-linear temporal summation shows as gains falling with duration.
"""

from __future__ import annotations

import json
import logging
from functools import lru_cache

import nibabel as nib
import numpy as np
import pandas as pd

from . import io
from .config import condition_names, result_path, select_task

log = logging.getLogger(__name__)

HRF_LENGTH = 32.0  # s


# ---------------------------------------------------------------------------
# HRF banks (impulse responses, unit integral, sampled at dt)
# ---------------------------------------------------------------------------
def glmsingle_bank(dt: float) -> np.ndarray:
    """GLMsingle's 20 library HRFs as impulse responses (stimulus duration = dt), unit integral. (20, n_t)"""
    from glmsingle.hrf.gethrf import getcanonicalhrflibrary

    lib = getcanonicalhrflibrary(dt, dt)[:, : int(round(HRF_LENGTH / dt))]
    return lib / (lib.sum(1, keepdims=True) * dt)


@lru_cache(maxsize=4)
def _gamma_grid(dt: float):
    from nilearn.glm.first_level.hemodynamic_models import _gamma_difference_hrf

    params, bank = [], []
    for delay in np.arange(3.0, 9.01, 0.25):
        for disp in (0.6, 0.8, 1.0, 1.2, 1.4):
            for ratio in (0.0, 0.1, 0.2, 0.35):
                h = _gamma_difference_hrf(dt, oversampling=1, time_length=HRF_LENGTH, onset=0.0, delay=delay,
                                          undershoot=delay + 10.0, dispersion=disp, u_dispersion=1.0, ratio=ratio)
                bank.append(h / (h.sum() * dt))
                params.append((delay, disp, ratio))
    return np.array(params), np.array(bank)


def gamma_bank(dt: float) -> tuple[np.ndarray, np.ndarray]:
    """Double-gamma grid: params (n, 3: peak delay, dispersion, undershoot ratio) and impulse HRFs (n, n_t)."""
    return _gamma_grid(round(dt, 6))


def add_box(stim: np.ndarray, t0: float, t1: float, dt: float) -> None:
    """Add a unit box [t0, t1) to ``stim`` (bins of width dt), weighting each bin by the fraction it covers.

    The box area is exact (t1 - t0) at any dt. Rounding to whole bins would make e.g. a 17 ms pulse a 50 ms box at
    dt = 50 ms, and inflate its regressor 3x.
    """
    a, b = t0 / dt, t1 / dt
    i0, i1 = int(np.floor(a)), int(np.ceil(b))
    for i in range(max(i0, 0), min(i1, len(stim))):
        stim[i] += max(0.0, min(b, i + 1) - max(a, i))


def pulse_response(h: np.ndarray, pulses, dt: float, n_t: int | None = None) -> np.ndarray:
    """Response to one event (pulses = [[onset, duration], ...]) for impulse HRF(s) h (..., n_t)."""
    n_t = n_t or h.shape[-1]
    stim = np.zeros(n_t)
    for on, dur in pulses:
        add_box(stim, on, on + dur, dt)
    h2 = np.atleast_2d(h)
    out = np.array([np.convolve(stim, hh)[:n_t] * dt for hh in h2])
    return out[0] if h.ndim == 1 else out


def fit_fir_shapes(times: np.ndarray, Y: np.ndarray, dt: float, stimdur: float, chunk: int = 50000):
    """Best double-gamma (index into gamma_bank) for FIR responses Y (n_bins, n) to a ``stimdur`` stimulus.

    Returns (index (n,), r^2 of the best shape (n,)). Only bins at t >= 0 are used.
    """
    _, bank = gamma_bank(dt)
    pred_fine = pulse_response(bank, [[0.0, stimdur]], dt)                    # (G, n_t)
    tf = np.arange(pred_fine.shape[1]) * dt
    use = times >= 0
    P = np.array([np.interp(times[use], tf, p) for p in pred_fine])           # (G, n_bins_used)
    P = P - P.mean(1, keepdims=True)
    P /= np.linalg.norm(P, axis=1, keepdims=True)
    idx, r2 = np.empty(Y.shape[1], int), np.empty(Y.shape[1])
    for i in range(0, Y.shape[1], chunk):
        y = Y[use, i:i + chunk]
        y = y - y.mean(0, keepdims=True)
        y = y / np.maximum(np.linalg.norm(y, axis=0, keepdims=True), 1e-12)
        r = P @ y                                                             # correlations (G, n)
        best = r.argmax(0)                                                    # positive responses only
        idx[i:i + chunk] = best
        r2[i:i + chunk] = np.where(r[best, np.arange(r.shape[1])] > 0, r[best, np.arange(r.shape[1])] ** 2, 0.0)
    return idx, r2


# ---------------------------------------------------------------------------
# Stage 1: per-voxel HRF ids
# ---------------------------------------------------------------------------
def _load(path) -> np.ndarray:
    return np.asanyarray(nib.load(path).dataobj, dtype=np.float32)


def hrf_ids(settings: dict, sub, ses, source: str, brain: np.ndarray, targets) -> dict:
    """HRF id per brain voxel (brain-mask order) and per average_before target, plus the bank used."""
    ts = settings["twostage"]
    hsettings = select_task(settings, ts["hrf_task"])
    dt = ts["dt"]
    if source == "glmsingle":
        p = result_path(hsettings, "glmsingle", sub, ses, "hrfindex", create=False)
        if not p.exists():
            raise FileNotFoundError(f"{p} missing: run glmsingle for task {ts['hrf_task']} first")
        idx = _load(p).astype(int)[brain] - 1                                 # -1 = outside the HRF-task fit mask
        fallback = int(np.bincount(idx[idx >= 0]).argmax())
        vox = np.where(idx >= 0, idx, fallback)
        reg = {}
        for t in targets:
            ii = idx[t.mask[brain]]
            ii = ii[ii >= 0]
            reg[t.name] = int(np.bincount(ii).argmax()) if len(ii) else fallback
        return {"vox": vox, "regions": reg, "bank": glmsingle_bank(dt), "fit_r2": None,
                "params": np.arange(1, 21)[:, None]}
    if source == "fir":
        p = result_path(hsettings, "fir", sub, ses, "betas", create=False)
        if not p.exists():
            raise FileNotFoundError(f"{p} missing: run fir for task {ts['hrf_task']} first")
        meta = json.loads(result_path(hsettings, "fir", sub, ses, "fir", "json", create=False).read_text())
        times = np.array(meta["times"])
        stimdur = hsettings["data"]["stimdur"]
        betas = _load(p)[brain][:, : len(times)].T                            # first condition, (n_bins, n_brain)
        idx, r2 = fit_fir_shapes(times, betas, dt, stimdur)
        good = r2 >= ts.get("fir_fit_r2_min", 0.0)
        fallback = int(np.bincount(idx[good & (r2 > 0)]).argmax()) if (good & (r2 > 0)).any() else 0
        vox = np.where(good & (r2 > 0), idx, fallback)
        reg = {}
        for t in targets:
            mean_fir = betas[:, t.mask[brain]].mean(1, keepdims=True)
            ri, rr = fit_fir_shapes(times, mean_fir, dt, stimdur)
            reg[t.name] = int(ri[0]) if rr[0] > 0 else fallback
        params, bank = gamma_bank(dt)
        return {"vox": vox, "regions": reg, "bank": bank, "fit_r2": r2, "params": params}
    raise ValueError(f"unknown twostage source {source!r}")


# ---------------------------------------------------------------------------
# Stage 2: fixed-HRF GLM
# ---------------------------------------------------------------------------
def condition_regressors(sess: io.Session, settings: dict, h: np.ndarray, names: list[str], pulses: dict,
                         dt: float) -> list[np.ndarray]:
    """Per run (T_r, n_cond) regressors for impulse HRF h; event onsets from the (TR-locked) design."""
    tr, shift = settings["data"]["tr"], settings["data"].get("onset_shift_s", 0.0)
    all_names = condition_names(settings)
    out = []
    for dm in sess.designs:
        T = dm.shape[0]
        n_fine = int(round(T * tr / dt)) + len(h)
        X = np.zeros((T, len(names)))
        for j, c in enumerate(names):
            stim = np.zeros(n_fine)
            for row in np.flatnonzero(dm[:, all_names.index(c)]):
                t0 = row * tr + shift
                for on, dur in pulses[c]:
                    add_box(stim, t0 + on, t0 + on + dur, dt)
            resp = np.convolve(stim, h)[:n_fine] * dt
            X[:, j] = resp[np.round(np.arange(T) * tr / dt).astype(int)]
        out.append(X)
    return out


def _design_for(reg_runs: list[np.ndarray], nuis: list[np.ndarray]):
    """Design object compatible with fir.fit: condition regressors first, block-diagonal nuisance."""
    from .fir import Design

    T = sum(r.shape[0] for r in reg_runs)
    nc = reg_runs[0].shape[1]
    p_n = sum(n.shape[1] for n in nuis)
    X = np.zeros((T, nc + p_n))
    X[:, :nc] = np.vstack(reg_runs)
    run_idx = np.concatenate([np.full(r.shape[0], k) for k, r in enumerate(reg_runs)])
    col, cols = nc, []
    for k, n in enumerate(nuis):
        X[run_idx == k, col:col + n.shape[1]] = n
        cols.append(np.arange(col, col + n.shape[1]))
        col += n.shape[1]
    return Design(X, nc, run_idx, cols, np.array([]), nc)


def nuisance_runs(settings: dict, sess: io.Session, sub, ses) -> list[np.ndarray]:
    """Nuisance per run, as in the FIR stream (intercept, DCT drift, aCompCor; in-model; optional orthogonalisation
    of the confounds against the canonical regressor)."""
    from .confounds import canonical_regressor, dct_basis, load_confounds, orthogonalize

    d, c = settings["data"], settings["confounds"]
    confs = [load_confounds(settings, sub, ses, r) for r in sess.runs] if c.get("n_acompcor", 0) else None
    nuis = []
    for k, dm in enumerate(sess.designs):
        n = dm.shape[0]
        conf = confs[k] if confs is not None else np.zeros((n, 0))
        if c.get("orthogonalize", "none") == "canonical":
            conf = orthogonalize(conf, canonical_regressor(dm, d["tr"])[:, None])
        nuis.append(np.column_stack([np.ones(n), dct_basis(n, d["tr"], c["highpass_hz"]), conf]))
    return nuis


def condition_setup(settings: dict) -> tuple[list[str], dict, dict]:
    """Two-stage conditions (null conditions as a nominal event), their modelled pulses and true durations."""
    d, ts = settings["data"], settings["twostage"]
    null_s = ts.get("null_event_s", 0.05)
    names = [n for n in condition_names(settings) if d["conditions"][n] or null_s]
    pulses = {n: d["conditions"][n] or [[0.0, float(null_s)]] for n in names}
    durations = {n: float(sum(p[1] for p in d["conditions"][n])) for n in names}
    return names, pulses, durations


def run_twostage(settings: dict, sub, ses, overwrite: bool = False, sources=None, regions_only: bool = False) -> None:
    """``regions_only``: only the average_before region targets (regions table); voxel maps are left untouched."""
    from .confounds import canonical_regressor, dct_basis, load_confounds, orthogonalize
    from .fir import fit, load_session_data
    from .masks import load_session_masks
    from .targets import Context, average_timeseries, resolve_targets

    ts, d, c = settings["twostage"], settings["data"], settings["confounds"]
    if d["task"] != ts["target_task"]:
        raise ValueError(f"twostage runs on task {ts['target_task']} (use --task {ts['target_task']})")
    sources = sources or ts["sources"]
    dt = ts["dt"]
    null_s = ts.get("null_event_s", 0.05)
    names = [n for n in condition_names(settings) if d["conditions"][n] or null_s]
    # conditions without pulses (dur_0, null trials) are modelled as a short nominal event at trial onset
    # (twostage.null_event_s; null = leave them out): their gain measures any response to the empty trial
    pulses = {n: d["conditions"][n] or [[0.0, float(null_s)]] for n in names}
    null_conds = [n for n in names if not d["conditions"][n]]
    durations = {n: float(sum(p[1] for p in d["conditions"][n])) for n in names}     # true durations (0 for null)

    sess = io.load_session(settings, sub, ses)
    masks = load_session_masks(settings, sub, ses)
    brain = masks["brain"]
    ctx = Context(settings, sess.sub, sess.ses, sess.ref_img, masks)
    targets, _ = resolve_targets(ctx, aggregations=("average_before",))

    nuis = nuisance_runs(settings, sess, sub, ses)

    y = None
    for source in sources:
        out_b = result_path(settings, "twostage", sub, ses, f"{source}betas")
        if out_b.exists() and not overwrite and not regions_only:
            log.info("two-stage (%s) exists for %s %s, skipping (use --overwrite)", source, sub, ses)
            continue
        if y is None:
            y = np.vstack(load_session_data(settings, sess, brain))           # PSC, (T, n_brain)
        ids = hrf_ids(settings, sub, ses, source, brain, targets)
        bank = ids["bank"]
        if regions_only:
            _twostage_regions(settings, sub, ses, source, sess, y, brain, targets, ids, names, pulses, durations, dt,
                              nuis)
            continue
        V = y.shape[1]
        res = {k: np.full((len(names), V) if k == "betas" else V, np.nan, np.float32) for k in ("betas", "r2", "cvr2")}
        groups = np.unique(ids["vox"])
        log.info("two-stage (%s): %d voxels in %d HRF groups, conditions %s", source, V, len(groups), names)
        for g in groups:
            sel = np.flatnonzero(ids["vox"] == g)
            design = _design_for(condition_regressors(sess, settings, bank[g], names, pulses, dt), nuis)
            for i in range(0, len(sel), settings["fir"]["voxel_chunk"]):
                cols = sel[i:i + settings["fir"]["voxel_chunk"]]
                r = fit(design, y[:, cols])
                res["betas"][:, cols], res["r2"][cols], res["cvr2"][cols] = r["betas"], r["r2"], r["cvr2"]
        io.save_nifti(res["betas"].T, brain, sess.ref_img, out_b, fill=np.nan)
        io.save_nifti(res["r2"], brain, sess.ref_img, result_path(settings, "twostage", sub, ses, f"{source}r2"),
                      fill=np.nan)
        io.save_nifti(res["cvr2"], brain, sess.ref_img,
                      result_path(settings, "twostage", sub, ses, f"{source}cvr2"), fill=np.nan)
        io.save_nifti(ids["vox"].astype(np.float32) + 1, brain, sess.ref_img,
                      result_path(settings, "twostage", sub, ses, f"{source}hrfid"))       # 1-based
        if ids["fit_r2"] is not None:
            io.save_nifti(ids["fit_r2"], brain, sess.ref_img,
                          result_path(settings, "twostage", sub, ses, f"{source}hrffitr2"), fill=np.nan)
        np.save(result_path(settings, "twostage", sub, ses, f"{source}hrfbank", "npy"), bank.astype(np.float32))
        meta = {"source": source, "hrf_task": ts["hrf_task"], "conditions": names, "pulses": pulses,
                "null_conditions": null_conds, "null_event_s": null_s,
                "durations_s": durations, "dt": dt, "hrf_params": np.asarray(ids["params"]).tolist(),
                "runs": sess.runs, "units": "beta = % signal change per second of stimulation (unit-integral HRF)"}
        result_path(settings, "twostage", sub, ses, f"{source}", "json").write_text(json.dumps(meta, indent=2))
        log.info("two-stage (%s) %s %s: median r2 %.3f, median cvr2 %.3f", source, sub, ses,
                 np.nanmedian(res["r2"]), np.nanmedian(res["cvr2"]))

        _twostage_regions(settings, sub, ses, source, sess, y, brain, targets, ids, names, pulses, durations, dt,
                          nuis)


def _twostage_regions(settings, sub, ses, source, sess, y, brain, targets, ids, names, pulses, durations, dt, nuis):
    """Fixed-HRF GLM of each average_before region target (shape fitted to the region-mean FIR) -> regions table."""
    from .fir import fit
    from .targets import average_timeseries

    bank = ids["bank"]
    if targets:
        y_reg = average_timeseries(y, brain, targets)
        rows = []
        for j, t in enumerate(targets):
            g = ids["regions"][t.name]
            design = _design_for(condition_regressors(sess, settings, bank[g], names, pulses, dt), nuis)
            r = fit(design, y_reg[:, [j]])
            folds = r["fold_betas"]
            for k, cname in enumerate(names):
                fb = folds[:, k, 0] if folds is not None else np.array([np.nan])
                rows.append({"target": t.name, "condition": cname, "n_voxels": t.n_voxels, "hrf_id": g + 1,
                             "beta": float(r["betas"][k, 0]), "beta_loro_sd": float(np.std(fb, ddof=1))
                             if len(fb) > 1 else np.nan, "duration_s": durations[cname],
                             "r2": float(r["r2"][0]), "cvr2": float(r["cvr2"][0])})
        pd.DataFrame(rows).to_csv(result_path(settings, "twostage", sub, ses, f"{source}regions", "tsv"),
                                  sep="\t", index=False)
