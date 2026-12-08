"""GLMsingle for one session, with the eroded WM+CSF mask as the GLMdenoise noise pool.

No aCompCor regressors are passed. Instead the FreeSurfer WM+CSF mask *replaces* GLMsingle's own noise pool
(by default: bright voxels with low ON/OFF R2). Mechanism, see glmsingle.py ("figure out the noise pool"):

    noisepool = bright * badR2 * brainexclude

so ``brainexclude`` actually acts as an *include* mask (despite its name and docstring), ``brainthresh = [99, 0]``
makes every voxel with a positive mean "bright", and ``brainR2 = 101`` makes every voxel pass the R2 criterion
(or ``glmsingle.noise_pool_r2_cut`` to also drop task-responsive WM/CSF voxels). GLMsingle tests the option with
``if not params['brainexclude']``, which raises for numpy arrays, so the mask is wrapped in ``_IncludeMask``.
The saved noise pool is checked against the mask after fitting.

``average_before`` region targets are appended as extra pseudo-voxels (mean raw signal over the ROI) so they
get exactly the same HRF-library selection, GLMdenoise regressors and ridge regression as real voxels.
"""

from __future__ import annotations

import contextlib
import json
import logging

import numpy as np
import pandas as pd

from . import io
from .config import condition_names, file_prefix, out_dir, result_path

log = logging.getLogger(__name__)


class _IncludeMask(np.ndarray):
    """ndarray whose truth value is True (see module docstring)."""

    def __bool__(self):
        return True


def hrf_library(stimdur: float, dt: float, tr: float) -> tuple[np.ndarray, np.ndarray]:
    """GLMsingle's 20-HRF library sampled at ``dt``, scaled as GLMsingle scales it at TR resolution.

    GLMsingle normalises each library HRF to peak 1 at TR sampling, so betas are in units of that peak.
    Returns times (n_t,) and library (20, n_t).
    """
    from glmsingle.hrf.gethrf import getcanonicalhrflibrary

    fine = getcanonicalhrflibrary(stimdur, dt)
    step = tr / dt
    if abs(step - round(step)) > 1e-6:
        raise ValueError("summary.upsample_dt must divide the TR")
    tr_max = fine[:, :: int(round(step))].max(1, keepdims=True)
    return np.arange(fine.shape[1]) * dt, fine / tr_max


def run_glmsingle(settings: dict, sub, ses, overwrite: bool = False, target_names=None,
                  regions_only: bool = False) -> None:
    """``regions_only``: fit only the noise-pool (WM/CSF) voxels + the region pseudo-voxels, with the number of
    GLMdenoise PCs fixed to the one the full (voxelwise) fit chose (``pcstop = -pcnum``). Noise regressors, HRF
    selection and ridge fraction of a pseudo-voxel are then those of the full fit, at a fraction of the time. Writes
    only the regions table (voxel maps of the full fit are left untouched)."""
    from glmsingle.glmsingle import GLM_single

    from .masks import load_session_masks
    from .targets import Context, average_timeseries, resolve_targets

    g, d = settings["glmsingle"], settings["data"]
    out_hrf = result_path(settings, "glmsingle", sub, ses, "hrfindex")
    if out_hrf.exists() and not overwrite and not regions_only:
        log.info("GLMsingle outputs exist for %s %s, skipping (use --overwrite)", sub, ses)
        return

    sess = io.load_session(settings, sub, ses)
    masks = load_session_masks(settings, sub, ses)
    brain, wmcsf = masks["brain"], masks["wmcsf"]
    ctx = Context(settings, sess.sub, sess.ses, sess.ref_img, masks)
    fit_mask = ctx.named_mask(g.get("fit_mask", "brain"))
    if fit_mask is None:
        raise FileNotFoundError(f"glmsingle.fit_mask {g.get('fit_mask')!r} not found")
    fit_mask = fit_mask & brain
    pcstop = None
    if regions_only:
        if g["noise_pool"] != "wmcsf":
            raise ValueError("regions_only needs glmsingle.noise_pool: wmcsf (the pool must not depend on the fit)")
        meta_p = result_path(settings, "glmsingle", sub, ses, "glmsingle", "json", create=False)
        if not meta_p.exists():
            raise FileNotFoundError(f"{meta_p} missing: regions_only reuses the number of GLMdenoise PCs of the full "
                                    f"fit (run glmsingle without --regions-only first)")
        pcstop = -int(json.loads(meta_p.read_text())["pcnum"])
        fit_mask = wmcsf & brain
        log.info("regions only: %d noise-pool voxels + region pseudo-voxels, %d GLMdenoise PCs (from the full fit)",
                 int(fit_mask.sum()), -pcstop)
    if g["noise_pool"] == "wmcsf" and (wmcsf & ~fit_mask).any():
        log.warning("%d WM/CSF voxels lie outside glmsingle.fit_mask and cannot enter the noise pool",
                    int((wmcsf & ~fit_mask).sum()))

    targets, _ = resolve_targets(ctx, aggregations=("average_before",), names=target_names)

    data, n_vox = [], int(fit_mask.sum())
    for p in sess.bold_paths:
        log.info("loading %s", p.name)
        y_brain = io.load_masked(p, brain)                       # raw signal; GLMsingle does its own PSC
        y = np.hstack([y_brain[:, fit_mask[brain]], average_timeseries(y_brain, brain, targets)])
        # 2D (voxels x time): GLMsingle treats it as non-volumetric and skips its slice-image figures, which would
        # be meaningless for a voxel list (we make proper map figures from the NIfTIs instead)
        data.append(np.ascontiguousarray(y.T, dtype=np.float32))
    n_total = data[0].shape[0]
    names = condition_names(settings)
    drop = set(d.get("glmsingle_drop") or [])
    keep = [k for k, c in enumerate(names) if c not in drop]
    names = [names[k] for k in keep]
    design = [dm[:, keep].astype(float) for dm in sess.designs]
    if drop:
        log.info("GLMsingle conditions: %s (dropped: %s)", names, sorted(drop))
    # condition of each single trial, in GLMsingle's order (runs, then volumes; one condition per volume)
    trial_cond = []
    for dm in design:
        for row in dm:
            hit = np.flatnonzero(row)
            if len(hit) > 1:
                raise ValueError("two conditions share an onset volume, which GLMsingle does not allow")
            if len(hit):
                trial_cond.append(int(hit[0]))
    trial_cond = np.asarray(trial_cond)

    opt = {
        "wantlibrary": g["wantlibrary"], "wantglmdenoise": g["wantglmdenoise"], "wantfracridge": g["wantfracridge"],
        "n_pcs": g.get("n_pcs", 10),
        "wantfileoutputs": [0, 0, 0, 1], "wantmemoryoutputs": [0, 1, 1, 1],
    }
    if pcstop is not None:
        opt["pcstop"] = pcstop
    pool = None
    if g["noise_pool"] == "wmcsf":
        pool = np.zeros(n_total, bool)
        pool[:n_vox] = wmcsf[fit_mask]
        opt["brainexclude"] = pool.reshape(n_total, 1, 1).view(_IncludeMask)
        opt["brainthresh"] = [99, 0]
        cut = g.get("noise_pool_r2_cut")
        opt["brainR2"] = 101 if cut is None else float(cut)
        log.info("noise pool: %d WM/CSF voxels (R2 cut: %s)", int(pool.sum()), cut)
    elif g["noise_pool"] != "default":
        raise ValueError(f"Unknown glmsingle.noise_pool {g['noise_pool']!r}")

    session_dir = out_dir(settings, "glmsingle", sub, ses)
    raw_dir = session_dir / f"glmsingle_raw_task-{d['task']}{'_regions' if regions_only else ''}"   # wiped by GLMsingle
    fig_dir = (out_dir(settings, "figures", sub) / f"{file_prefix(settings, sub, ses)}_glmsingle"
               if g.get("save_figures", True) and not regions_only else None)   # GLMsingle wipes this folder too
    # GLMsingle creates/wipes ./GLMestimatesingletrial* in the working directory when no folder is given;
    # run it from the session folder so parallel jobs never share a working directory
    with contextlib.chdir(session_dir):
        results = GLM_single(opt).fit(design, data, d["stimdur"], d["tr"], outputdir=str(raw_dir),
                                      figuredir=None if fig_dir is None else str(fig_dir))
    typed = results["typed"]

    def flat(res, key):
        return np.asarray(res[key]).reshape(n_total, -1)

    hrf_idx, r2, betas, meanvol = (flat(typed, "HRFindex")[:, 0], flat(typed, "R2")[:, 0], flat(typed, "betasmd"),
                                   flat(typed, "meanvol")[:, 0])

    if pool is not None and g["wantglmdenoise"]:
        saved = np.asarray(typed["noisepool"]).reshape(-1).astype(bool)
        if g.get("noise_pool_r2_cut") is None:
            ok = np.array_equal(saved, pool)        # exactly the WM/CSF mask
        else:
            ok = not (saved & ~pool).any()          # a subset of it
        if not ok:
            raise RuntimeError(f"GLMsingle noise pool does not match the WM/CSF mask "
                               f"({int((saved != pool).sum())} voxels differ)")
        log.info("noise pool check passed (%d voxels), %s GLMdenoise PCs", int(saved.sum()), typed.get("pcnum"))

    vox = slice(0, n_vox)

    def save(desc, vals, fill=np.nan):
        io.save_nifti(vals, fit_mask, sess.ref_img, result_path(settings, "glmsingle", sub, ses, desc), fill=fill)

    if betas.shape[1] != len(trial_cond):
        raise RuntimeError(f"{betas.shape[1]} GLMsingle betas but {len(trial_cond)} trials in the design")
    if not regions_only:      # voxel maps (the region-only fit leaves those of the full fit untouched)
        # type D (final model). hrfindex is 1-based (0 = outside the fit mask)
        save("hrfindex", hrf_idx[vox] + 1, 0)
        save("r2", r2[vox])
        cond_betas = np.stack([betas[:, trial_cond == c].mean(1) for c in range(len(names))], 1)   # (V, n_cond)
        save("meanbeta", betas[vox].mean(1))
        save("condbetas", cond_betas[vox] if len(names) > 1 else cond_betas[vox, 0])
        save("meanvol", meanvol[vox], 0)
        save("betas", betas[vox], 0)
        save("hrfindexrun", flat(typed, "HRFindexrun")[vox] + 1, 0)   # per run (one volume per run)
        save("r2run", flat(typed, "R2run")[vox])                      # per run
        if "FRACvalue" in typed and typed["FRACvalue"] is not None:
            save("fracvalue", flat(typed, "FRACvalue")[vox, 0])       # chosen ridge fraction (1 = no shrinkage)
        # mean betas without ridge, for comparison with FIR's least-squares amplitudes
        for key, desc in (("typeb", "meanbetaTypeB"), ("typec", "meanbetaTypeC")):
            if key in results:
                save(desc, flat(results[key], "betasmd")[vox].mean(1))
        if pool is not None:
            save("noisepool", pool[vox].astype(np.float32), 0)

        meta = {"runs": sess.runs, "bold": [p.name for p in sess.bold_paths], "conditions": names,
                "n_trials_per_condition": {c: int((trial_cond == k).sum()) for k, c in enumerate(names)},
                "stimdur": d["stimdur"], "n_trials": int(betas.shape[1]), "pcnum": int(np.asarray(typed["pcnum"]).item()),
                "noise_pool": g["noise_pool"], "noise_pool_voxels": None if pool is None else int(pool.sum()),
                "hrfindex": "1-based index into glmsingle getcanonicalhrflibrary(stimdur, tr)", "glmsingle": g}
        result_path(settings, "glmsingle", sub, ses, "glmsingle", "json").write_text(json.dumps(meta, indent=2, default=str))

    if targets:
        rows = []
        for j, t in enumerate(targets):
            k = n_vox + j
            for c, cname in enumerate(names):
                b = betas[k, trial_cond == c]
                rows.append({"target": t.name, "condition": cname, "n_voxels": t.n_voxels,
                             "hrfindex": int(hrf_idx[k]) + 1, "r2": r2[k], "n_trials": len(b), "meanbeta": b.mean(),
                             "sembeta": b.std(ddof=1) / np.sqrt(len(b)) if len(b) > 1 else np.nan,
                             "hrfindex_runs": ",".join(str(int(i) + 1) for i in flat(typed, "HRFindexrun")[k])})
        pd.DataFrame(rows).to_csv(result_path(settings, "glmsingle", sub, ses, "regions", "tsv"), sep="\t", index=False)

    if fig_dir is not None:
        from .plotting import plot_glmsingle_maps

        plot_glmsingle_maps(settings, sub, ses, fig_dir)
    if not g.get("keep_raw", False):
        for f in ("TYPED_FITHRF_GLMDENOISE_RR.npy", "RUNWISEFIR.npy"):  # everything needed is extracted above
            (raw_dir / f).unlink(missing_ok=True)
    log.info("GLMsingle done for %s %s (median R2 %.2f)", sess.sub, sess.ses, np.nanmedian(r2[vox]))



def r2_masks(settings: dict, sub) -> list:
    """Binary masks of GLMsingle type-D R2 > glmsingle.r2mask_thr (%) per fit and session (see r2masks.py)."""
    from .r2masks import threshold_masks

    return threshold_masks(settings, sub, "glmsingle")
