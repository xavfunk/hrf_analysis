"""Binary masks of well-fit voxels per fit and session, plus one mosaic figure per fit (rows: sessions).

- ``glmsingle``: type-D R2 (%) > ``glmsingle.r2mask_thr`` for every GLMsingle fit (each task and the joint fit).
- ``fir``: ``fir.r2mask_metric`` (``cvr2`` default: leave-one-run-out cross-validated R2; or ``r2``: in-sample partial
  R2, which has a high noise floor with many FIR parameters) > ``fir.r2mask_thr`` (fraction), for each task.
- ``twostage``: ``twostage.r2mask_metric`` (``cvr2`` default) > ``twostage.r2mask_thr``, for each HRF source
  (``twostage.sources``) of the target task (CTS).

Masks: ``<output>/<stream>/sub-XX/ses-YY/…task-<fit>_desc-<metric>gt<thr>mask.nii.gz``; figures in
``figures/sub-XX/sub-XX_<stream>_r2masks/``.
"""

from __future__ import annotations

import logging

import numpy as np

from .config import discover_sessions, out_dir, result_path, select_task, sub_label

log = logging.getLogger(__name__)


def threshold_masks(settings: dict, sub, stream: str) -> list:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import nibabel as nib
    from nibabel.affines import apply_affine
    from nilearn import plotting

    from .masks import mean_epi

    if stream == "glmsingle":
        metric, thr, unit = "r2", float(settings["glmsingle"].get("r2mask_thr", 2.0)), "%"
        fits = list((settings.get("tasks") or {}).keys())
        if (settings.get("joint") or {}).get("name"):
            fits.append(settings["joint"]["name"])
        label = "type-D R2"
    elif stream == "fir":
        metric = settings["fir"].get("r2mask_metric", "cvr2")
        thr, unit = float(settings["fir"].get("r2mask_thr", 0.02)), ""
        fits = list((settings.get("tasks") or {}).keys())
        label = "cross-validated R2 (LORO)" if metric == "cvr2" else "in-sample partial R2"
    elif stream == "twostage":
        metric = settings["twostage"].get("r2mask_metric", "cvr2")
        thr, unit = float(settings["twostage"].get("r2mask_thr", 0.02)), ""
        fits = [settings["twostage"]["target_task"]]
        label = "cross-validated R2 (LORO)" if metric == "cvr2" else "in-sample partial R2"
    else:
        raise ValueError(f"unknown stream {stream!r}")
    tag = f"{metric}gt{thr:g}".replace(".", "p")
    # two-stage: one 'fit' per HRF source (desc prefix fir / glmsingle); others: no prefix
    variants = [(f, src) for f in fits for src in settings["twostage"].get("sources", [])] if stream == "twostage" \
        else [(f, "") for f in fits]
    s_lab = sub_label(sub, settings)
    written = []
    for fit, src in variants:
        gs = select_task(settings, fit)
        rows = []
        for _, ses in discover_sessions(gs, [s_lab], require_bold=False):
            p = result_path(gs, stream, s_lab, ses, f"{src}{metric}", create=False)
            if not p.exists():
                continue
            img = nib.load(p)
            v = np.asanyarray(img.dataobj, dtype=np.float32)
            m = np.nan_to_num(v, nan=-np.inf) > thr
            out = result_path(gs, stream, s_lab, ses, f"{src}{tag}mask")
            nib.Nifti1Image(m.astype(np.uint8), img.affine).to_filename(out)
            written.append(out)
            rows.append((ses, img, v, m))
            log.info("%s %s %s %s%s: %d voxels with %s > %g%s", s_lab, ses, stream, fit, f" ({src} HRF)" if src else "",
                     int(m.sum()), metric, thr, unit)
        if not rows or not settings["summary"].get("plots", True):
            continue
        vals = [r[2][r[3]] for r in rows if r[3].any()]
        vmax = float(np.nanpercentile(np.concatenate(vals), 99)) if vals else thr * 2
        H = 1.6 * len(rows) + 0.7
        fig = plt.figure(figsize=(17, H))
        for i, (ses, img, v, m) in enumerate(rows):
            try:
                bg = nib.Nifti1Image(mean_epi(gs, s_lab, ses), img.affine)
            except Exception:                                        # noqa: BLE001 - background is cosmetic
                bg = None
            zs = apply_affine(img.affine, np.argwhere(np.isfinite(v)))[:, 2]
            cuts = list(np.linspace(np.percentile(zs, 8), np.percentile(zs, 92), 12))
            vol = nib.Nifti1Image(np.where(m, v, 0).astype(np.float32), img.affine)
            y0 = (H - 0.5 - 1.6 * (i + 1)) / H
            plotting.plot_stat_map(vol, bg_img=bg, display_mode="z", cut_coords=cuts, cmap="hot", vmin=thr,
                                   vmax=max(vmax, thr * 1.01), symmetric_cbar=False, threshold=thr,
                                   colorbar=(i == 0), annotate=False, draw_cross=False, black_bg=True, dim=0,
                                   figure=fig, axes=[0.07, y0, 0.92, 1.6 / H * 0.95])
            fig.text(0.005, y0 + 0.8 / H, f"{ses}\n{int(m.sum())} vox", color="w", fontsize=8, va="center")
        fig.text(0.5, (H - 0.25) / H, f"{s_lab} {stream} {fit}{f' ({src} HRF)' if src else ''}: {label} > "
                 f"{thr:g}{unit} (colour: {metric})",
                 color="w", ha="center", fontsize=10)
        fdir = out_dir(settings, "figures", s_lab) / f"{s_lab}_{stream}_r2masks"
        fdir.mkdir(parents=True, exist_ok=True)
        fig.savefig(fdir / f"{s_lab}_task-{fit}_desc-{src}{tag}_mosaic.png", dpi=90, facecolor="k")
        plt.close(fig)
    if not written:
        log.warning("%s: no %s %s maps found", s_lab, stream, metric)
    return written
