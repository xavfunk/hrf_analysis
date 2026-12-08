"""WM/CSF noise mask, brain mask and ROI masks on the BOLD grid.

The WM+CSF mask follows prf_analysis/AOTprf/mriconvert_fsmask2fiducial.py: label-match FreeSurfer's aseg
(CSF 4,5,14,15,24,43,44 + WM 2,41,251-255) into one mask, erode it in FreeSurfer space, then resample with
nearest neighbour onto the target grid. Here the target grid is the subject's BOLD (space-T1w), so the masks
are guaranteed to line up with the data.
"""

from __future__ import annotations

import logging
import shutil
import subprocess
import tempfile
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage

from . import io
from .config import file_prefix, out_dir, sub_label

log = logging.getLogger(__name__)


def mask_paths(settings: dict, sub) -> dict[str, Path]:
    d = out_dir(settings, "masks", sub, create=False)
    s = sub_label(sub, settings)
    sp, res = settings["data"]["space"], settings["data"]["res"]
    n = settings["masks"]["erode"]
    return {
        "wmcsf": d / f"{s}_space-{sp}_res-{res}_label-WMCSF_desc-eroded{n}_mask.nii.gz",
        "brain": d / f"{s}_space-{sp}_res-{res}_desc-brain_mask.nii.gz",
    }


def aseg_path(settings: dict, sub) -> Path:
    return settings["paths"]["freesurfer"] / sub_label(sub, settings) / "mri" / "aseg.mgz"


def _resample_nearest(img: nib.spatialimages.SpatialImage, ref: nib.Nifti1Image) -> np.ndarray:
    from nilearn.image import resample_to_img

    src = nib.Nifti1Image(np.asanyarray(img.dataobj).astype(np.float32), img.affine)
    ref3d = nib.Nifti1Image(np.zeros(ref.shape[:3], np.uint8), ref.affine)
    out = resample_to_img(src, ref3d, interpolation="nearest", force_resample=True, copy_header=True)
    return np.asanyarray(out.dataobj) > 0.5


def wmcsf_mask_python(aseg: Path, ref: nib.Nifti1Image, labels: list[int], erode: int) -> np.ndarray:
    img = nib.load(aseg)
    seg = np.asanyarray(img.dataobj).astype(int)
    mask = np.isin(seg, labels)
    if erode:
        mask = ndimage.binary_erosion(mask, iterations=erode)
    return _resample_nearest(nib.Nifti1Image(mask.astype(np.uint8), img.affine), ref)


def wmcsf_mask_freesurfer(aseg: Path, ref_path: Path, labels: list[int], erode: int) -> np.ndarray:
    """Same commands as prf_analysis (mri_binarize --match, --erode, mri_convert -rl -rt nearest)."""
    for tool in ("mri_binarize", "mri_convert"):
        if shutil.which(tool) is None:
            raise RuntimeError(f"{tool} not on PATH; use masks.method=python or load FreeSurfer")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        ref3d = tmp / "ref.nii.gz"
        ref_img = nib.load(ref_path)
        nib.Nifti1Image(np.zeros(ref_img.shape[:3], np.uint8), ref_img.affine).to_filename(ref3d)
        m, e, r = tmp / "mask.mgz", tmp / "eroded.mgz", tmp / "resampled.nii.gz"
        cmds = [
            ["mri_binarize", "--i", str(aseg), "--match", *map(str, labels), "--o", str(m)],
            ["mri_binarize", "--i", str(m), "--min", "1", "--erode", str(erode), "--o", str(e)],
            ["mri_convert", "-rl", str(ref3d), "-rt", "nearest", str(e), str(r)],
        ]
        for cmd in cmds:
            log.info("running: %s", " ".join(cmd))
            subprocess.run(cmd, check=True)
        return np.asanyarray(nib.load(r).dataobj) > 0


def brain_mask(settings: dict, sub, ref: nib.Nifti1Image, bold_paths: list[Path]) -> np.ndarray:
    method = settings["masks"].get("brain", "aseg")
    if method == "aseg":
        img = nib.load(aseg_path(settings, sub))
        seg = np.asanyarray(img.dataobj) > 0
        mask = _resample_nearest(nib.Nifti1Image(seg.astype(np.uint8), img.affine), ref)
    elif method == "epi":
        from nilearn.image import mean_img
        from nilearn.masking import compute_epi_mask

        mask = np.asanyarray(compute_epi_mask(mean_img(str(bold_paths[0]), copy_header=True)).dataobj) > 0
    else:
        raise ValueError(f"Unknown masks.brain {method!r}")
    if settings["masks"].get("brain_dilate"):
        mask = ndimage.binary_dilation(mask, iterations=settings["masks"]["brain_dilate"])
    return mask


def make_masks(settings: dict, sub, overwrite: bool = False) -> dict[str, Path]:
    """Create WM+CSF (eroded) and brain masks on the BOLD grid of this subject."""
    from .config import discover_sessions

    paths = mask_paths(settings, sub)
    if not overwrite and all(p.exists() for p in paths.values()):
        log.info("masks exist for %s, skipping (use --overwrite to redo)", sub)
        return paths
    sessions = discover_sessions(settings, [sub])
    if not sessions:
        raise FileNotFoundError(f"No sessions with BOLD for {sub}")
    bolds = [p for _, ses in sessions for p in io.find_bold_runs(settings, sub, ses)]
    ref = nib.load(bolds[0])
    for b in bolds[1:]:
        img = nib.load(b)
        if img.shape[:3] != ref.shape[:3] or not np.allclose(img.affine, ref.affine, atol=1e-3):
            raise ValueError(f"{b.name} is not on the grid of {bolds[0].name}; masks assume one grid per subject")

    m = settings["masks"]
    labels = list(m["csf_labels"]) + list(m["wm_labels"])
    aseg = aseg_path(settings, sub)
    if m["method"] == "python":
        wmcsf = wmcsf_mask_python(aseg, ref, labels, m["erode"])
    elif m["method"] == "freesurfer_cli":
        wmcsf = wmcsf_mask_freesurfer(aseg, bolds[0], labels, m["erode"])
    else:
        raise ValueError(f"Unknown masks.method {m['method']!r}")
    brain = brain_mask(settings, sub, ref, bolds)
    if (wmcsf & ~brain).any():
        log.warning("%d WM/CSF voxels outside the brain mask; adding them to it", int((wmcsf & ~brain).sum()))
        brain |= wmcsf

    paths["wmcsf"].parent.mkdir(parents=True, exist_ok=True)
    for key, arr in (("wmcsf", wmcsf), ("brain", brain)):
        hdr = nib.Nifti1Header()
        hdr.set_data_dtype(np.uint8)
        nib.Nifti1Image(arr.astype(np.uint8), ref.affine, hdr).to_filename(paths[key])
        log.info("%s: %s mask with %d voxels -> %s", sub, key, int(arr.sum()), paths[key].name)
    if settings.get("summary", {}).get("plots", True):
        from .plotting import plot_masks

        fig_dir = out_dir(settings, "figures", sub)
        plot_masks(bolds[0], paths, fig_dir / f"{file_prefix(settings, sub)}_masks.png")
    return paths


def load_masks(settings: dict, sub) -> dict[str, np.ndarray]:
    paths = mask_paths(settings, sub)
    missing = [str(p) for p in paths.values() if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Masks missing (run the masks step first): {missing}")
    return {k: io.load_mask(p) for k, p in paths.items()}


def mean_epi(settings: dict, sub, ses) -> np.ndarray:
    """Mean functional image of a session (temporal mean per run, averaged over runs); cached in masks/sub/ses."""
    from .config import ses_label

    path = out_dir(settings, "masks", sub, ses) / f"{file_prefix(settings, sub, ses)}_desc-meanepi.nii.gz"
    if path.exists():
        return np.asanyarray(nib.load(path).dataobj, dtype=np.float32)
    runs = io.find_bold_runs(settings, sub, ses)
    if not runs:
        raise FileNotFoundError(f"no BOLD runs for {sub} {ses_label(ses)}")
    means = [np.asanyarray(nib.load(r).dataobj, dtype=np.float32).mean(-1) for r in runs]
    m = np.mean(means, 0).astype(np.float32)
    nib.Nifti1Image(m, nib.load(runs[0]).affine).to_filename(path)
    return m


def load_session_masks(settings: dict, sub, ses) -> dict[str, np.ndarray]:
    """Subject masks restricted to voxels with usable signal in this session.

    ``valid`` = mean EPI > ``data.min_mean_fraction`` x median mean EPI in the brain mask. This drops voxels outside
    the functional field of view or zero-filled by resampling. They have no signal, would give meaningless (hugely
    negative) cvR2 in FIR, and GLMsingle refuses them in its noise pool anyway.
    """
    m = load_masks(settings, sub)
    mean = mean_epi(settings, sub, ses)
    frac = settings["data"].get("min_mean_fraction", 0.02)
    valid = mean > frac * np.median(mean[m["brain"]])
    out = {k: v & valid for k, v in m.items()}
    out["valid"] = valid
    dropped = {k: int((m[k] & ~valid).sum()) for k in m}
    if any(dropped.values()):
        log.info("%s %s: dropped voxels without signal (mean EPI <= %.0f%% of brain median): %s",
                 sub, ses, 100 * frac, dropped)
    return out


def load_roi(settings: dict, sub, roi: str, ref: nib.Nifti1Image) -> np.ndarray | None:
    """ROI mask on the BOLD grid, or None if the file does not exist.

    ``roi``: a name for ``masks.roi_pattern`` (under paths.rois, e.g. FScortexGM); ``<source>:<name>`` for
    ``masks.roi_sources`` (patterns under paths.output, e.g. ``wang:V1v`` from the rois step); or a group in
    ``masks.roi_groups`` (union of its members, e.g. V1 = [wang:V1v, wang:V1d]).
    """
    m = settings["masks"]
    groups = m.get("roi_groups") or {}
    if roi in groups:
        parts = [load_roi(settings, sub, r, ref) for r in groups[roi]]
        if any(p is None for p in parts):
            log.warning("ROI group %s incomplete for %s: missing %s", roi, sub_label(sub, settings),
                        [r for r, p in zip(groups[roi], parts) if p is None])
        parts = [p for p in parts if p is not None]
        return np.logical_or.reduce(parts) if parts else None
    s = sub_label(sub, settings)
    if ":" in roi:
        src, name = roi.split(":", 1)
        pat = (m.get("roi_sources") or {}).get(src)
        if pat is None:
            raise ValueError(f"ROI {roi!r}: no masks.roi_sources entry {src!r}")
        base, rel = settings["paths"]["output"], pat.format(sub=s, roi=name)
    else:
        base, rel = settings["paths"]["rois"], m["roi_pattern"].format(sub=s, roi=roi)
    hits = sorted(base.glob(rel))
    if not hits:
        log.warning("ROI %s not found for %s (%s/%s)", roi, s, base, rel)
        return None
    if len(hits) > 1:
        raise ValueError(f"ROI pattern matched several files: {hits}")
    img = nib.load(hits[0])
    if img.shape[:3] == ref.shape[:3] and np.allclose(img.affine, ref.affine, atol=1e-3):
        return np.asanyarray(img.dataobj) > 0
    log.info("resampling ROI %s to the BOLD grid (nearest)", hits[0].name)
    return _resample_nearest(img, ref)
