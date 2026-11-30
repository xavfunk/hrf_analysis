"""Finding and loading BOLD runs and design matrices; writing results."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path

import nibabel as nib
import numpy as np

from .config import design_path, ses_label, sub_label

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# BOLD discovery
# ---------------------------------------------------------------------------
def bold_glob(settings: dict, sub, ses) -> str:
    d = settings["data"]
    s, se = sub_label(sub, settings), ses_label(ses)
    suffix = f"_{d['bold_suffix']}" if d.get("bold_suffix") else ""
    return (f"{s}_{se}_task-{d['task']}_rec-{d['rec']}_run-*_part-mag_bold_"
            f"space-{d['space']}_res-{d['res']}{suffix}.nii.gz")


def run_number(path: str | Path) -> int:
    m = re.search(r"_run-(\d+)", Path(path).name)
    if not m:
        raise ValueError(f"No run entity in {path}")
    return int(m.group(1))


def find_bold_runs(settings: dict, sub, ses, apply_exclude: bool = True) -> list[Path]:
    """Sorted BOLD runs for one session (exclusions from ``data.exclude`` removed)."""
    s, se = sub_label(sub, settings), ses_label(ses)
    func = settings["paths"]["aot_prep"] / s / se / "func"
    runs = sorted(func.glob(bold_glob(settings, sub, ses)), key=run_number)
    if apply_exclude:
        excl = settings["data"].get("exclude") or {}
        bad = set(excl.get(s.removeprefix("sub-"), []) + excl.get(s, []))
        keep = [r for r in runs if f"{se}_run-{run_number(r):02d}" not in bad]
        if len(keep) != len(runs):
            log.info("%s %s: excluded %d run(s) via settings", s, se, len(runs) - len(keep))
        runs = keep
    return runs


# ---------------------------------------------------------------------------
# Designs
# ---------------------------------------------------------------------------
def load_design(settings: dict, sub, ses) -> np.ndarray:
    """Design matrices as stored: (n_runs, n_TRs, n_conditions)."""
    dms = np.load(design_path(settings, sub, ses))
    if dms.ndim == 2:
        dms = dms[..., None]
    return dms


def align_design(dm: np.ndarray, n_vols: int, n_dummies: int, label: str = "") -> np.ndarray:
    """Align one run's design (n_TRs, n_cond) to a BOLD run of ``n_vols`` volumes.

    Equal length: used as is. BOLD shorter by exactly ``n_dummies``: the first ``n_dummies`` design rows are
    dropped (these TRs were removed from the BOLD upstream). Anything else raises.
    """
    if dm.shape[0] == n_vols:
        return dm
    if dm.shape[0] - n_dummies == n_vols:
        lost = dm[:n_dummies].sum()
        if lost:
            log.warning("%s: %d event(s) fall in the %d dropped dummy TRs", label, int(lost), n_dummies)
        return dm[n_dummies:]
    raise ValueError(
        f"{label}: design has {dm.shape[0]} rows but BOLD has {n_vols} volumes "
        f"(n_dummies={n_dummies}); fix data.n_dummies or the inputs")


def onsets_from_design(dm: np.ndarray, tr: float, shift: float = 0.0) -> list[np.ndarray]:
    """Onset times (s) per condition column for one run."""
    return [np.flatnonzero(dm[:, c]) * tr + shift for c in range(dm.shape[1])]


# ---------------------------------------------------------------------------
# Session container
# ---------------------------------------------------------------------------
@dataclass
class Session:
    sub: str
    ses: str
    bold_paths: list[Path]
    designs: list[np.ndarray]           # per run, (T_r, n_cond), aligned to the BOLD
    n_vols: list[int]
    affine: np.ndarray
    shape: tuple
    ref_img: nib.Nifti1Image = field(repr=False)

    @property
    def runs(self) -> list[int]:
        return [run_number(p) for p in self.bold_paths]

    @property
    def n_runs(self) -> int:
        return len(self.bold_paths)


def load_session(settings: dict, sub, ses) -> Session:
    """Find runs + designs for one session and check that they line up (no voxel data loaded)."""
    sub, ses = sub_label(sub, settings), ses_label(ses)
    paths = find_bold_runs(settings, sub, ses, apply_exclude=False)
    if not paths:
        raise FileNotFoundError(f"No BOLD runs for {sub} {ses}: {bold_glob(settings, sub, ses)}")
    dms = load_design(settings, sub, ses)
    empty = [i for i, dm in enumerate(dms) if not dm.any()]
    if empty:
        log.warning("%s %s: design run(s) %s contain no events", sub, ses, [i + 1 for i in empty])
    if dms.shape[0] == len(paths):
        if empty:  # pairing is 1:1, drop the BOLD runs that have an empty design
            log.warning("%s %s: dropping BOLD %s (no events in its design)", sub, ses, [paths[i].name for i in empty])
        pairs = [(p, dm) for i, (p, dm) in enumerate(zip(paths, dms)) if i not in empty]
    elif dms.shape[0] - len(empty) == len(paths):
        log.warning("%s %s: %d BOLD runs, pairing them in order with the %d non-empty design runs",
                    sub, ses, len(paths), len(paths))
        pairs = list(zip(paths, [dm for dm in dms if dm.any()]))
    else:
        raise ValueError(f"{sub} {ses}: {len(paths)} BOLD runs but design has {dms.shape[0]} runs "
                         f"({len(empty)} empty)")
    if not pairs:
        raise ValueError(f"{sub} {ses}: no runs with events")
    paths = [p for p, _ in pairs]
    dms = [dm for _, dm in pairs]

    kept = set(map(str, find_bold_runs(settings, sub, ses)))
    imgs = [nib.load(p) for p in paths]
    ref = imgs[0]
    designs, n_vols, keep_paths = [], [], []
    for p, img, dm in zip(paths, imgs, dms):
        if img.shape[:3] != ref.shape[:3] or not np.allclose(img.affine, ref.affine, atol=1e-3):
            raise ValueError(f"{p.name} is not on the same grid as {paths[0].name}")
        if str(p) not in kept:
            continue
        n = img.shape[3]
        designs.append(align_design(dm, n, settings["data"]["n_dummies"], label=p.name))
        n_vols.append(n)
        keep_paths.append(p)
    return Session(sub, ses, keep_paths, designs, n_vols, ref.affine, ref.shape[:3], ref)


# ---------------------------------------------------------------------------
# Voxel data
# ---------------------------------------------------------------------------
def load_masked(path: str | Path, mask: np.ndarray) -> np.ndarray:
    """Load a 4D image and return (T, n_voxels_in_mask) float32."""
    img = nib.load(path)
    data = np.asanyarray(img.dataobj, dtype=np.float32)
    if data.shape[:3] != mask.shape:
        raise ValueError(f"{Path(path).name}: shape {data.shape[:3]} != mask {mask.shape}")
    return data[mask].T.copy()


def psc(y: np.ndarray, method: str = "run_mean") -> np.ndarray:
    """Percent signal change along time (axis 0)."""
    if method != "run_mean":
        raise ValueError(f"Unknown psc method {method!r}")
    m = y.mean(0, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = 100.0 * (y / m - 1.0)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def unmask(values: np.ndarray, mask: np.ndarray, fill=0.0) -> np.ndarray:
    """(n_vox[, k]) -> (X, Y, Z[, k])."""
    values = np.asarray(values)
    out = np.full(mask.shape + values.shape[1:], fill, dtype=np.float32)
    out[mask] = values
    return out


def save_nifti(values: np.ndarray, mask: np.ndarray, ref_img: nib.Nifti1Image, path: Path, fill=0.0) -> Path:
    vol = unmask(values, mask, fill)
    hdr = ref_img.header.copy()
    hdr.set_data_dtype(np.float32)
    if vol.ndim == 3:
        hdr.set_data_shape(vol.shape)
    img = nib.Nifti1Image(vol, ref_img.affine, hdr)
    path.parent.mkdir(parents=True, exist_ok=True)
    img.to_filename(path)
    return path


def load_mask(path: str | Path) -> np.ndarray:
    return np.asanyarray(nib.load(path).dataobj) > 0
