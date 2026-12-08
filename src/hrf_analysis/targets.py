"""Targets = voxel selection x aggregation.

A selection resolves to a boolean volume on the BOLD grid. Aggregations:

- ``voxel``           every selected voxel is its own target (taken from the voxelwise fits);
- ``average_before``  PSC time series are averaged over the selection, then the average is fitted;
- ``average_after``   voxels are fitted individually (voxelwise fits), estimates are averaged afterwards.

New selectors: decorate a function ``f(spec, ctx) -> bool volume | None`` with ``@selector("name")``.
Returning None means "cannot be resolved (yet)", and the target is skipped with a warning.
"""

from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass, field
from typing import Callable

import nibabel as nib
import numpy as np

from .config import result_path, ses_label, sub_label

log = logging.getLogger(__name__)

AGGREGATIONS = ("voxel", "average_before", "average_after")
INTERNAL_METRICS = {  # metric name -> (stream, desc of the voxelwise map)
    "fir_r2": ("fir", "r2"),
    "fir_cvr2": ("fir", "cvr2"),
    "glmsingle_r2": ("glmsingle", "r2"),
}


@dataclass
class Context:
    settings: dict
    sub: str
    ses: str
    ref: nib.Nifti1Image
    masks: dict[str, np.ndarray]
    _roi_cache: dict = field(default_factory=dict)
    _mean_epi: np.ndarray | None = None

    def mean_epi(self) -> np.ndarray:
        """Mean functional image of this session (temporal mean per run, averaged over runs); cached on disk."""
        if self._mean_epi is None:
            from .masks import mean_epi

            self._mean_epi = mean_epi(self.settings, self.sub, self.ses)
        return self._mean_epi

    def mean_epi_all(self) -> np.ndarray:
        """Mean EPI averaged over all sessions of the subject (same task): a session-independent reference."""
        if ("mean_epi_all",) not in self._roi_cache:
            from .config import discover_sessions
            from .masks import mean_epi

            sess = [s for _, s in discover_sessions(self.settings, [self.sub])]
            self._roi_cache[("mean_epi_all",)] = np.mean([mean_epi(self.settings, self.sub, s) for s in sess], 0)
        return self._roi_cache[("mean_epi_all",)]

    def relative_epi(self, fwhm_mm: float, all_sessions: bool = False) -> np.ndarray:
        """Mean EPI / local mean (Gaussian, normalised within the brain mask so edges are not darkened)."""
        key = ("relative_epi", fwhm_mm, all_sessions)
        if key not in self._roi_cache:
            from scipy import ndimage

            brain = self.masks["brain"].astype(np.float32)
            vox = np.sqrt((self.ref.affine[:3, :3] ** 2).sum(0))
            sigma = fwhm_mm / 2.3548 / vox
            epi = self.mean_epi_all() if all_sessions else self.mean_epi()
            num = ndimage.gaussian_filter(epi * brain, sigma)
            den = ndimage.gaussian_filter(brain, sigma)
            with np.errstate(divide="ignore", invalid="ignore"):
                local = np.where(den > 1e-3, num / den, 0)
                rel = np.where((local > 0) & (brain > 0), epi / local, 0)
            self._roi_cache[key] = rel.astype(np.float32)
        return self._roi_cache[key]

    def named_mask(self, name: str) -> np.ndarray | None:
        if name in self.masks:
            return self.masks[name]
        if name not in self._roi_cache:
            from .masks import load_roi

            self._roi_cache[name] = load_roi(self.settings, self.sub, name, self.ref)
        return self._roi_cache[name]

    def metric_map(self, spec: dict) -> np.ndarray | None:
        metric = spec["metric"]
        if metric in INTERNAL_METRICS:
            stream, desc = INTERNAL_METRICS[metric]
            source = spec.get("metric_source", "other_sessions")
            mtask = spec.get("metric_task") or self.settings["data"]["task"]
            msettings = self.settings
            if mtask != self.settings["data"]["task"]:
                from .config import select_task

                msettings = select_task(self.settings, mtask)     # e.g. CTS voxels selected on HRF-task cvR2
            if source == "same_session":
                if mtask == self.settings["data"]["task"]:
                    log.warning("target %s: selecting on %s from the same session (double dipping)",
                                spec["name"], metric)
                sessions = [self.ses]
            elif source in ("other_sessions", "all_sessions"):
                from .config import discover_sessions

                sessions = [s for _, s in discover_sessions(msettings, [self.sub], require_bold=False)
                            if source == "all_sessions" or s != self.ses]
                if source == "all_sessions" and mtask == self.settings["data"]["task"]:
                    log.warning("target %s: %s pooled over all sessions includes this session (mild double dipping)",
                                spec["name"], metric)
            else:
                raise ValueError(f"Unknown metric_source {source!r}")
            maps = []
            for ses in sessions:
                p = result_path(msettings, stream, self.sub, ses, desc, create=False)
                if p.exists():
                    maps.append(np.asanyarray(nib.load(p).dataobj, dtype=np.float32))
            if not maps:
                return None
            with np.errstate(invalid="ignore"), warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN outside the fit mask
                return np.nanmean(maps, 0)
        # external map: path pattern with {sub}/{ses}
        from pathlib import Path

        p = Path(metric.format(sub=self.sub, ses=self.ses))
        if not p.is_absolute():
            p = self.settings["paths"]["output"] / p
        if not p.exists():
            log.warning("metric map %s not found", p)
            return None
        return np.asanyarray(nib.load(p).dataobj, dtype=np.float32)


SELECTORS: dict[str, Callable[[dict, Context], np.ndarray | None]] = {}


def selector(name: str):
    def deco(fn):
        SELECTORS[name] = fn
        return fn
    return deco


def _within(ctx: Context, spec: dict) -> np.ndarray | None:
    """Restriction volume: ``roi`` if given, else the brain mask."""
    if spec.get("roi"):
        return ctx.named_mask(spec["roi"])
    return ctx.masks["brain"]


def intensity_keep(ctx: Context, spec: dict, region: np.ndarray) -> np.ndarray:
    """Voxels to keep after ``exclude_low_intensity: <pct>`` (vein proxy: veins are dark in T2*-weighted EPI).

    Drops the ``pct`` % darkest voxels of the session's mean EPI. The percentile is computed within ``region`` (the
    target's ROI / selection region) unless ``low_intensity_scope: brain``. Returns all-True if not requested.

    ``low_intensity_reference: global`` (default) uses the raw mean EPI. ``local`` uses the mean EPI divided by its
    Gaussian-smoothed version (``low_intensity_fwhm_mm``, default 8; normalised within the brain mask), so a voxel
    counts as dark only relative to its neighbourhood. This removes coil-sensitivity gradients and broad dropout.
    """
    pct = spec.get("exclude_low_intensity")
    if not pct:
        return np.ones(region.shape, bool)
    ref = spec.get("low_intensity_reference", "global")
    all_s = spec.get("low_intensity_source", "session") == "all_sessions"     # session-independent exclusion
    if ref == "global":
        m = ctx.mean_epi_all() if all_s else ctx.mean_epi()
    elif ref == "local":
        m = ctx.relative_epi(float(spec.get("low_intensity_fwhm_mm", 8.0)), all_sessions=all_s)
    else:
        raise ValueError(f"target {spec['name']}: unknown low_intensity_reference {ref!r}")
    scope = ctx.masks["brain"] if spec.get("low_intensity_scope", "region") == "brain" else region & ctx.masks["brain"]
    thr = np.percentile(m[scope], float(pct))
    return ~(scope & (m < thr))


def _within_kept(ctx: Context, spec: dict) -> np.ndarray | None:
    within = _within(ctx, spec)
    return None if within is None else within & intensity_keep(ctx, spec, within)


@selector("all_in_mask")
def _all_in_mask(spec, ctx):
    return ctx.named_mask(spec.get("mask", "brain"))


@selector("roi")
def _roi(spec, ctx):
    return ctx.named_mask(spec["roi"])


@selector("roi_topk")
def _roi_topk(spec, ctx):
    within, metric = _within_kept(ctx, spec), ctx.metric_map(spec)
    if within is None or metric is None:
        return None
    vals = np.where(within, np.nan_to_num(metric, nan=-np.inf), -np.inf)
    k = min(int(spec["k"]), int(within.sum()))
    idx = np.argsort(vals, axis=None)[::-1][:k]
    out = np.zeros(within.shape, bool)
    out.flat[idx] = True
    return out


@selector("threshold")
def _threshold(spec, ctx):
    within, metric = _within_kept(ctx, spec), ctx.metric_map(spec)
    if within is None or metric is None:
        return None
    return within & (np.nan_to_num(metric, nan=-np.inf) > float(spec["thr"]))


@selector("threshold_topk")
def _threshold_topk(spec, ctx):
    """Voxels of ``roi`` with metric >= ``thr``; if fewer than ``k`` pass, the ``k`` best voxels instead."""
    within, metric = _within_kept(ctx, spec), ctx.metric_map(spec)
    if within is None or metric is None:
        return None
    vals = np.where(within, np.nan_to_num(metric, nan=-np.inf), -np.inf)
    out = vals >= float(spec["thr"])
    k = min(int(spec["k"]), int(within.sum()))
    if out.sum() < k:
        out = np.zeros(within.shape, bool)
        out.flat[np.argsort(vals, axis=None)[::-1][:k]] = True
        log.info("target %s: fewer than %d voxels with %s >= %s, using the %d best", spec["name"], k, spec["metric"],
                 spec["thr"], k)
    return out


@selector("intersect")
def _intersect(spec, ctx):
    out = None
    for sub_spec in spec["of"]:
        m = SELECTORS[sub_spec["selection"]]({**sub_spec, "name": spec["name"]}, ctx)
        if m is None:
            return None
        out = m if out is None else out & m
    return out


SELECTION_IN_REGION = ("roi_topk", "threshold", "threshold_topk")   # vein exclusion applied before selecting


@dataclass
class Target:
    name: str
    aggregation: str
    mask: np.ndarray      # bool volume
    spec: dict
    excluded: np.ndarray | None = None   # voxels removed by exclude_low_intensity (bool volume), if requested

    @property
    def n_voxels(self) -> int:
        return int(self.mask.sum())


def resolve_targets(ctx: Context, aggregations=AGGREGATIONS, names=None) -> tuple[list[Target], list[str]]:
    targets, skipped = [], []
    for spec in ctx.settings.get("targets", []):
        if names and spec["name"] not in names:
            continue
        agg = spec.get("aggregation", "voxel")
        if agg not in AGGREGATIONS:
            raise ValueError(f"target {spec['name']}: unknown aggregation {agg!r}")
        if agg not in aggregations:
            continue
        if spec["selection"] not in SELECTORS:
            raise ValueError(f"target {spec['name']}: unknown selection {spec['selection']!r} "
                             f"(available: {sorted(SELECTORS)})")
        mask = SELECTORS[spec["selection"]](spec, ctx)
        excluded = None
        if spec.get("exclude_low_intensity") and mask is not None:
            # region the percentile was computed in: the selection's ROI for top-k/threshold, else the selection
            region = _within(ctx, spec) if spec["selection"] in SELECTION_IN_REGION else mask
            excluded = region & ctx.masks["brain"] & ~intensity_keep(ctx, spec, region)
        if mask is None or not mask.any():
            log.warning("%s %s: target %s could not be resolved (missing ROI/metric or empty), skipped",
                        sub_label(ctx.sub), ses_label(ctx.ses), spec["name"])
            skipped.append(spec["name"])
            continue
        if spec.get("exclude_low_intensity") and spec["selection"] not in SELECTION_IN_REGION:
            n0 = int(mask.sum())
            mask = mask & intensity_keep(ctx, spec, mask)
            log.info("target %s: excluded %d low-intensity voxels", spec["name"], n0 - int(mask.sum()))
        mask = mask & ctx.masks["brain"]
        targets.append(Target(spec["name"], agg, mask, spec, excluded))
        log.info("target %s (%s): %d voxels", spec["name"], agg, int(mask.sum()))
    return targets, skipped


def average_timeseries(y_brain: np.ndarray, brain: np.ndarray, targets: list[Target]) -> np.ndarray:
    """Mean over each target's voxels. ``y_brain`` is (T, n_brain_voxels) in brain-mask order."""
    cols = []
    for t in targets:
        sel = t.mask[brain]
        cols.append(y_brain[:, sel].mean(1))
    return np.column_stack(cols) if cols else np.zeros((y_brain.shape[0], 0), np.float32)
