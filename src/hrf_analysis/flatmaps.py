"""Per-subject flatmaps of the main results with pycortex (run in the ``viz`` pixi environment).

    pixi run -e viz hrf flatmaps --sub 19

- The pycortex database is ``paths.pycortex`` (default ``<derivatives>/pycortex/db``); the global pycortex config is
  not touched (the filestore is set in code).
- Transform ``flatmaps.transform`` (default ``hrf_bold``) is created once per subject. The database surfaces are in
  scanner (RAS) coordinates (FreeSurfer surfaces + the tkr-to-scanner offset), like the BOLD data (space-T1w), so the
  transform is surface coordinate -> BOLD voxel = inverse BOLD affine (pycortex ``coord`` type, reference = the
  subject's brain mask on the BOLD grid).
- Maps: ``flatmaps.maps`` in settings.yml. ``file`` is relative to ``paths.output``, with ``{sub}``, ``{ses}`` (files
  with ``{ses}`` are averaged over the subject's sessions of ``task``) and ``{contrast}`` (one flatmap per entry of
  ``contrasts``) and ``{dose}`` (one flatmap per entry of ``doses``: files with ``{ses}`` use only that dose's
  sessions; ``{dose}`` in a file name becomes the alphanumeric label, e.g. 10mg). Optional ``mask: {file, thr}`` (voxels with mask > thr; also averaged over sessions),
  ``threshold`` (values below it hidden), ``cmap``, ``vmin``, ``vmax`` (null: 2nd / 98th percentile, symmetric for
  diverging maps). Values outside the mask / below threshold are transparent (curvature shows through).
- Output: ``figures/sub-XX/sub-XX_flatmaps/<name>.png`` (no ROIs/labels: Inkscape is not required).
- ``flatmaps.add_to_overlays: true`` also adds every map as an image sublayer ``img_<name>`` of the ``data`` layer
  in the subject's ``overlays.svg`` (``cortex.utils.add_roi``, no empty ROI layer, no curvature; combine with the
  existing curvature layer in Inkscape). A timestamped backup of overlays.svg is written first; layers that already
  exist are skipped, or replaced with ``flatmaps.overlay_replace: true``.
- ``dose_contrasts: [[a, b], ...]``: one map of (dose a) - (dose b), each the mean over that dose's sessions
  (``{dose_contrast}`` in the name). ``mask.ignore_dose: true``: the mask is averaged over all sessions, so every
  dose / contrast of a map shows the same voxels (joint selection).
  ``transform: log10`` shows log10 of the values (non-positive values hidden; with dose_contrasts the
  difference of the logs, i.e. log10 of the ratio).
  ``mask`` can be a list of such masks (voxels must pass all); each may set its own ``task`` (default: the map's).
"""

from __future__ import annotations

import argparse
import logging
import re
from pathlib import Path

import nibabel as nib
import numpy as np

from .config import discover_sessions, load_settings, out_dir, select_task, sub_label

log = logging.getLogger(__name__)
DIVERGING = ("RdBu_r", "RdBu", "coolwarm", "bwr", "seismic", "PuOr", "BrBG")


def _cortex(settings: dict):
    import cortex

    cortex.db.filestore = str(settings["paths"].get("pycortex", settings["paths"]["derivatives"] / "pycortex" / "db"))
    cortex.db.reload_subjects()
    return cortex


def ensure_transform(cortex, settings: dict, sub: str) -> str:
    """Create the coord transform surface (scanner RAS mm) -> BOLD voxel for this subject if missing."""
    name = settings["flatmaps"].get("transform", "hrf_bold")
    xdir = Path(cortex.db.filestore) / sub / "transforms" / name
    if (xdir / "matrices.xfm").exists() and not settings["flatmaps"].get("recreate_transform", False):
        return name
    ref = settings["paths"]["output"] / "masks" / sub / f"{sub}_space-{settings['data']['space']}_res-" \
        f"{settings['data']['res']}_desc-brain_mask.nii.gz"
    if not ref.exists():
        raise FileNotFoundError(f"{ref} missing (run the masks step): needed as the transform reference grid")
    xfm = np.linalg.inv(nib.load(ref).affine)
    cortex.db.save_xfm(sub, name, xfm, xfmtype="coord", reference=str(ref))
    log.info("%s: saved pycortex transform %s (reference %s)", sub, name, ref.name)
    return name


def _safe(label) -> str:
    return "".join(ch for ch in str(label) if ch.isalnum())


def dose_sessions(settings: dict, sub: str) -> dict:
    """{session: dose label} from group.conditions_file (plain csv; pandas is not in the viz environment)."""
    import csv

    from .config import REPO_ROOT

    g = settings.get("group") or {}
    f = g.get("conditions_file")
    if not f:
        return {}
    path = Path(f).expanduser()
    path = path if path.is_absolute() else REPO_ROOT / path
    if not path.exists():
        log.warning("conditions file %s not found: no per-dose flatmaps", path)
        return {}
    ignore = set(g.get("condition_ignore") or [])
    with open(path, newline="") as fh:
        rows = list(csv.reader(fh))
    header = rows[0][1:]
    for r in rows[1:]:
        if r and r[0].strip() == sub:
            return {ses: v.strip() for ses, v in zip(header, r[1:]) if v.strip() and v.strip() not in ignore}
    return {}


def _load_combined(settings: dict, sub: str, pattern: str, task: str | None, contrast: str | None = None,
                   dose: str | None = None):
    """Load a map; patterns with {ses} are averaged over the subject's sessions of ``task`` (only the sessions of
    ``dose`` when given). ``{dose}`` in the pattern becomes the alphanumeric dose label (e.g. 10mg)."""
    root = settings["paths"]["output"]
    fmt = {"sub": sub, "contrast": contrast or "", "dose": _safe(dose) if dose else ""}
    if "{ses}" in pattern:
        st = select_task(settings, task) if task else settings
        arrs, aff = [], None
        keep = None
        if dose:
            keep = {s for s, d in dose_sessions(settings, sub).items() if d == dose}
        for _, ses in discover_sessions(st, [sub], require_bold=False):
            if keep is not None and ses not in keep:
                continue
            p = root / pattern.format(ses=ses, **fmt)
            if p.exists():
                img = nib.load(p)
                arrs.append(np.asanyarray(img.dataobj, dtype=np.float32))
                aff = img.affine
        if not arrs:
            return None, None
        with np.errstate(invalid="ignore"):
            import warnings

            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                return np.nanmean(arrs, 0), aff
    p = root / pattern.format(**fmt)
    if not p.exists():
        return None, None
    img = nib.load(p)
    return np.asanyarray(img.dataobj, dtype=np.float32), img.affine


def _transform(data, spec: dict):
    if data is None or spec.get("transform") != "log10":
        return data
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(data > 0, np.log10(data), np.nan).astype(np.float32)


def _remove_layer(svgfile: Path, label: str) -> int:
    """Remove every <g inkscape:label=label> from overlays.svg (written back the way pycortex writes it)."""
    from lxml import etree

    ink = "http://www.inkscape.org/namespaces/inkscape"
    parser = etree.XMLParser(remove_blank_text=True, huge_tree=True)
    tree = etree.parse(str(svgfile), parser=parser)
    hits = [g for g in tree.iter("{http://www.w3.org/2000/svg}g") if g.get(f"{{{ink}}}label") == label]
    for g in hits:
        g.getparent().remove(g)
    if hits:
        svgfile.write_bytes(etree.tostring(tree, pretty_print=True))
    return len(hits)


def iter_maps(settings: dict):
    """Yield (name, spec, contrast, dose, dose_pair) for every flatmap in flatmaps.maps (expanded)."""
    for spec in settings["flatmaps"].get("maps", []):
        if spec.get("dose_contrasts"):
            combos = [(ct, None, tuple(dc)) for ct in (spec.get("contrasts") or [None])
                      for dc in spec["dose_contrasts"]]
        else:
            combos = [(ct, ds, None) for ct in (spec.get("contrasts") or [None])
                      for ds in (spec.get("doses") or [None])]
        for contrast, dose, dpair in combos:
            dc = f"{dpair[0]} - {dpair[1]}" if dpair else ""
            name = spec["name"].format(contrast=contrast or "", dose=dose or "", dose_contrast=dc)
            yield name, spec, contrast, dose, dpair


def prepare_map(settings: dict, sub: str, spec: dict, contrast, dose, dpair, name: str = ""):
    """(data, show) for one map of one subject: data with the transform applied, show = mask & threshold.
    None if the file is missing or nothing survives."""
    if dpair:      # difference of two doses' maps (each averaged over that dose's sessions)
        a, _ = _load_combined(settings, sub, spec["file"], spec.get("task"), contrast, dpair[0])
        b, _ = _load_combined(settings, sub, spec["file"], spec.get("task"), contrast, dpair[1])
        a, b = _transform(a, spec), _transform(b, spec)     # e.g. log10 before the difference
        data = None if a is None or b is None else a - b
    else:
        data, _ = _load_combined(settings, sub, spec["file"], spec.get("task"), contrast, dose)
        data = _transform(data, spec)
    if data is None:
        log.warning("%s: flatmap %r skipped (file not found: %s)", sub, name, spec["file"])
        return None
    show = np.isfinite(data)
    masks = spec.get("mask") or []
    for mk in (masks if isinstance(masks, list) else [masks]):    # a list = all criteria must hold
        mdose = None if mk.get("ignore_dose") else dose
        m, _ = _load_combined(settings, sub, mk["file"], mk.get("task", spec.get("task")), contrast, mdose)
        if m is None:
            log.warning("%s: mask %s for %r not found, not applied", sub, mk["file"], name)
        else:
            show &= np.nan_to_num(m, nan=-np.inf) > float(mk.get("thr", 0))
    if spec.get("threshold") is not None:
        show &= np.nan_to_num(data, nan=-np.inf) >= float(spec["threshold"])
    if not show.any():
        log.warning("%s: flatmap %r has no voxels to show", sub, name)
        return None
    return data, show


def color_limits(spec: dict, vals: np.ndarray) -> tuple[float, float]:
    """vmin/vmax from the spec; null = 2nd/98th percentile of vals (symmetric for diverging colormaps)."""
    cmap = spec.get("cmap", "viridis")
    vmin, vmax = spec.get("vmin"), spec.get("vmax")
    if cmap in DIVERGING and (vmin is None or vmax is None):
        lim = float(np.nanpercentile(np.abs(vals), 98))
        vmin, vmax = (-lim if vmin is None else vmin), (lim if vmax is None else vmax)
    vmin = float(np.nanpercentile(vals, 2)) if vmin is None else float(vmin)
    vmax = float(np.nanpercentile(vals, 98)) if vmax is None else float(vmax)
    return vmin, vmax


def _volume(cortex, sub, xfm, data, show, spec, vmin, vmax):
    # pycortex Volume is (z, y, x) in its own voxel order: pass the data transposed
    vol = np.where(show, data, np.nan).astype(np.float32)
    return cortex.Volume(vol.T, sub, xfm, cmap=spec.get("cmap", "viridis"), vmin=vmin, vmax=vmax)


def _flat_figure(cortex, v, c: dict, colorbar: bool, height: int | None = None):
    return cortex.quickflat.make_figure(
        v, with_curvature=True, with_rois=False, with_sulci=False, with_labels=False, with_colorbar=colorbar,
        sampler=c.get("sampler", "nearest"), height=int(height or c.get("height", 1024)),
        curvature_brightness=c.get("curvature_brightness", 0.62),
        curvature_contrast=c.get("curvature_contrast", 0.28))


def render(settings: dict, sub) -> list:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cortex = _cortex(settings)
    sub = sub_label(sub, settings)
    if sub not in cortex.db.subjects:
        log.warning("%s not in the pycortex database %s: no flatmaps (skipped)", sub, cortex.db.filestore)
        return []
    try:
        xfm = ensure_transform(cortex, settings, sub)
    except FileNotFoundError as e:
        log.warning("%s: no flatmaps (skipped): %s", sub, e)
        return []
    c = settings["flatmaps"]
    overlay = Path(cortex.db.filestore) / sub / "overlays.svg"
    to_overlay = bool(c.get("add_to_overlays", False))
    if to_overlay:
        import shutil
        import time

        if not overlay.exists():
            raise FileNotFoundError(f"{overlay} missing")
    backed_up = False
    fig_dir = out_dir(settings, "figures", sub) / f"{sub}_flatmaps"
    fig_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for name, spec, contrast, dose, dpair in iter_maps(settings):
        res = prepare_map(settings, sub, spec, contrast, dose, dpair, name)
        if res is None:
            continue
        data, show = res
        vmin, vmax = color_limits(spec, data[show])
        v = _volume(cortex, sub, xfm, data, show, spec, vmin, vmax)
        fig = _flat_figure(cortex, v, c, colorbar=True)
        fig.suptitle(f"{sub}  {name}  ({int(show.sum())} voxels shown; range {vmin:.3g} to {vmax:.3g})",
                     color="k", fontsize=11)
        out = fig_dir / f"{sub}_{re.sub(r'[^A-Za-z0-9]+', '_', name).strip('_')}.png"
        fig.savefig(out, dpi=int(c.get("dpi", 100)), facecolor="white", bbox_inches="tight")
        plt.close(fig)
        written.append(out)
        log.info("%s: flatmap %s -> %s", sub, name, out.name)
        if to_overlay:
            exists = f'inkscape:label="img_{name}"' in overlay.read_text(errors="ignore")
            if exists and not c.get("overlay_replace", False):
                log.info("%s: overlays.svg already has layer img_%s, skipped", sub, name)
            else:
                if not backed_up:          # one backup per run, only if something is actually changed
                    backup = overlay.with_name(f"overlays.svg.bak-{time.strftime('%Y%m%d-%H%M%S')}")
                    shutil.copy2(overlay, backup)
                    backed_up = True
                    log.info("%s: backed up overlays.svg -> %s", sub, backup.name)
                if exists:
                    n = _remove_layer(overlay, f"img_{name}")
                    log.info("%s: removed %d old layer(s) img_%s", sub, n, name)
                cortex.utils.add_roi(v, name=name, open_inkscape=False, add_path=False, with_colorbar=False,
                                     with_curvature=False, sampler=c.get("sampler", "nearest"))
                log.info("%s: added layer img_%s to overlays.svg", sub, name)
    return written


def _fig_to_array(fig) -> np.ndarray:
    """Rendered RGB(A) array of a figure, cropped to its non-white content."""
    fig.canvas.draw()
    img = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    nonwhite = (img < 250).any(-1)
    rows, cols = np.where(nonwhite)
    if rows.size:
        img = img[rows.min():rows.max() + 1, cols.min():cols.max() + 1]
    return img


def render_group(settings: dict, subs=None) -> list:
    """Group figures: one row per subject, one column per flatmap (flatmaps.group_figures).

    Column titles: the map name without the CTS/HRF prefix ("delta" -> "Δ"), or ``labels: {map name: label}``
    in the figure entry. Colour limits are shared by all columns from the same maps entry (spec vmin/vmax, else percentiles pooled over subjects), with one
    colorbar per column. Output: figures/group/group_flatmaps_<figure>.png."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize

    from .config import discover_subjects

    cortex = _cortex(settings)
    c = settings["flatmaps"]
    g = c.get("group") or {}
    subs = [sub_label(s, settings) for s in subs] if subs else discover_subjects(settings, None, require_bold=False)
    subs = [s for s in subs if s in cortex.db.subjects]
    xfms = {}
    for s in subs:
        try:
            xfms[s] = ensure_transform(cortex, settings, s)
        except FileNotFoundError as e:
            log.warning("group flatmaps: %s left out: %s", s, e)
    subs = [s for s in subs if s in xfms]
    if not subs:
        log.warning("group flatmaps: no subjects in the pycortex database %s", cortex.db.filestore)
        return []
    maps = {name: (spec, ct, ds, dp) for name, spec, ct, ds, dp in iter_maps(settings)}
    out_root = out_dir(settings, "figures") / "group"
    out_root.mkdir(parents=True, exist_ok=True)
    written = []
    if (settings["masks"].get("roi_sources") and (c.get("roi_overview") or {}).get("enabled", True)):
        ov = render_roi_overview(settings, subs, cortex, out_root)
        if ov is not None:
            written.append(ov)
    tile_h = int(g.get("tile_height", 400))
    for figspec in g.get("figures", []):
        cols = [m for m in figspec["maps"] if m in maps]
        for m in set(figspec["maps"]) - set(cols):
            log.warning("group flatmaps %s: no map named %r in flatmaps.maps", figspec["name"], m)
        if not cols:
            continue
        # pass 1: data, pass 2: shared limits per column, then render tiles
        prepared = {(s, m): prepare_map(settings, s, *maps[m], name=m) for s in subs for m in cols}
        rows = [s for s in subs if any(prepared[(s, m)] is not None for m in cols)]
        for s in set(subs) - set(rows):
            log.warning("group flatmaps %s: %s has none of the maps, left out", figspec["name"], s)
        if not rows:
            continue
        limits = {}      # shared by all columns from the same maps entry (e.g. all doses of n, all contrasts of dA)
        for m in cols:
            same = [mm for mm in cols if maps[mm][0] is maps[m][0]]
            vals = [d[sh] for (s, mm), r in prepared.items() if mm in same and r is not None for d, sh in [r]]
            limits[m] = color_limits(maps[m][0], np.concatenate(vals)) if vals else (0.0, 1.0)
        tiles = {}
        for s in rows:
            xfm = xfms[s]
            for m in cols:
                r = prepared[(s, m)]
                if r is None:
                    continue
                v = _volume(cortex, s, xfm, *r, maps[m][0], *limits[m])
                fig = _flat_figure(cortex, v, c, colorbar=False, height=tile_h)
                tiles[(s, m)] = _fig_to_array(fig)
                plt.close(fig)
        h, w = next(iter(tiles.values())).shape[:2] if tiles else (tile_h, 2 * tile_h)
        cw, ch = float(g.get("tile_width_in", 2.6)), float(g.get("tile_width_in", 2.6)) * h / w
        fig, axes = plt.subplots(len(rows) + 1, len(cols), squeeze=False,
                                 figsize=(cw * len(cols) + 0.8, ch * len(rows) + 1.4),
                                 gridspec_kw={"height_ratios": [1] * len(rows) + [0.12], "wspace": 0.03,
                                              "hspace": 0.04})
        for j, m in enumerate(cols):
            for i, s in enumerate(rows):
                ax = axes[i, j]
                ax.set_xticks([]), ax.set_yticks([])
                for sp in ax.spines.values():
                    sp.set_visible(False)
                if (s, m) in tiles:
                    ax.imshow(tiles[(s, m)], aspect="auto", interpolation="antialiased")
                else:
                    ax.text(0.5, 0.5, "n/a", ha="center", va="center", color="0.5", transform=ax.transAxes)
                if i == 0:
                    import textwrap

                    label = (figspec.get("labels") or {}).get(m) or re.sub(r"^(CTS|HRF) ", "", m).replace("delta ", "Δ ")
                    ax.set_title(textwrap.fill(label, int(g.get("title_wrap", 24))), fontsize=9)
                if j == 0:
                    ax.set_ylabel(s, fontsize=9, rotation=0, ha="right", va="center")
            axes[-1, j].set_axis_off()
            cax = axes[-1, j].inset_axes([0.12, 0.0, 0.76, 1.0])      # gaps between neighbouring colorbars
            sm = ScalarMappable(norm=Normalize(*limits[m]), cmap=maps[m][0].get("cmap", "viridis"))
            cb = fig.colorbar(sm, cax=cax, orientation="horizontal")
            cb.ax.tick_params(labelsize=7)
            cb.locator = matplotlib.ticker.MaxNLocator(4)
            cb.update_ticks()
        title = figspec.get("title", figspec["name"])
        fig_h = fig.get_size_inches()[1]
        fig.subplots_adjust(top=1 - 0.85 / fig_h)          # fixed room (inches) for up to 3-line column titles
        fig.suptitle(f"{title}  (n = {len(rows)})", fontsize=12, y=1 - 0.05 / fig_h, va="top")
        out = out_root / f"group_flatmaps_{re.sub(r'[^A-Za-z0-9_]+', '', figspec['name'])}.png"
        fig.savefig(out, dpi=int(g.get("dpi", 150)), facecolor="white", bbox_inches="tight")
        plt.close(fig)
        written.append(out)
        log.info("group flatmaps: %s (%d subjects x %d maps) -> %s", figspec["name"], len(rows), len(cols), out)
    return written


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="hrf_analysis flatmaps", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--settings")
    p.add_argument("--set", dest="overrides", action="append", default=[])
    p.add_argument("--sub", nargs="+", required=True)
    p.add_argument("--task", default=None)
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s: %(message)s",
                        datefmt="%H:%M:%S")
    settings = load_settings(args.settings, args.overrides, task=args.task)
    for s in [x for x in args.sub if x != "all"]:
        render(settings, s)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


def _roi_volume(settings: dict, sub: str, roi: str, cache: dict) -> np.ndarray | None:
    """ROI mask from masks.roi_sources / masks.roi_groups (no pandas / nilearn: viz environment)."""
    if roi in cache:
        return cache[roi]
    m = settings["masks"]
    groups = m.get("roi_groups") or {}
    out = None
    if roi in groups:
        parts = [p for p in (_roi_volume(settings, sub, r, cache) for r in groups[roi]) if p is not None]
        out = np.logical_or.reduce(parts) if parts else None
    elif ":" in roi:
        src, name = roi.split(":", 1)
        pat = (m.get("roi_sources") or {}).get(src)
        p = settings["paths"]["output"] / pat.format(sub=sub, roi=name) if pat else None
        if p is not None and p.exists():
            out = np.asanyarray(nib.load(p).dataobj) > 0
    cache[roi] = out
    return out


def render_roi_overview(settings: dict, subs: list, cortex, out_root: Path) -> Path | None:
    """All subjects' ROIs (flatmaps.roi_overview.rois, outlines + labels) on their HRF-task FIR cvR2 flatmap: one
    group figure (figures/group/group_flatmaps_ROIs_HRFcvR2.png) and one file per participant
    (figures/sub-XX/sub-XX_flatmaps/sub-XX_HRF_FIR_cvR2_wang_rois.png)."""
    import matplotlib.pyplot as plt
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize
    from scipy import ndimage

    c = settings["flatmaps"]
    o = c.get("roi_overview") or {}
    if not o.get("enabled", True):
        return None
    rois = o.get("rois", ["V1", "V2", "V3", "hV4", "V3AB", "LO", "TO", "VO", "IPS"])
    thr, vmax = float(o.get("thr", 0.025)), float(o.get("vmax", 0.4))
    height = int(o.get("tile_height", 1024))
    tiles = []
    for sub in subs:
        data, _ = _load_combined(settings, sub, o.get("file", "fir/{sub}/{ses}/{sub}_{ses}_task-HRF_desc-cvr2.nii.gz"),
                                 o.get("task", "HRF"))
        if data is None:
            log.warning("ROI overview: no HRF cvR2 for %s, left out", sub)
            continue
        cache = {}
        lab = np.zeros(data.shape, np.float32)
        found = []
        for k, r in enumerate(rois, start=1):
            m = _roi_volume(settings, sub, r, cache)
            if m is not None:
                lab[m & (lab == 0)] = k
                found.append(r)
        if not found:
            log.warning("ROI overview: no ROI masks for %s (run the rois step), left out", sub)
            continue
        xfm = ensure_transform(cortex, settings, sub)
        v = cortex.Volume(np.where(np.nan_to_num(data, nan=-1) >= thr, data, np.nan).T.astype(np.float32), sub, xfm,
                          cmap=o.get("cmap", "hot"), vmin=thr, vmax=vmax)
        fig = _flat_figure(cortex, v, c, colorbar=False, height=height)
        ax = fig.axes[0]
        lv = cortex.Volume(np.where(lab > 0, lab, np.nan).T, sub, xfm, vmin=0, vmax=len(rois))
        img, ext = cortex.quickflat.make_flatmap_image(lv, height=height, sampler="nearest")
        img = np.nan_to_num(np.asarray(img, float), nan=0).round()
        ys, xs = np.linspace(ext[3], ext[2], img.shape[0]), np.linspace(ext[0], ext[1], img.shape[1])
        for k, name in enumerate(rois, start=1):
            mk = img == k
            if not mk.any():
                continue
            ax.contour(xs, ys, mk.astype(float), levels=[0.5], colors=o.get("outline_color", "deepskyblue"),
                       linewidths=1.0)
            comp, n = ndimage.label(mk)
            sizes = ndimage.sum(mk, comp, range(1, n + 1))
            for ci in np.argsort(sizes)[::-1][:2]:          # one label per hemisphere (largest pieces)
                if sizes[ci] < 0.15 * sizes.max():
                    continue
                cy, cx = ndimage.center_of_mass(comp == ci + 1)
                ax.text(np.interp(cx, np.arange(len(xs)), xs), np.interp(cy, np.arange(len(ys)), ys), name,
                        color="white", fontsize=int(o.get("label_size", 12)), fontweight="bold", ha="center",
                        va="center", bbox=dict(boxstyle="round,pad=0.12", fc="black", alpha=0.55, lw=0))
        tiles.append((sub, _fig_to_array(fig)))
        # the same map as its own file per participant, with title and colorbar
        fig.suptitle(f"{sub}  HRF-task FIR cvR2 (mean over sessions, >= {thr}) with Wang et al. (2015) ROIs",
                     color="k", fontsize=11)
        cax = fig.add_axes([0.4, 0.06, 0.2, 0.02])
        cb = fig.colorbar(ScalarMappable(norm=Normalize(thr, vmax), cmap=o.get("cmap", "hot")), cax=cax,
                          orientation="horizontal")
        cb.ax.tick_params(labelsize=8)
        sdir = out_dir(settings, "figures", sub) / f"{sub}_flatmaps"
        sdir.mkdir(parents=True, exist_ok=True)
        fig.savefig(sdir / f"{sub}_HRF_FIR_cvR2_wang_rois.png", dpi=int(c.get("dpi", 100)), facecolor="white",
                    bbox_inches="tight")
        plt.close(fig)
        log.info("ROI overview: %s (%d ROIs)", sub, len(found))
    if not tiles:
        return None
    ncol = min(int(o.get("columns", 3)), len(tiles))
    nrow = int(np.ceil(len(tiles) / ncol))
    h, w = tiles[0][1].shape[:2]
    tw = float(o.get("tile_width_in", 7.0))
    fig, axes = plt.subplots(nrow, ncol, figsize=(tw * ncol, tw * h / w * nrow + 2.0), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, (sub, im) in zip(axes.flat, tiles):
        ax.imshow(im)
        ax.set_title(sub, fontsize=12)
    fig.subplots_adjust(left=0.01, right=0.99, top=1 - 0.9 / fig.get_size_inches()[1],
                        bottom=1.0 / fig.get_size_inches()[1], wspace=0.02, hspace=0.08)
    cax = fig.add_axes([0.3, 0.45 / fig.get_size_inches()[1], 0.4, 0.15 / fig.get_size_inches()[1]])
    cb = fig.colorbar(ScalarMappable(norm=Normalize(thr, vmax), cmap=o.get("cmap", "hot")), cax=cax,
                      orientation="horizontal")
    cb.set_label(f"HRF-task FIR cvR2 (mean over sessions, >= {thr})", fontsize=10)
    cons = (settings.get("rois") or {}).get("cons_default", "balanced")
    fig.suptitle(f"Wang et al. (2015) ROIs ({cons} masks) on HRF-task FIR cvR2\n(n = {len(tiles)})", fontsize=13,
                 y=1 - 0.1 / fig.get_size_inches()[1], va="top")
    out = out_root / "group_flatmaps_ROIs_HRFcvR2.png"
    fig.savefig(out, dpi=int(o.get("dpi", 150)), facecolor="white", bbox_inches="tight")
    plt.close(fig)
    log.info("ROI overview (%d subjects) -> %s", len(tiles), out)
    return out
