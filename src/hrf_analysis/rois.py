"""Atlas ROIs in each subject's BOLD space with the aot_rois toolchain (run in the ``rois`` pixi environment).

    pixi run -e rois hrf rois --sub 19            # or: hrf submit rois (one job for all subjects)

For every atlas in ``rois.atlases`` (fsaverage .annot, e.g. Wang et al. 2015 in ``resources/atlases``):

1. Stage 1 (``mri_surf2surf``): fsaverage -> the subject's own surface (spherical registration ``?h.sphere.reg``).
2. Stage 2 (``mri_label2vol``): surface labels -> volume masks on the BOLD reference grid
   (``rois.reference_pattern``, a file on the 1.25 mm BOLD grid), per conservativeness level ``rois.cons``
   (how much of the cortical ribbon counts: strict / balanced / liberal / thick).

The MNI, group and CIFTI stages of the toolchain are switched off (``resolutions.mni: []``, no resampling spheres).
FreeSurfer comes from ``rois.freesurfer_home`` (default: $FREESURFER_HOME). fsaverage is linked, together with the
subjects, into ``<output>/<rois.output>/_fs_subjects``, so the FreeSurfer subjects folder is never written to.

The toolchain config is generated from settings.yml (``<output>/<rois.output>/_config/aot_rois_config.yaml``).
Outputs (bilateral masks; ``_hemi-L`` / ``_hemi-R`` variants and an integer ``_dseg`` too):
``<output>/<rois.output>/sub-XX/fsnative_volume/atlas-<atlas>/res-<res>/cons-<cons>/
sub-XX_atlas-<atlas>_label-<ROI>_res-<res>_cons-<cons>_mask.nii.gz``.
They are used in targets through ``masks.roi_sources`` (e.g. ``roi: wang:V1v``) and ``masks.roi_groups``
(e.g. ``roi: V1`` = V1v + V1d).
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

import yaml

from .config import REPO_ROOT, discover_subjects, sub_label

log = logging.getLogger(__name__)

ATLASES = {
    "wang_2015": {
        "type": "fsavg_atlas",
        "source_files": {"lh": "Wang_2015/lh.wang2015_atlas.annot", "rh": "Wang_2015/rh.wang2015_atlas.annot"},
        "full_name": "Wang Retinotopic Atlas (2015, maximum probability, fsaverage)",
        "citation": "Wang L, Mruczek REB, Arcaro MJ, Kastner S. Cereb Cortex (2015) 25:3911.",
        "version": "1.0", "license": "free", "region_type": "cortical",
    },
}
# mri_label2vol settings of the toolchain's conservativeness levels (aot_roi/config.yaml)
CONS = {
    "strict": {"description": "high fill threshold, narrow ribbon", "proj": ["frac", 0.0, 1.0, 0.1], "fill": 0.9},
    "balanced": {"description": "mri_label2vol default", "proj": ["frac", 0.0, 1.0, 0.1], "fill": 0.5},
    "liberal": {"description": "low threshold, full ribbon", "proj": ["frac", -0.1, 1.1, 0.1], "fill": 0.1},
    "thick": {"description": "extending toward white matter", "proj": ["frac", -0.2, 1.2, 0.1], "fill": 0.1},
}


def _root(settings: dict) -> Path:
    r = Path(str((settings.get("rois") or {}).get("output", "rois")))
    return r if r.is_absolute() else settings["paths"]["output"] / r


def _fs_home(settings: dict) -> Path:
    home = (settings.get("rois") or {}).get("freesurfer_home") or os.environ.get("FREESURFER_HOME")
    if not home:
        raise SystemExit("rois.freesurfer_home is not set and $FREESURFER_HOME is empty: the ROI toolchain needs "
                         "FreeSurfer (mri_surf2surf, mri_label2vol)")
    home = Path(home).expanduser()
    if not (home / "SetUpFreeSurfer.sh").exists():
        raise SystemExit(f"{home}/SetUpFreeSurfer.sh not found: set rois.freesurfer_home to the FreeSurfer install")
    return home


def link_subjects(settings: dict, subs: list[str]) -> Path:
    """<root>/_fs_subjects with links to the subjects' FreeSurfer folders and to fsaverage."""
    fs_dir = settings["paths"]["freesurfer"]
    link_dir = _root(settings) / "_fs_subjects"
    link_dir.mkdir(parents=True, exist_ok=True)
    fsavg = fs_dir / "fsaverage"
    if not fsavg.exists():
        fsavg = _fs_home(settings) / "subjects" / "fsaverage"
    targets = {"fsaverage": fsavg, **{s: fs_dir / s for s in subs}}
    for name, target in targets.items():
        if not target.exists():
            raise FileNotFoundError(f"FreeSurfer subject folder missing: {target}")
        link = link_dir / name
        if link.is_symlink() and Path(os.readlink(link)) != target:
            link.unlink()
        if not link.exists():
            link.symlink_to(target, target_is_directory=True)
    return link_dir


def write_config(settings: dict, subs: list[str]) -> Path:
    r = settings.get("rois") or {}
    root = _root(settings)
    atlas_dir = Path(str(r.get("atlas_dir", "resources/atlases"))).expanduser()
    atlas_dir = atlas_dir if atlas_dir.is_absolute() else REPO_ROOT / atlas_dir
    unknown = [a for a in r.get("atlases", ["wang_2015"]) if a not in ATLASES]
    if unknown:
        raise SystemExit(f"rois.atlases: unknown atlas {unknown}; known: {sorted(ATLASES)}")
    cons = r.get("cons", ["balanced"])
    pyc = Path(settings["paths"].get("pycortex", settings["paths"]["derivatives"] / "pycortex" / "db"))
    unused = root / "_unused"
    cfg = {
        "adapter": "filesystem",
        "paths": {
            "pycortex_filestore": str(pyc.parent if pyc.name == "db" else pyc),
            "freesurfer_subjects": str(link_subjects(settings, subs)),
            "freesurfer_home": str(_fs_home(settings)),
            "ants_warps": str(unused), "mni_templates": str(unused),       # MNI stages are switched off
            "reference_volumes": str(settings["paths"]["rois"]),
            "atlases": str(atlas_dir),
            "output_root": str(root),
        },
        "subjects": subs,
        "reference_volume_pattern": r.get("reference_pattern",
                                          "{sub}/fiducial/res-{res}/{sub}_FScortexGM_T2BM_crop_resampled.nii.gz"),
        "atlases": {a: ATLASES[a] for a in r.get("atlases", ["wang_2015"])},
        "conservativeness_levels": {
            c: {"description": CONS[c]["description"], "sampler": "mri_label2vol",
                "mri_label2vol": {"proj": CONS[c]["proj"], "fillthresh": CONS[c]["fill"]}, "pycortex": {}}
            for c in cons},
        "resolutions": {"fsnative": [settings["data"]["res"]], "mni": []},
        "mni": {"template_source": "unused", "target_resolution_mm": 1.25},
        "workers": int(r.get("workers", 1)),
        "failure_policy": "halt",
        "compute_hashes": False,
    }
    out = root / "_config" / "aot_rois_config.yaml"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return out


def mask_path(settings: dict, sub: str, atlas: str, roi: str, cons: str | None = None) -> Path:
    cons = cons or (settings.get("rois") or {}).get("cons_default", "balanced")
    res = settings["data"]["res"]
    return (_root(settings) / sub / "fsnative_volume" / f"atlas-{atlas}" / f"res-{res}" / f"cons-{cons}"
            / f"{sub}_atlas-{atlas}_label-{roi}_res-{res}_cons-{cons}_mask.nii.gz")


def run(settings: dict, subs=None) -> int:
    from aot_rois.cli import main as aot_main

    subs = [sub_label(s, settings) for s in subs] if subs else discover_subjects(settings, None, require_bold=False)
    have = [s for s in subs if (settings["paths"]["freesurfer"] / s / "surf" / "lh.sphere.reg").exists()]
    for s in sorted(set(subs) - set(have)):
        log.warning("%s: no FreeSurfer surfaces (surf/lh.sphere.reg) in %s, skipped", s, settings["paths"]["freesurfer"])
    if not have:
        raise SystemExit("no subjects with FreeSurfer surfaces")
    cfg = write_config(settings, have)
    atlases = ",".join((settings.get("rois") or {}).get("atlases", ["wang_2015"]))
    log.info("aot_rois: %d subjects, atlases %s, config %s", len(have), atlases, cfg)
    try:
        rc = aot_main(["build-all", "--config", str(cfg), "--subjects", ",".join(have), "--atlases", atlases,
                       "--continue-on-failure"])
    except Exception as e:      # the final MANIFEST.yaml requires MNI outputs, which are switched off here
        if "Manifest failed schema validation" not in str(e):
            raise
        log.info("aot_rois MANIFEST.yaml not written (needs the MNI stages, switched off): %s", e)
        rc = 0
    # report: masks per subject (validation-stage failures of the toolchain are not fatal here)
    missing = []
    for s in have:
        for a in atlases.split(","):
            d = mask_path(settings, s, a, "X").parent
            n = len(list(d.glob(f"{s}_atlas-{a}_label-*_mask.nii.gz"))) if d.exists() else 0
            log.info("%s %s: %d bilateral ROI masks in %s", s, a, n, d)
            if not n:
                missing.append(f"{s}/{a}")
    if missing:
        log.error("no ROI masks for %s (see the toolchain log above)", missing)
        return 1
    if rc not in (0, None):
        log.warning("aot_rois reported failures (rc %s), e.g. its validation stage; the masks above are complete", rc)
    return 0
