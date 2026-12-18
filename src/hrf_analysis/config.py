"""Settings, labels, output paths and subject/session discovery."""

from __future__ import annotations

import copy
import logging
import re
from pathlib import Path

import yaml

log = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SETTINGS = REPO_ROOT / "settings.yml"

# Output folders, relative to paths.output
STAGES = {
    "masks": "masks",
    "confounds": "confounds",
    "fir": "fir",
    "glmsingle": "glmsingle",
    "twostage": "twostage",
    "durationmaps": "durationmaps",
    "summary": "summary",
    "figures": "figures",
}


def _parse_value(text: str):
    """Parse a CLI override value with YAML rules (numbers, bools, lists, null)."""
    return yaml.safe_load(text)


def apply_overrides(settings: dict, overrides: list[str] | None) -> dict:
    """Apply ``a.b.c=value`` overrides to a settings dict (in place) and return it."""
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"Override {item!r} must look like key.sub=value")
        key, value = item.split("=", 1)
        node = settings
        parts = key.split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = _parse_value(value)
    return settings


def _resolve_paths(paths: dict) -> dict:
    """Resolve ${key} references between entries of the paths block."""
    resolved: dict[str, str] = {}
    pattern = re.compile(r"\$\{(\w+)\}")
    for _ in range(len(paths) + 1):
        changed = False
        for key, value in paths.items():
            value = str(value)
            new = pattern.sub(lambda m: str(resolved.get(m.group(1), paths.get(m.group(1), m.group(0)))), value)
            if resolved.get(key) != new:
                resolved[key] = new
                changed = True
        if not changed:
            break
    unresolved = {k: v for k, v in resolved.items() if "${" in v}
    if unresolved:
        raise ValueError(f"Unresolved path references: {unresolved}")
    return {k: Path(v).expanduser() for k, v in resolved.items()}


def _deep_merge(base: dict, extra: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (extra or {}).items():
        out[k] = _deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out


def select_task(settings: dict, task: str) -> dict:
    """Settings for one task: ``data.task`` set, ``tasks.<task>`` applied.

    ``tasks.<task>`` may hold ``stimdur``, ``conditions`` (name -> list of [pulse onset s, pulse duration s] relative
    to event onset, in design-matrix column order), ``glmsingle_drop`` (condition names left out of GLMsingle) and
    blocks merged into the top-level settings (e.g. ``fir``, ``glmsingle``). The pseudo-task of the joint GLMsingle fit
    (``joint.name``, default HRFCTS) uses the conditions of its member tasks.
    """
    s = copy.deepcopy(settings)
    tasks = s.get("tasks") or {}
    joint = s.get("joint") or {}
    s["data"]["task"] = task
    if task == joint.get("name", "HRFCTS") and task not in tasks:
        s["data"]["conditions"] = {}
        for t in joint.get("tasks", []):
            sub_s = select_task(settings, t)
            drop = set(sub_s["data"].get("glmsingle_drop", []))
            s["data"]["conditions"].update({c: v for c, v in sub_s["data"]["conditions"].items() if c not in drop})
        s["data"]["stimdur"] = joint.get("stimdur", s["data"].get("stimdur"))
        s["data"]["glmsingle_drop"] = []
        # targets of the first member task that defines its own (CTS), so the joint fit's ROI-average
        # pseudo-voxels are the target task's regions
        for t in joint.get("tasks", []):
            if "targets" in (tasks.get(t) or {}):
                s["targets"] = copy.deepcopy(tasks[t]["targets"])
                break
        return _deep_merge(s, {k: v for k, v in joint.items() if k in ("slurm", "glmsingle")})
    spec = tasks.get(task)
    if spec is None:
        if tasks:
            raise ValueError(f"task {task!r} not in settings 'tasks' ({sorted(tasks)})")
        s["data"].setdefault("conditions", {"stim": [[0.0, s["data"]["stimdur"]]]})
        return s
    spec = copy.deepcopy(spec)
    for key in ("stimdur", "conditions", "glmsingle_drop", "predictions"):
        if key in spec:
            s["data"][key] = spec.pop(key)
    s["data"].setdefault("conditions", {"stim": [[0.0, s["data"]["stimdur"]]]})
    s["data"].setdefault("glmsingle_drop", [])
    return _deep_merge(s, spec)


def condition_names(settings: dict) -> list[str]:
    return list(settings["data"]["conditions"])


def load_settings(path: str | Path | None = None, overrides: list[str] | None = None, task: str | None = None) -> dict:
    """Load settings.yml, select the task, apply overrides, resolve paths (``paths`` become Path objects)."""
    path = Path(path) if path else DEFAULT_SETTINGS
    with open(path) as f:
        settings = yaml.safe_load(f)
    settings = select_task(settings, task or settings["data"]["task"])
    settings = apply_overrides(settings, overrides)
    settings["paths"] = _resolve_paths(settings["paths"])
    settings["_source"] = str(path.resolve())
    _check_replacement_doses(settings)
    return settings


# ---------------------------------------------------------------------------
# Labels
# ---------------------------------------------------------------------------
def sub_label(sub, settings: dict | None = None) -> str:
    zfill = settings["data"].get("sub_zfill", 2) if settings else 2
    return f"sub-{str(sub).removeprefix('sub-').zfill(zfill)}"


def ses_label(ses) -> str:
    return f"ses-{str(ses).removeprefix('ses-').zfill(2)}"


def out_dir(settings: dict, stage: str, sub=None, ses=None, create: bool = True) -> Path:
    """``<output>/<stage>/sub-XX[/ses-YY]``."""
    if stage not in STAGES:
        raise ValueError(f"Unknown stage {stage!r}; choose from {sorted(STAGES)}")
    path = settings["paths"]["output"] / STAGES[stage]
    if sub is not None:
        path = path / sub_label(sub, settings)
    if ses is not None:
        path = path / ses_label(ses)
    if create:
        path.mkdir(parents=True, exist_ok=True)
    return path


def file_prefix(settings: dict, sub, ses=None) -> str:
    d = settings["data"]
    parts = [sub_label(sub, settings)]
    if ses is not None:
        parts.append(ses_label(ses))
    parts.append(f"task-{d['task']}")
    return "_".join(parts)


# ---------------------------------------------------------------------------
# Discovery
# ---------------------------------------------------------------------------
def design_path(settings: dict, sub, ses) -> Path:
    s, se = sub_label(sub, settings), ses_label(ses)
    task = settings["data"]["task"]
    return settings["paths"]["design_matrices"] / s / se / f"{s}_{se}_task-{task}_dms.npy"


def replaced_sessions(settings: dict) -> set[tuple[str, str]]:
    """(sub-XX, ses-YY) pairs replaced by another session (``data.session_replacements``:
    {sub: {replacing session: replaced session}}), e.g. a session repeated because of data-collection problems."""
    out = set()
    for sub, m in ((settings.get("data") or {}).get("session_replacements") or {}).items():
        for new, old in (m or {}).items():
            out.add((sub_label(sub, settings), ses_label(old)))
    return out


def _check_replacement_doses(settings: dict) -> None:
    """Warn if a replacing session's dose (group.conditions_file) differs from the replaced one's."""
    import csv

    reps = (settings.get("data") or {}).get("session_replacements") or {}
    f = (settings.get("group") or {}).get("conditions_file")
    if not reps or not f:
        return
    path = Path(f).expanduser()
    path = path if path.is_absolute() else REPO_ROOT / path
    if not path.exists():
        return
    with open(path, newline="") as fh:
        rows = list(csv.reader(fh))
    header = rows[0][1:]
    table = {r[0].strip(): dict(zip(header, (v.strip() for v in r[1:]))) for r in rows[1:] if r}
    for sub, m in reps.items():
        d = table.get(sub_label(sub, settings), {})
        for new, old in (m or {}).items():
            a, b = d.get(ses_label(new)), d.get(ses_label(old))
            if a != b:
                log.warning("session_replacements %s: %s (%s) replaces %s (%s) but the doses differ",
                            sub_label(sub, settings), ses_label(new), a, ses_label(old), b)


def discover_sessions(settings: dict, subs=None, require_bold: bool = True) -> list[tuple[str, str]]:
    """All (sub-XX, ses-YY) with an HRF design matrix (and, optionally, BOLD runs in aot_prep), without the sessions
    replaced via ``data.session_replacements``."""
    from . import io  # local import to avoid a cycle

    members = io.member_tasks(settings)
    if members:                      # joint pseudo-task: sessions present for every member task
        sets = [set(discover_sessions(select_task(settings, t), subs, require_bold)) for t in members]
        return sorted(set.intersection(*sets))
    root = settings["paths"]["design_matrices"]
    task = settings["data"]["task"]
    wanted = {sub_label(s, settings) for s in subs} if subs else None
    pairs = []
    replaced = replaced_sessions(settings)
    for f in sorted(root.glob(f"sub-*/ses-*/sub-*_ses-*_task-{task}_dms.npy")):
        sub, ses = f.parts[-3], f.parts[-2]
        if wanted and sub not in wanted:
            continue
        if (sub, ses) in replaced:
            log.debug("%s %s: replaced (data.session_replacements), skipped", sub, ses)
            continue
        import numpy as np

        if np.load(f, mmap_mode="r").shape[0] == 0:
            log.warning("%s %s: design has no runs (%s), skipping", sub, ses, f.name)
            continue
        if require_bold and not io.find_bold_runs(settings, sub, ses):
            log.warning("%s %s: design found but no BOLD runs, skipping", sub, ses)
            continue
        pairs.append((sub, ses))
    return pairs


def discover_subjects(settings: dict, subs=None, require_bold: bool = True) -> list[str]:
    return sorted({sub for sub, _ in discover_sessions(settings, subs, require_bold)})


def result_path(settings: dict, stream: str, sub, ses, desc: str, ext: str = "nii.gz", create: bool = True) -> Path:
    """``<output>/<stream>/sub-XX/ses-YY/sub-XX_ses-YY_task-HRF_desc-<desc>.<ext>`` (stream: fir | glmsingle)."""
    return out_dir(settings, stream, sub, ses, create=create) / f"{file_prefix(settings, sub, ses)}_desc-{desc}.{ext}"
