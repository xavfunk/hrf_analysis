"""SLURM submission: one array job per step, one array task per subject (masks, summarize) or session.

``submit pipeline`` chains (``--dependency=afterok``):

    masks -> confounds -> fir (voxelwise, all sessions) -> fir --skip-voxel (region targets) ┐
                                                        -> glmsingle ───────────────────────┴-> summarize -> group

GLMsingle and the FIR region fits wait for *all* voxelwise FIR fits because fit-based targets (e.g. top-k by FIR
cvR2 of the other sessions) need them: GLMsingle receives those targets as ROI-average pseudo-voxels.
"""

from __future__ import annotations

import logging
import shlex
import subprocess
import time
from pathlib import Path

from .cli import PER_SUBJECT
from .config import REPO_ROOT, discover_sessions, discover_subjects, ses_label

log = logging.getLogger(__name__)
TEMPLATE = REPO_ROOT / "slurm" / "job.sh.tmpl"


def _tasks(settings, step, args) -> list[str]:
    if step == "group":
        return ["all"]          # single task; --sub is ignored by the group step
    if step in PER_SUBJECT:
        return discover_subjects(settings, args.sub)
    pairs = discover_sessions(settings, args.sub)
    if args.ses:
        wanted = {ses_label(s) for s in args.ses}
        pairs = [p for p in pairs if p[1] in wanted]
    return [f"{s} {se}" for s, se in pairs]


def write_job(settings, step, args, extra: str = "", label: str | None = None) -> tuple[Path, int]:
    tasks = _tasks(settings, step, args)
    if not tasks:
        raise SystemExit(f"no tasks for {step}")
    sl = settings["slurm"]
    res = sl["steps"][step]
    stamp = time.strftime("%Y%m%d-%H%M%S")
    label = label or step
    logdir = settings["paths"]["logs"] / label
    jobdir = settings["paths"]["logs"] / "jobs"
    for d in (logdir, jobdir):
        d.mkdir(parents=True, exist_ok=True)
    taskfile = jobdir / f"{label}_{stamp}.tasks"
    taskfile.write_text("\n".join(tasks) + "\n")

    sbatch_extra = []
    if sl.get("partition"):
        sbatch_extra.append(f"#SBATCH --partition={sl['partition']}")
    if sl.get("account"):
        sbatch_extra.append(f"#SBATCH --account={sl['account']}")
    if sl.get("mail_user"):
        sbatch_extra += [f"#SBATCH --mail-user={sl['mail_user']}", "#SBATCH --mail-type=FAIL"]

    cli_args = [f"--set {shlex.quote(o)}" for o in args.overrides]
    if getattr(args, "overwrite", False):
        cli_args.append("--overwrite")
    if getattr(args, "skip_voxel", False):
        if step != "fir":
            raise SystemExit("--skip-voxel only applies to the fir step")
        cli_args.append("--skip-voxel")
    for e in (args.extra, extra):
        if e:
            cli_args.append(e)
    script = TEMPLATE.read_text().format(
        step=step, time=res["time"], mem=res["mem"], cpus=res["cpus"], last=len(tasks) - 1, logdir=logdir,
        sbatch_extra="\n".join(sbatch_extra), extra_lines="\n".join(sl.get("extra_lines") or []),
        taskfile=taskfile, repo=REPO_ROOT, settings=settings["_source"], args=" ".join(cli_args))
    job = jobdir / f"{label}_{stamp}.sh"
    job.write_text(script)
    return job, len(tasks)


def sbatch(job: Path, after: str | None, dry_run: bool) -> str | None:
    cmd = ["sbatch", "--parsable"]
    if after:
        cmd.append(f"--dependency=afterok:{after}")
    cmd.append(str(job))
    if dry_run:
        print("DRY RUN:", " ".join(cmd))
        return "DRYRUN"
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise SystemExit(f"sbatch refused {job.name} (exit {res.returncode}):\n{res.stderr.strip() or res.stdout.strip()}\n"
                         f"job script: {job}\ncheck slurm.partition / slurm.account / the resource requests in settings.yml")
    out = res.stdout.strip()
    job_id = out.split(";")[0]
    print(f"submitted {job.name} as {job_id}" + (f" (after {after})" if after else ""))
    return job_id


def submit(settings: dict, args) -> None:
    if args.what != "pipeline":
        job, n = write_job(settings, args.what, args)
        print(f"{job} ({n} tasks)")
        sbatch(job, args.after, args.dry_run)
        return
    ids = {}
    chain = (  # (label, step, extra CLI args, dependencies)
        ("masks", "masks", "", [args.after] if args.after else []),
        ("confounds", "confounds", "", ["masks"]),
        ("fir", "fir", "", ["confounds"]),
        ("fir-regions", "fir", "--skip-voxel", ["fir"]),
        ("glmsingle", "glmsingle", "", ["fir"]),
        ("summarize", "summarize", "", ["fir-regions", "glmsingle"]),
        ("group", "group", "", ["summarize"]),
    )
    for label, step, extra, deps in chain:
        job, n = write_job(settings, step, args, extra=extra, label=label)
        after = ":".join(ids.get(d, d) for d in deps if d) or None
        if args.dry_run and after:
            after = after.replace("DRYRUN", "<id>")
        ids[label] = sbatch(job, after, args.dry_run)
        print(f"  {label}: {n} tasks")
