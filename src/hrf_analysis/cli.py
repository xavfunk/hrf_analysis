"""Command line: ``python -m hrf_analysis <step> [--sub 19 ...] [--ses 01] [--set key=val ...]``.

Steps: masks (per subject), confounds, fir, glmsingle (per session), summarize (per subject),
group (all subjects with summaries), list (show discovered sessions), submit (SLURM arrays, see slurm.py).
Without --sub, a step runs for every subject/session found in design_matrices + aot_prep.
"""

from __future__ import annotations

import argparse
import logging
import sys

from .config import discover_sessions, discover_subjects, load_settings, ses_label

log = logging.getLogger("hrf_analysis")

PER_SUBJECT = ("masks", "summarize", "simcheck", "durationmaps", "glmsr2masks", "firr2masks", "twostager2masks",
               "flatmaps", "roiseries")
PER_SESSION = ("confounds", "fir", "glmsingle", "twostage")
STEPS = PER_SUBJECT + PER_SESSION + ("group", "durationfigs", "flatmapsgroup", "rois")


def _common(p: argparse.ArgumentParser):
    p.add_argument("--settings", help="settings YAML (default: repo settings.yml)")
    p.add_argument("--task", help="task (default: data.task in settings), e.g. HRF, CTS")
    p.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VAL",
                   help="override a setting, e.g. --set confounds.orthogonalize=fir_design (repeatable)")
    p.add_argument("--sub", nargs="*", help="subject(s), e.g. 19 or sub-19")
    p.add_argument("--ses", nargs="*", help="session(s), e.g. 01")
    p.add_argument("-v", "--verbose", action="store_true")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="hrf_analysis", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = p.add_subparsers(dest="step", required=True)
    for step in STEPS:
        s = sp.add_parser(step)
        _common(s)
        s.add_argument("--overwrite", action="store_true")
        if step in ("fir", "glmsingle"):
            s.add_argument("--targets", nargs="*", help="only these average_before targets")
        if step == "fir":
            s.add_argument("--skip-voxel", action="store_true",
                           help="only (re)fit average_before region targets, e.g. after other sessions finished")
        if step in ("glmsingle", "twostage"):
            s.add_argument("--regions-only", action="store_true",
                           help="only (re)fit average_before region targets (voxel maps of the full fit untouched)")
    s = sp.add_parser("list")
    _common(s)
    s = sp.add_parser("submit")
    _common(s)
    s.add_argument("what", choices=STEPS + ("pipeline",))
    s.add_argument("--dry-run", action="store_true", help="write the job scripts but do not sbatch")
    s.add_argument("--after", help="SLURM job id this submission depends on (afterok)")
    s.add_argument("--overwrite", action="store_true", help="pass --overwrite to every task")
    s.add_argument("--skip-voxel", action="store_true", help="pass --skip-voxel to every fir task (region fits only)")
    s.add_argument("--regions-only", action="store_true", help="pass --regions-only to glmsingle / twostage tasks")
    s.add_argument("--extra", default="", help="other CLI args for every task; write as --extra='--flag value'")
    return p


def run_step(settings: dict, step: str, args) -> None:
    from . import confounds, fir, glmsingle_run, masks, summarize

    if step == "group":
        from .group import run_group

        run_group(settings)
        return
    if step == "durationfigs":
        from .durationmaps import plot_contrast_mosaics

        subs = [s for s in (args.sub or []) if s != "all"] or None     # SLURM passes --sub all for single-task steps
        plot_contrast_mosaics(settings, subs)
        return
    if step in PER_SUBJECT:
        subs = discover_subjects(settings, args.sub)
        if not subs:
            raise SystemExit("no subjects found")
        for sub in subs:
            log.info("=== %s %s ===", step, sub)
            if step == "masks":
                masks.make_masks(settings, sub, overwrite=args.overwrite)
            elif step == "glmsr2masks":
                glmsingle_run.r2_masks(settings, sub)
            elif step in ("firr2masks", "twostager2masks"):
                from .r2masks import threshold_masks

                threshold_masks(settings, sub, "fir" if step == "firr2masks" else "twostage")
            elif step == "durationmaps":
                from .durationmaps import run_durationmaps

                run_durationmaps(settings, sub)
            elif step == "roiseries":
                from .roiseries import run_roiseries

                run_roiseries(settings, sub)
            elif step == "simcheck":
                from .simcheck import run_simcheck

                run_simcheck(settings, sub)
            else:
                summarize.summarize_subject(settings, sub)
        return

    pairs = discover_sessions(settings, args.sub)
    if args.ses:
        wanted = {ses_label(s) for s in args.ses}
        pairs = [(s, se) for s, se in pairs if se in wanted]
    if not pairs:
        raise SystemExit("no sessions found")
    for sub, ses in pairs:
        log.info("=== %s %s %s ===", step, sub, ses)
        if step == "confounds":
            confounds.make_confounds(settings, sub, ses, overwrite=args.overwrite)
        elif step == "fir":
            fir.run_fir(settings, sub, ses, overwrite=args.overwrite, target_names=args.targets,
                        skip_voxel=args.skip_voxel)
        elif step == "glmsingle":
            glmsingle_run.run_glmsingle(settings, sub, ses, overwrite=args.overwrite, target_names=args.targets,
                                        regions_only=getattr(args, "regions_only", False))
        elif step == "twostage":
            from .twostage import run_twostage

            run_twostage(settings, sub, ses, overwrite=args.overwrite, regions_only=getattr(args, "regions_only", False))


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(name)s %(levelname)s: %(message)s", datefmt="%H:%M:%S")
    for noisy in ("nipype", "matplotlib", "nibabel", "fontTools"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    settings = load_settings(args.settings, args.overrides, task=args.task)

    if args.step == "list":
        pairs = discover_sessions(settings, args.sub)
        for sub, ses in pairs:
            print(sub, ses)
        print(f"{len(pairs)} sessions, {len({s for s, _ in pairs})} subjects", file=sys.stderr)
        return 0
    if args.step == "submit":
        from .slurm import submit

        submit(settings, args)
        return 0
    if args.step == "flatmaps":          # pycortex, in the 'viz' pixi env: keep the analysis imports out
        from .flatmaps import render

        for sub in discover_subjects(settings, [s for s in (args.sub or []) if s != "all"] or None):
            render(settings, sub)
        return 0
    if args.step == "rois":              # aot_rois toolchain, in the 'rois' pixi env (one run for all subjects)
        from .rois import run as run_rois

        return run_rois(settings, [s for s in (args.sub or []) if s != "all"] or None)
    if args.step == "flatmapsgroup":     # group flatmap figures (viz env); all subjects in the pycortex db
        from .flatmaps import render_group

        render_group(settings, [s for s in (args.sub or []) if s != "all"] or None)
        return 0
    run_step(settings, args.step, args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
