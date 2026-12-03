"""Simulation check: can session differences in HRF shape (plus noise) produce session differences in the CTS
exponent n, when the neural compression is identical?

Per subject and session (target region from ``simcheck.targets``):

1. Real ROI-average CTS time series (PSC). The full FIR model (all conditions + nuisance) is fitted; its residuals
   are realistic noise, and its nuisance part is kept and added back.
2. The session's HRF in these voxels, measured from the HRF task: a double gamma fitted to the voxels' mean FIR
   (two-stage FIR source) and the most common GLMsingle library index (two-stage GLMsingle source).
3. Simulated CTS responses with the SAME neural law in every session, response area = A * d**n_true per single
   pulse (isi_64: each pulse independently, i.e. full recovery), convolved with:
   - scenario ``own``: each session's own measured HRF;
   - scenario ``common``: one HRF for all sessions (the first session of the reference dose, else the first).
4. Noise: the session's residuals, phase-randomised per run (same spectrum, new realisation each repetition).
5. Estimation as in the pipeline: FIR (shape-free), two-stage with the FIR-derived HRF, two-stage with the
   GLMsingle-library HRF (the estimator uses the HRF of the scenario's truth: the HRF task would measure it).
   Measures peak / auc / early per condition, power-law fit on single pulses -> n per repetition.

If ``own`` differs between sessions much more than ``common``, HRF shape alone can move n.
Outputs: ``summary/sub-XX/*_desc-simcheck.tsv`` and ``figures/sub-XX/*_target-<t>_simcheck.png``.
"""

from __future__ import annotations

import json
import logging

import nibabel as nib
import numpy as np
import pandas as pd

from . import io
from .config import condition_names, discover_sessions, file_prefix, out_dir, result_path, select_task

log = logging.getLogger(__name__)
MEASURES = ("peak", "auc", "early")


def phase_randomise(x: np.ndarray, rng) -> np.ndarray:
    """Same amplitude spectrum, random phases (real signal), per column."""
    X = np.fft.rfft(x, axis=0)
    ph = rng.uniform(0, 2 * np.pi, X.shape)
    ph[0] = 0
    if x.shape[0] % 2 == 0:
        ph[-1] = 0
    return np.fft.irfft(np.abs(X) * np.exp(1j * ph), n=x.shape[0], axis=0)


def _session_inputs(settings: dict, sub, ses, tname: str) -> dict | None:
    """ROI time series, FIR design, residuals and measured HRFs for one session."""
    from .confounds import load_confounds
    from .fir import build_design
    from .masks import load_session_masks
    from .targets import Context, resolve_targets
    from .twostage import fit_fir_shapes, gamma_bank, glmsingle_bank

    sess = io.load_session(settings, sub, ses)
    m = load_session_masks(settings, sub, ses)
    ctx = Context(settings, sess.sub, sess.ses, sess.ref_img, m)
    targets, _ = resolve_targets(ctx, names=[tname])
    if not targets:
        log.warning("%s %s: simcheck target %s not resolved", sub, ses, tname)
        return None
    mask = targets[0].mask & m["brain"]
    y = np.concatenate([io.psc(io.load_masked(p, mask), settings["psc"]["method"]).mean(1) for p in sess.bold_paths])
    confs = [load_confounds(settings, sub, ses, r) for r in sess.runs] if settings["confounds"].get("n_acompcor") \
        else None
    design = build_design(settings, sess, confs)
    P = np.linalg.pinv(design.X)
    b = P @ y
    resid = y - design.X @ b
    nuis = design.X[:, design.n_fir:] @ b[design.n_fir:]

    ts = settings["twostage"]
    hs = select_task(settings, ts["hrf_task"])
    dt = ts["dt"]
    meta = json.loads(result_path(hs, "fir", sub, ses, "fir", "json", create=False).read_text())
    times = np.array(meta["times"])
    hb = np.asanyarray(nib.load(result_path(hs, "fir", sub, ses, "betas", create=False)).dataobj,
                       dtype=np.float32)[..., : len(times)]
    fir_mean = hb[mask].mean(0)[:, None]
    gi, gr2 = fit_fir_shapes(times, fir_mean, dt, hs["data"]["stimdur"])
    h_fir = gamma_bank(dt)[1][gi[0]]
    gp = result_path(hs, "glmsingle", sub, ses, "hrfindex", create=False)
    h_glms, lib_idx = None, None
    if gp.exists():
        idx = np.asanyarray(nib.load(gp).dataobj).astype(int)[mask]
        idx = idx[idx > 0]
        if len(idx):
            lib_idx = int(np.bincount(idx).argmax()) - 1
            h_glms = glmsingle_bank(dt)[lib_idx]
    return {"sess": sess, "y": y, "design": design, "resid": resid, "nuis": nuis, "h_fir": h_fir, "h_fir_r2": gr2[0],
            "h_glms": h_glms, "lib_idx": lib_idx, "gamma_params": gamma_bank(dt)[0][gi[0]], "n_voxels": int(mask.sum())}


def _measures(times, Y, dt) -> dict:
    from .summarize import hrf_metrics

    return hrf_metrics(times, Y, dt)


def run_simcheck(settings: dict, sub, overwrite: bool = False) -> pd.DataFrame:
    from .fir import fit
    from .group import _durations, fit_power_law, load_conditions
    from .twostage import _design_for, condition_regressors, pulse_response

    sc = settings.get("simcheck") or {}
    ts, d = settings["twostage"], settings["data"]
    if d["task"] != ts["target_task"]:
        raise ValueError(f"simcheck runs on task {ts['target_task']} (use --task {ts['target_task']})")
    dt, rng = ts["dt"], np.random.default_rng(sc.get("seed", 0))
    n_true, A, n_reps = float(sc.get("n_true", 0.3)), float(sc.get("A", 10.0)), int(sc.get("n_reps", 200))
    dur, npulse = _durations(settings)
    names = [c for c in condition_names(settings) if npulse[c] > 0]
    pulses = {c: d["conditions"][c] for c in names}
    single = [c for c in names if npulse[c] == 1]
    # per-condition neural gain so that response area = A * d**n (isi: per pulse, full recovery)
    gains = np.array([A * (pulses[c][0][1] ** n_true) / pulses[c][0][1] for c in names])
    cond, cfg = load_conditions(settings)
    sessions = [s for _, s in discover_sessions(settings, [sub])]
    dsum = settings["summary"]["upsample_dt"]
    n_t = int(round(24.0 / dsum)) + 1

    rows, hrfs = [], []
    for tname in sc.get("targets", []):
        inputs = {}
        for ses in sessions:
            x = _session_inputs(settings, sub, ses, tname)
            if x is not None:
                dose = None
                if cond is not None:
                    hit = cond[(cond["sub"] == x["sess"].sub) & (cond["ses"] == x["sess"].ses)]
                    dose = hit[cfg["label"]].iloc[0] if len(hit) else None
                x["dose"] = dose
                inputs[ses] = x
                hrfs.append({"target": tname, "ses": x["sess"].ses, "dose": dose, "h_fir": x["h_fir"],
                             "h_glms": x["h_glms"], "fit_r2": x["h_fir_r2"], "lib_idx": x["lib_idx"]})
        if not inputs:
            continue
        ref_ses = next((s for s, x in inputs.items() if cfg and x["dose"] == cfg.get("reference")), list(inputs)[0])
        common = inputs[ref_ses]
        for scenario in ("own", "common"):
            for ses, x in inputs.items():
                truth = x if scenario == "own" else common
                sess, design = x["sess"], x["design"]
                # simulated signal with the scenario's true HRF (the FIR-derived double gamma)
                regs = condition_regressors(sess, settings, truth["h_fir"], names, pulses, dt)
                signal = np.concatenate([r @ gains for r in regs])
                run_len = np.cumsum([dm.shape[0] for dm in sess.designs])[:-1]
                noise = np.column_stack([np.concatenate([phase_randomise(seg[:, None], rng)[:, 0]
                                                         for seg in np.split(x["resid"], run_len)])
                                         for _ in range(n_reps)])
                Y = x["nuis"][:, None] + signal[:, None] + noise                  # (T, reps)
                est = {}
                # FIR (shape-free)
                r = fit(design, Y)
                times = design.times
                nb = len(times)
                allnames = condition_names(settings)
                est["fir"] = {c: (times, r["betas"][allnames.index(c) * nb:(allnames.index(c) + 1) * nb])
                              for c in names}
                # two-stage, HRF as the HRF task would measure it under this scenario's truth
                nuis_blocks = [design.X[design.run_idx == k][:, cols] for k, cols in enumerate(design.nuis_cols)]
                for src, h in (("twostage_fir", truth["h_fir"]), ("twostage_glmsingle", truth["h_glms"])):
                    if h is None:
                        continue
                    d2 = _design_for(condition_regressors(sess, settings, h, names, pulses, dt), nuis_blocks)
                    b2 = np.linalg.pinv(d2.X) @ Y
                    tt = np.arange(n_t) * dsum
                    est[src] = {c: (tt, np.interp(tt, np.arange(len(h)) * dt,
                                                  pulse_response(h, pulses[c], dt))[:, None] * b2[k][None])
                                for k, c in enumerate(names)}
                for estimator, curves in est.items():
                    meas = {c: _measures(tc[0], tc[1], dsum) for c, tc in curves.items()}
                    for mm in MEASURES:
                        vals = np.array([meas[c][mm] for c in single])           # (n_single, reps)
                        for rep in range(n_reps):
                            _, n_hat, _ = fit_power_law([dur[c] for c in single], vals[:, rep])
                            rows.append({"target": tname, "scenario": scenario, "ses": sess.ses, "dose": x["dose"],
                                         "estimator": estimator, "measure": mm, "rep": rep, "n": n_hat})
                log.info("simcheck %s %s %s (%s): done", tname, sess.ses, scenario, x["dose"])
    df = pd.DataFrame(rows)
    d_out = out_dir(settings, "summary", sub)
    df.to_csv(d_out / f"{file_prefix(settings, sub)}_desc-simcheck.tsv", sep="\t", index=False)
    summary = (df.groupby(["target", "scenario", "estimator", "measure", "ses", "dose"], dropna=False)["n"]
               .agg(["mean", "std"]).reset_index())
    summary.to_csv(d_out / f"{file_prefix(settings, sub)}_desc-simchecksummary.tsv", sep="\t", index=False)
    if settings["summary"].get("plots", True):
        for tname in df.target.unique():
            plot_simcheck(df[df.target == tname], [h for h in hrfs if h["target"] == tname], n_true, settings, sub,
                          tname, dt)
    return df


def plot_simcheck(df: pd.DataFrame, hrfs: list, n_true: float, settings: dict, sub, tname: str, dt: float) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from .group import STREAM_STYLE

    estimators = [e for e in ("fir", "twostage_fir", "twostage_glmsingle") if e in set(df.estimator)]
    sessions = sorted(df.ses.unique())
    dose = {r["ses"]: r["dose"] for r in hrfs}
    labels = [f"{s}\n{dose.get(s) or ''}" for s in sessions]
    cols = matplotlib.colormaps["viridis"](np.linspace(0.05, 0.85, max(len(sessions), 2)))
    fig = plt.figure(figsize=(4.0 * (len(estimators) + 1), 3.2 * len(MEASURES)))
    gs = fig.add_gridspec(len(MEASURES), len(estimators) + 1)
    ax = fig.add_subplot(gs[:, 0])
    for k, h in enumerate(hrfs):
        t = np.arange(len(h["h_fir"])) * dt
        ax.plot(t, h["h_fir"], color=cols[k], lw=1.8, label=f"{h['ses']} {h['dose'] or ''} (fit r2={h['fit_r2']:.2f})")
        if h["h_glms"] is not None:
            ax.plot(np.arange(len(h["h_glms"])) * dt, h["h_glms"], color=cols[k], lw=1, ls="--")
    ax.set(xlim=(0, 25), xlabel="time (s)", ylabel="impulse response (unit area)",
           title="measured HRFs (HRF task, these voxels)\nsolid: double gamma from FIR, dashed: GLMsingle library")
    ax.legend(frameon=False, fontsize=7)
    for i, mm in enumerate(MEASURES):
        for j, est in enumerate(estimators):
            ax = fig.add_subplot(gs[i, j + 1])
            for off, scen, alpha in ((-0.18, "common", 0.35), (0.18, "own", 0.9)):
                data = [df[(df.estimator == est) & (df.measure == mm) & (df.scenario == scen) & (df.ses == s)]["n"]
                        .dropna().to_numpy() for s in sessions]
                bp = ax.boxplot(data, positions=np.arange(len(sessions)) + off, widths=0.3, patch_artist=True,
                                showfliers=False)
                for patch, c in zip(bp["boxes"], cols):
                    patch.set(facecolor=c, alpha=alpha)
            ax.axhline(n_true, color="r", lw=1, ls="--")
            ax.set_xticks(range(len(sessions)), labels, fontsize=7)
            ax.set_title(f"{STREAM_STYLE.get(est, {'label': est})['label']}: n from {mm}", fontsize=9)
            if j == 0:
                ax.set_ylabel("recovered exponent n")
    fig.suptitle(f"{sub} {tname}: simulated identical neural compression (n_true={n_true}, red); "
                 f"faint boxes: common HRF, solid: each session's own HRF")
    fig.tight_layout()
    fig.savefig(out_dir(settings, "figures", sub) / f"{file_prefix(settings, sub)}_target-{tname}_simcheck.png", dpi=110)
    plt.close(fig)
