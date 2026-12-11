"""Region time series per run with model predictions (step ``roiseries``, per subject, CTS).

For every target of ``roi_grids`` (average_before region targets, e.g. the Wang ROIs): the region-average PSC time
series of every run (fitted nuisance removed: intercept, DCT drift, aCompCor of the FIR model) with on top

- FIR: the fitted task part of the FIR model (one free time course per condition);
- two-stage: the region's double-gamma HRF (fitted to its HRF-task FIR) x one gain per condition;
- CTS model: the same regressors with the condition amplitudes predicted by the compressive temporal summation model
  (Zhou et al. 2018) fitted to this session's two-stage amplitudes (``durationmaps.measure``; null trial at d = 0).

HRF task (one condition): FIR and the double gamma fitted to the session's region FIR curve (twostage grid, amplitude
from that fit, no refit to the time series), convolved with the stimulus events.

Stimulus onsets are marked below each run (colour = duration). One figure per target:
``figures/sub-XX/sub-XX_roiseries/sub-XX_task-CTS_target-<target>_timeseries.png`` (rows = runs, columns = sessions)
and a table of the R2 of each prediction per run (``summary/sub-XX/…_desc-roiseries.tsv``), plus ``cvr2_*``: the
same models fitted without that run (leave-one-run-out within the session) and evaluated on it.
"""

from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd

from . import io
from .config import condition_names, discover_sessions, out_dir, result_path, sub_label

log = logging.getLogger(__name__)


def _cts_betas(settings, betas: np.ndarray, names: list, pulses: dict, h: np.ndarray, dt: float) -> np.ndarray | None:
    """Gains implied by the CTS model: fit the model to the condition amplitudes (gain x peak or x area of the unit
    response, as in durationmaps), then gain_c = predicted amplitude_c / unit amplitude_c."""
    from .durationmaps import fit_zhou_grid, zhou_bank
    from .twostage import pulse_response

    conds = settings["data"]["conditions"]
    measure = (settings.get("durationmaps") or {}).get("measure", "peak")
    unit = np.array([pulse_response(h, pulses[c], dt).max() if measure == "peak" else sum(p[1] for p in pulses[c])
                     for c in names])
    amp = betas * unit
    use = [k for k, c in enumerate(names) if len(conds[c]) >= 1 or (settings.get("durationmaps") or {})
           .get("include_null", True)]
    if not ((settings.get("durationmaps") or {}).get("zhou") or {}).get("include_isi", True):
        use = [k for k in use if len(conds[names[k]]) <= 1]
    sets = [conds[names[k]] for k in use]                       # null trial: no pulses -> summed response 0
    params, S = zhou_bank(sets, settings["durationmaps"])
    f = fit_zhou_grid(amp[use][:, None], params, S)
    if not np.isfinite(f["tau"][0]):
        return None
    i = int(np.argmin(np.abs(params[:, 0] - f["tau"][0] / 1000) + np.abs(np.log(params[:, 1] / f["sigma"][0]))
                      + np.abs(params[:, 2] - f["n"][0])))
    out = np.zeros(len(names))
    out[use] = f["g"][0] * S[i] / unit[use]
    return out, f


def _held_out(X: np.ndarray, run_idx: np.ndarray, nuis_cols: list, k: int, y: np.ndarray, pred_fn) -> float:
    """cvR2 of run k: ``pred_fn(train betas) -> task prediction of the whole session``; data and prediction of run
    k projected off run k's nuisance columns (as fir.fit)."""
    train, test = run_idx != k, run_idx == k
    b = np.linalg.pinv(X[train]) @ y[train]
    pred = pred_fn(b)
    if pred is None:
        return np.nan
    N = X[test][:, nuis_cols[k]]
    R = np.eye(int(test.sum())) - N @ np.linalg.pinv(N)
    yt, pt = R @ y[test], R @ pred[test]
    ss = ((yt - yt.mean()) ** 2).sum()
    return float(1 - ((yt - pt) ** 2).sum() / ss) if ss > 0 else np.nan


def run_roiseries(settings: dict, sub) -> list:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from .fir import build_design, load_session_data
    from .confounds import load_confounds
    from .masks import load_session_masks
    from .targets import Context, average_timeseries, resolve_targets
    from .twostage import _design_for, condition_regressors, condition_setup, nuisance_runs

    sub = sub_label(sub, settings)
    grids = settings.get("roi_grids") or []
    tnames = list(dict.fromkeys(t for g in grids for t in g["targets"]))
    if not tnames:
        log.warning("no roi_grids targets in the settings (task %s)", settings["data"]["task"])
        return []
    names, pulses, durations = condition_setup(settings)
    all_names = condition_names(settings)
    dt = settings["twostage"]["dt"]
    tr = settings["data"]["tr"]
    sessions = [s for _, s in discover_sessions(settings, [sub])]
    from .flatmaps import dose_sessions

    doses = dose_sessions(settings, sub)
    data = {}          # target -> ses -> dict(runs=[...], ...)
    hrf_mode = len(all_names) == 1          # HRF task: FIR + double gamma (no two-stage / CTS model)
    ts_col, ts_lab = ("r2_doublegamma", "double gamma") if hrf_mode else ("r2_twostage", "two-stage")
    rows = []
    for ses in sessions:
        sess = io.load_session(settings, sub, ses)
        masks = load_session_masks(settings, sub, ses)
        brain = masks["brain"]
        ctx = Context(settings, sess.sub, sess.ses, sess.ref_img, masks)
        targets, _ = resolve_targets(ctx, aggregations=("average_before",), names=tnames)
        if not targets:
            continue
        confs = ([load_confounds(settings, sub, ses, r) for r in sess.runs]
                 if settings["confounds"].get("n_acompcor", 0) else None)
        fdes = build_design(settings, sess, confs)
        y = np.vstack(load_session_data(settings, sess, brain))
        y_reg = average_timeseries(y, brain, targets)
        del y
        B = np.linalg.pinv(fdes.X) @ y_reg
        clean = y_reg - fdes.X[:, fdes.n_fir:] @ B[fdes.n_fir:]
        fir_pred = fdes.X[:, :fdes.n_fir] @ B[:fdes.n_fir]
        # two-stage (FIR-HRF source): region HRF id from the regions table of the full fit
        reg_p = result_path(settings, "twostage", sub, ses, "firregions", "tsv", create=False)
        bank_p = result_path(settings, "twostage", sub, ses, "firhrfbank", "npy", create=False)
        reg = pd.read_csv(reg_p, sep="\t") if reg_p.exists() else None
        bank = np.load(bank_p) if bank_p.exists() else None
        nuis = nuisance_runs(settings, sess, sub, ses)
        bounds = np.cumsum([0] + [dm.shape[0] for dm in sess.designs])
        for j, t in enumerate(targets):
            ts_pred = cts_pred = None
            info = {}
            if hrf_mode:      # HRF task: double gamma fitted to this session's region FIR curve, back into the series
                from .group import _dg_fit
                from .twostage import gamma_bank

                i_dg, r2_dg, a_dg, _, _, _ = _dg_fit(fdes.times, B[:fdes.n_fir, j], float(settings["data"]["stimdur"]), dt)
                _, gbank = gamma_bank(dt)
                regs = condition_regressors(sess, settings, gbank[i_dg], names, pulses, dt)
                ts_pred = np.vstack(regs)[:, 0] * a_dg
                info = {"impulse_ttp": float(np.argmax(gbank[i_dg]) * dt), "dg_fit_r2": r2_dg}
            elif reg is not None and bank is not None and t.name in set(reg.target):
                g = int(reg.loc[reg.target == t.name, "hrf_id"].iloc[0]) - 1
                regs = condition_regressors(sess, settings, bank[g], names, pulses, dt)
                des = _design_for(regs, nuis)
                b = np.linalg.pinv(des.X) @ y_reg[:, j]
                Xc = np.vstack(regs)
                ts_pred = Xc @ b[:len(names)]
                cb = _cts_betas(settings, b[:len(names)], names, pulses, bank[g], dt)
                if cb is not None:
                    cts_pred = Xc @ cb[0]
                    info = {"tau_ms": float(cb[1]["tau"][0]), "sigma": float(cb[1]["sigma"][0])}
            # leave-one-run-out cvR2 per held-out run
            nf = fdes.n_fir
            cv_fir = [_held_out(fdes.X, fdes.run_idx, fdes.nuis_cols, k, y_reg[:, j],
                                lambda b_: fdes.X[:, :nf] @ b_[:nf]) for k in range(len(sess.designs))]
            cv_ts, cv_cts = [np.nan] * len(cv_fir), [np.nan] * len(cv_fir)
            if hrf_mode:
                stimdur = float(settings["data"]["stimdur"])

                def dg_pred(b_):      # double gamma fitted to the training runs' FIR curve -> stimulus regressor
                    i_, _, a_, _, _, _ = _dg_fit(fdes.times, b_[:nf], stimdur, dt)
                    return np.vstack(condition_regressors(sess, settings, gbank[i_], names, pulses, dt))[:, 0] * a_

                cv_ts = [_held_out(fdes.X, fdes.run_idx, fdes.nuis_cols, k, y_reg[:, j], dg_pred)
                         for k in range(len(sess.designs))]
            elif ts_pred is not None:
                nc = len(names)
                cv_ts = [_held_out(des.X, des.run_idx, des.nuis_cols, k, y_reg[:, j], lambda b_: Xc @ b_[:nc])
                         for k in range(len(sess.designs))]

                def cts_pred_fn(b_):
                    c_ = _cts_betas(settings, b_[:nc], names, pulses, bank[g], dt)
                    return None if c_ is None else Xc @ c_[0]

                cv_cts = [_held_out(des.X, des.run_idx, des.nuis_cols, k, y_reg[:, j], cts_pred_fn)
                          for k in range(len(sess.designs))]
            runs = []
            for k in range(len(sess.designs)):
                sl = slice(bounds[k], bounds[k + 1])
                yy = clean[sl, j]
                ss = ((yy - yy.mean()) ** 2).sum()
                r2 = lambda p: float(1 - ((yy - p[sl]) ** 2).sum() / ss) if p is not None and ss > 0 else np.nan
                ons = {c: np.flatnonzero(sess.designs[k][:, all_names.index(c)]) * tr for c in all_names}
                runs.append({"run": sess.runs[k], "y": yy, "fir": fir_pred[sl, j],
                             "twostage": None if ts_pred is None else ts_pred[sl],
                             "cts": None if cts_pred is None else cts_pred[sl], "onsets": ons})
                rows.append({"sub": sub, "ses": ses, "dose": doses.get(ses, ""), "target": t.name,
                             "run": sess.runs[k], "n_voxels": t.n_voxels, "r2_fir": r2(fir_pred[:, j]),
                             ts_col: r2(ts_pred), **({} if hrf_mode else {"r2_ctsmodel": r2(cts_pred)}),
                             "cvr2_fir": cv_fir[k], ts_col.replace("r2_", "cvr2_"): cv_ts[k],
                             **({} if hrf_mode else {"cvr2_ctsmodel": cv_cts[k]}), **info})
            data.setdefault(t.name, {})[ses] = {"runs": runs, "n_voxels": t.n_voxels, **info}
        log.info("%s %s: region time series for %d targets", sub, ses, len(targets))

    tab = pd.DataFrame(rows)
    out_tab = out_dir(settings, "summary", sub) / f"{sub}_task-{settings['data']['task']}_desc-roiseries.tsv"
    if tab.empty:
        log.warning("%s: no region targets resolved (ROI masks missing?): no region time series", sub)
        out_tab.unlink(missing_ok=True)
        return []
    tab.to_csv(out_tab, sep="\t", index=False)
    fig_dir = out_dir(settings, "figures", sub) / f"{sub}_roiseries"
    fig_dir.mkdir(parents=True, exist_ok=True)
    single = sorted([c for c in all_names if len(settings["data"]["conditions"][c]) == 1],
                    key=lambda c: durations.get(c, 0))
    ccol = {c: plt.cm.viridis(i / max(len(single) - 1, 1)) for i, c in enumerate(single)}
    for c in all_names:
        ccol.setdefault(c, "0.5" if not settings["data"]["conditions"][c] else "tab:red")
    written = []
    for tname, per_ses in data.items():
        ses_list = [s for s in sessions if s in per_ses]
        n_runs = max(len(per_ses[s]["runs"]) for s in ses_list)
        fig, axes = plt.subplots(n_runs, len(ses_list), figsize=(7.0 * len(ses_list), 1.9 * n_runs), squeeze=False,
                                 sharey=True)
        for jj, ses in enumerate(ses_list):
            e = per_ses[ses]
            for k in range(n_runs):
                ax = axes[k, jj]
                if k >= len(e["runs"]):
                    ax.axis("off")
                    continue
                r = e["runs"][k]
                tt = np.arange(len(r["y"])) * tr
                ax.plot(tt, r["y"], color="0.55", lw=0.8, label="data (nuisance removed)")
                ax.plot(tt, r["fir"], color="#1f4e9c", lw=1.0, label="FIR")
                if r["twostage"] is not None:
                    ax.plot(tt, r["twostage"], color="#15803d", lw=1.0, label=ts_lab + (" (fitted to the FIR)"
                                                                                       if hrf_mode else ""))
                if r["cts"] is not None:
                    ax.plot(tt, r["cts"], color="#c2410c", lw=1.0, ls="--", label="CTS model")
                lo = np.nanpercentile(r["y"], 1)
                for c, on in r["onsets"].items():
                    ax.plot(on, np.full(len(on), lo - 0.6), "|", color=ccol[c], ms=6, mew=1.5)
                t_r2 = tab[(tab.target == tname) & (tab.ses == ses) & (tab.run == r["run"])].iloc[0]
                ttl = f"{ses} ({doses.get(ses, '?')}) run {r['run']}: R2 FIR {t_r2.r2_fir:.2f}, {ts_lab} {t_r2[ts_col]:.2f}"
                if not hrf_mode:
                    ttl += f", CTS model {t_r2.r2_ctsmodel:.2f}"
                ax.set_title(ttl, fontsize=8)
                ax.axhline(0, color="k", lw=0.4)
                if k == n_runs - 1:
                    ax.set_xlabel("time (s)")
                if jj == 0:
                    ax.set_ylabel("% signal change", fontsize=8)
        h, lab = axes[0, 0].get_legend_handles_labels()
        h += [plt.Line2D([], [], color=ccol[c], marker="|", ls="none", ms=8, mew=2) for c in all_names]
        lab += all_names
        fig.legend(h, lab, loc="upper center", ncol=len(lab), fontsize=8, frameon=False, bbox_to_anchor=(0.5, 1.0))
        if hrf_mode:
            extra = "; ".join(f"{s}: impulse-HRF ttp {per_ses[s].get('impulse_ttp', np.nan):.2f} s, fit R2 "
                              f"{per_ses[s].get('dg_fit_r2', np.nan):.2f}" for s in ses_list)
        else:
            extra = "; ".join(f"{s}: tau {per_ses[s].get('tau_ms', np.nan):.0f} ms, sigma "
                              f"{per_ses[s].get('sigma', np.nan):.2g}" for s in ses_list)
        fig.suptitle(f"{sub} {tname} ({per_ses[ses_list[0]]['n_voxels']} voxels): region time series per run with "
                     f"model predictions ({'double gamma' if hrf_mode else 'CTS model'}: {extra})", fontsize=11, y=1.02)
        fig.tight_layout(rect=(0, 0, 1, 0.97))
        out = fig_dir / f"{sub}_task-{settings['data']['task']}_target-{tname}_timeseries.png"
        fig.savefig(out, dpi=100, bbox_inches="tight")
        plt.close(fig)
        written.append(out)
    log.info("%s: %d region time-series figures -> %s", sub, len(written), fig_dir)
    return written
