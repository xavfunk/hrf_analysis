"""Drift handling check on the CTS task's region time series (exploratory; nothing in the pipeline changes).

Same settings as scripts/drift_check.py (cosines < 0.01 / 0.02 / 0.025 Hz, Butterworth high-pass 0.01 Hz on data and
design, cosines < 0.01 Hz + block regressor). Per subject x session x region target (CTS roi_grids):
  - FIR: partial R2 and leave-one-run-out cvR2;
  - two-stage: the region's HRF from the full two-stage fit (fitted to the HRF-task FIR; fixed across settings), one
    gain per condition -> R2 / cvR2 and peak amplitudes;
  - CTS model (Zhou et al. 2018) fitted to those amplitudes and taken back into the time series -> R2 per run;
  - power-law exponent n of the amplitudes (null trial at d = 0), residual (FIR) power < 0.03 Hz, task variance removed.
Figures in figures/sub-XX/sub-XX_driftcheck/ (``…_task-CTS_driftcheck*``), table summary/sub-XX/…_desc-driftcheck.tsv.

    pixi run python scripts/drift_check_cts.py --sub 19 --settings settings_local.yml
"""

from __future__ import annotations

import argparse
import copy
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal

sys.path.insert(0, str(Path(__file__).resolve().parent))
from drift_check import COLORS, LABELS, SETTINGS, _add_block, _filter_runs  # noqa: E402

from hrf_analysis import io  # noqa: E402
from hrf_analysis.config import discover_sessions, load_settings, out_dir, result_path, sub_label  # noqa: E402

log = logging.getLogger("drift_check_cts")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sub", required=True)
    p.add_argument("--settings")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s", datefmt="%H:%M:%S")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from hrf_analysis.confounds import canonical_regressor, dct_basis, load_confounds
    from hrf_analysis.durationmaps import zhou_predict
    from hrf_analysis.fir import Design, build_design, fit, load_session_data
    from hrf_analysis.flatmaps import dose_sessions
    from hrf_analysis.group import fit_power_law
    from hrf_analysis.masks import load_session_masks
    from hrf_analysis.roiseries import _cts_betas
    from hrf_analysis.targets import Context, average_timeseries, resolve_targets
    from hrf_analysis.twostage import _design_for, condition_regressors, condition_setup, pulse_response

    base = load_settings(args.settings, [], task="CTS")
    sub = sub_label(args.sub, base)
    tr, fs = base["data"]["tr"], 1.0 / base["data"]["tr"]
    dt = float(base["twostage"]["dt"])
    stimdur = float(base["data"]["stimdur"])
    conds = base["data"]["conditions"]
    tnames = list(dict.fromkeys(t for g in base.get("roi_grids") or [] for t in g["targets"]))
    plain = (base.get("roi_grids") or [{}])[0].get("targets", [])
    names, pulses, durations = condition_setup(base)
    single = sorted([c for c in names if len(conds[c]) == 1], key=durations.get)
    null = [c for c in names if len(conds[c]) == 0]
    multi = [c for c in names if len(conds[c]) > 1]
    doses = dose_sessions(base, sub)
    keys = [k for k, _, _ in SETTINGS]
    rows, spectra, series, amps = [], {}, {}, {}
    for _, ses in discover_sessions(base, [sub]):
        sess = io.load_session(base, sub, ses)
        masks = load_session_masks(base, sub, ses)
        brain = masks["brain"]
        ctx = Context(base, sess.sub, sess.ses, sess.ref_img, masks)
        targets, _ = resolve_targets(ctx, aggregations=("average_before",), names=tnames)
        confs = [load_confounds(base, sub, ses, r) for r in sess.runs] if base["confounds"].get("n_acompcor") else None
        y = np.vstack(load_session_data(base, sess, brain))
        y_reg0 = average_timeseries(y, brain, targets)
        del y
        bounds = np.cumsum([0] + [dm.shape[0] for dm in sess.designs])
        reg = pd.read_csv(result_path(base, "twostage", sub, ses, "firregions", "tsv", create=False), sep="\t")
        bank = np.load(result_path(base, "twostage", sub, ses, "firhrfbank", "npy", create=False))
        canon = [canonical_regressor(dm, tr) for dm in sess.designs]
        dose = doses.get(ses, ses)
        for key, hp, bw in SETTINGS:
            st = copy.deepcopy(base)
            st["confounds"]["highpass_hz"] = hp if hp is not None else 1e-6
            des = build_design(st, sess, confs)
            if key.startswith("block"):
                des = _add_block(des, sess, tr, stimdur)
            y_reg = y_reg0.copy()
            if bw is not None:
                b_, a_ = signal.butter(4, bw, btype="highpass", fs=fs)
                des = Design(_filter_runs(des.X, des.run_idx, b_, a_), des.n_fir, des.run_idx, des.nuis_cols,
                             des.times, des.n_cond, des.preclean_nuisance)
                y_reg = _filter_runs(y_reg, des.run_idx, b_, a_)
            removed = []
            for c in canon:
                c = c - c.mean()
                if bw is not None:
                    cr = signal.filtfilt(b_, a_, c, padtype="odd")
                else:
                    D = np.column_stack([np.ones(len(c)), dct_basis(len(c), tr, st["confounds"]["highpass_hz"])])
                    cr = c - D @ np.linalg.lstsq(D, c, rcond=None)[0]
                removed.append(1 - (cr ** 2).sum() / (c ** 2).sum())
            res = fit(des, y_reg)
            B = np.linalg.pinv(des.X) @ y_reg
            resid = y_reg - des.X @ B
            clean = y_reg - des.X[:, des.n_fir:] @ B[des.n_fir:]
            fir_pred = des.X[:, :des.n_fir] @ B[:des.n_fir]
            nuis = [des.X[bounds[k]:bounds[k + 1]][:, des.nuis_cols[k]] for k in range(len(sess.designs))]
            for j, t in enumerate(targets):
                if t.name not in set(reg.target):
                    continue
                g = int(reg.loc[reg.target == t.name, "hrf_id"].iloc[0]) - 1
                regs = condition_regressors(sess, st, bank[g], names, pulses, dt)
                Xr = np.vstack(regs)
                if bw is not None:
                    Xr = _filter_runs(Xr, des.run_idx, b_, a_)
                    regs = [Xr[bounds[k]:bounds[k + 1]] for k in range(len(regs))]
                ts = fit(_design_for(regs, nuis), y_reg[:, [j]])
                betas = np.asarray(ts["betas"])[:len(names), 0]
                unit_pk = np.array([pulse_response(bank[g], pulses[c], dt).max() for c in names])   # peak measure
                amp = betas * unit_pk
                cb = _cts_betas(st, betas, names, pulses, bank[g], dt)
                cts_pred = Xr @ cb[0] if cb is not None else None
                r2_cts = []
                for k in range(len(sess.designs)):
                    sl = slice(bounds[k], bounds[k + 1])
                    yy = clean[sl, j]
                    ss = ((yy - yy.mean()) ** 2).sum()
                    r2_cts.append(1 - ((yy - cts_pred[sl]) ** 2).sum() / ss if cts_pred is not None and ss > 0
                                  else np.nan)
                cs = null + single
                _, n_pl, _ = fit_power_law([durations[c] for c in cs], [amp[names.index(c)] for c in cs])
                f, P = signal.welch(resid[:, j], fs=fs, nperseg=64)
                spectra.setdefault(t.name, {}).setdefault(key, []).append(P / P.sum())
                spectra["_f"] = f
                info = cb[1] if cb is not None else {"tau": [np.nan], "sigma": [np.nan], "n": [np.nan], "g": [np.nan]}
                amps.setdefault(key, {}).setdefault(t.name, {})[dose] = (
                    {c: amp[names.index(c)] for c in names},
                    (info["tau"][0] / 1000, info["sigma"][0], info["n"][0], info["g"][0]))
                rows.append({"sub": sub, "ses": ses, "dose": dose, "target": t.name, "setting": key,
                             "n_voxels": t.n_voxels, "fir_r2": float(res["r2"][j]), "fir_cvr2": float(res["cvr2"][j]),
                             "ts_r2": float(ts["r2"][0]), "ts_cvr2": float(ts["cvr2"][0]),
                             "cts_back_r2": float(np.nanmean(r2_cts)), "powerlaw_n": n_pl,
                             "cts_tau_ms": float(info["tau"][0]), "cts_sigma": float(info["sigma"][0]),
                             "resid_lowfreq_frac": float(P[f < 0.03].sum() / P.sum()),
                             "task_var_removed": float(np.mean(removed))})
                if t.name in plain:
                    k = 0                                   # first run of each session
                    sl = slice(bounds[k], bounds[k + 1])
                    series.setdefault(t.name, {}).setdefault(key, []).append(
                        {"label": f"{ses} ({dose}) run {sess.runs[k]}", "y": clean[sl, j], "fir": fir_pred[sl, j],
                         "ts": (Xr @ betas)[sl], "cts": None if cts_pred is None else cts_pred[sl],
                         "r2": r2_cts[k]})
        log.info("%s %s: %d targets x %d settings", sub, ses, len(targets), len(SETTINGS))

    tab = pd.DataFrame(rows)
    tab.to_csv(out_dir(base, "summary", sub) / f"{sub}_task-CTS_desc-driftcheck.tsv", sep="\t", index=False)
    fdir = out_dir(base, "figures", sub) / f"{sub}_driftcheck"
    fdir.mkdir(parents=True, exist_ok=True)
    rl = lambda t: t.removesuffix("_before")
    order = [d for d in ((base.get("group") or {}).get("condition_order") or []) if d]
    dcol = {"placebo": "0.45", "5 mg": "#21908d", "10 mg": "#8fd744"}
    groups = ((plain, ""), ([t for t in tnames if t not in plain], "lv"))

    # summary + parameters: rows = metrics, columns = ROIs, x = setting
    for metrics, fname, ttl0 in (
            ([("fir_cvr2", "FIR cvR2"), ("ts_cvr2", "two-stage cvR2"), ("cts_back_r2", "CTS model R2 (taken back)"),
              ("resid_lowfreq_frac", "residual power < 0.03 Hz")], "summary", "fit quality"),
            ([("powerlaw_n", "power-law n"), ("cts_tau_ms", "CTS model tau (ms)"), ("cts_sigma", "CTS model sigma")],
             "parameters", "duration-curve parameters (lines = doses)")):
        for tg, nm in groups:
            tg = [t for t in tg if t in set(tab.target)]
            if not tg:
                continue
            fig, axes = plt.subplots(len(metrics), len(tg), figsize=(2.3 * len(tg), 2.3 * len(metrics)),
                                     squeeze=False)
            for j, t in enumerate(tg):
                for i, (col, ttl) in enumerate(metrics):
                    ax = axes[i, j]
                    d = tab[tab.target == t].pivot_table(index="dose", columns="setting", values=col)[keys]
                    for dose_, r in d.iterrows():
                        ax.plot(range(len(keys)), r.values, color=dcol.get(dose_, "0.6") if fname == "parameters"
                                else "0.75", lw=1.0 if fname == "parameters" else 0.8, marker="o", ms=2.5,
                                label=dose_)
                    if fname == "summary":
                        ax.plot(range(len(keys)), d.mean().values, color="k", lw=1.6, marker="s", ms=5)
                    if col in ("cts_tau_ms", "cts_sigma"):
                        ax.set_yscale("log")
                    ax.set_xticks(range(len(keys)), keys, fontsize=6, rotation=45)
                    ax.tick_params(labelsize=7)
                    if i == 0:
                        ax.set_title(rl(t), fontsize=10)
                    if j == 0:
                        ax.set_ylabel(ttl, fontsize=8)
            if fname == "parameters":
                axes[0, 0].legend(fontsize=6, frameon=False)
            tv = tab.groupby("setting")["task_var_removed"].mean().reindex(keys)
            fig.suptitle(f"{sub} CTS task: drift handling, {ttl0} ({'local vein exclusion' if nm else 'Wang ROIs'}"
                         + ("; grey = sessions, black = mean" if fname == "summary" else "")
                         + ")\ntask regressor variance removed by drift handling alone: "
                         + ", ".join(f"{k} {100 * v:.1f} %" for k, v in tv.items()), fontsize=10)
            fig.tight_layout()
            fig.savefig(fdir / f"{sub}_task-CTS_driftcheck{nm}_{fname}.png", dpi=110)
            plt.close(fig)

    # residual spectra
    f = spectra["_f"]
    tg = [t for t in plain if t in spectra]
    nr = int(np.ceil(len(tg) / 3))
    fig, axes = plt.subplots(nr, 3, figsize=(13, 3.2 * nr), squeeze=False, sharex=True)
    for ax, t in zip(axes.flat, tg):
        for k in keys:
            ax.semilogy(f, np.mean(spectra[t][k], 0), color=COLORS[k], lw=1.2, label=LABELS[k])
        ax.axvline(0.01, color="0.5", ls=":", lw=0.8), ax.axvline(0.02, color="0.5", ls=":", lw=0.8)
        ax.set_title(rl(t), fontsize=10)
    for ax in axes.flat[len(tg):]:
        ax.axis("off")
    axes.flat[0].legend(fontsize=7, frameon=False)
    fig.suptitle(f"{sub} CTS task: spectrum of the FIR-model residuals per setting (mean over sessions; Welch)",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(fdir / f"{sub}_task-CTS_driftcheck_residualspectra.png", dpi=110)
    plt.close(fig)

    # duration curves per setting: 3 x 3, doses overlaid, two-stage amplitudes + CTS model
    ticks = [durations[c] for c in single]
    x0 = min(ticks) / 2.5
    dd = np.geomspace(min(ticks), max(ticks), 40)
    zcfg = base["durationmaps"]
    for tg, nm in groups:
        tg = [t for t in tg if t in amps.get(keys[0], {})]
        if not tg:
            continue
        nr = int(np.ceil(len(tg) / 3))
        for k in keys:
            fig, axes = plt.subplots(nr, 3, figsize=(13, 3.4 * nr), squeeze=False)
            for ax, t in zip(axes.flat, tg):
                per = amps[k][t]
                for lev in [d for d in order if d in per] + [d for d in per if d not in order]:
                    a, (tau, sg, nn, gg) = per[lev]
                    col = dcol.get(lev)
                    ax.plot([1000 * durations[c] for c in single], [a[c] for c in single], "o", color=col, ms=4)
                    for c in null:
                        ax.plot(1000 * x0, a[c], "o", color=col, ms=4)
                    for c in multi:
                        ax.plot(1000 * durations[c] * 1.06, a[c], "o", color=col, mfc="white", ms=4)
                    if np.isfinite(tau):
                        ax.plot(1000 * dd, gg * zhou_predict([[[0.0, float(v)]] for v in dd], tau, sg, nn, zcfg),
                                color=col, lw=1.3, label=f"{lev}: tau {1000 * tau:.0f} ms, sigma {sg:.2g}")
                ax.set_xscale("log")
                ax.set_xticks([1000 * v for v in ([x0] if null else []) + ticks],
                              (["0"] if null else []) + [f"{1000 * v:.0f}" for v in ticks])
                ax.minorticks_off()
                ax.set_title(rl(t), fontsize=10)
                ax.legend(fontsize=6, frameon=False)
            for ax in axes.flat[len(tg):]:
                ax.axis("off")
            for ax in axes[-1]:
                ax.set_xlabel("duration (ms)")
            for ax in axes[:, 0]:
                ax.set_ylabel("peak (% signal change)")
            fig.suptitle(f"{sub} CTS task, two-stage amplitudes with CTS model by dose: {LABELS[k]}"
                         + (" (local vein exclusion)" if nm else "") + "; open: isi_64", fontsize=11)
            fig.tight_layout()
            fig.savefig(fdir / f"{sub}_task-CTS_driftcheck{nm}_setting-{k}_ctsmodel.png", dpi=110)
            plt.close(fig)

    # time series per ROI (first run of each session): rows = settings
    for t, per in series.items():
        ncol = len(per[keys[0]])
        fig, axes = plt.subplots(len(keys), ncol, figsize=(6.0 * ncol, 2.0 * len(keys)), squeeze=False, sharey=True)
        for i, k in enumerate(keys):
            for jj, r in enumerate(per[k]):
                ax = axes[i, jj]
                tt = np.arange(len(r["y"])) * tr
                ax.plot(tt, r["y"], color="0.55", lw=0.8, label="data (nuisance removed)")
                ax.plot(tt, r["fir"], color="#1f4e9c", lw=1.0, label="FIR")
                ax.plot(tt, r["ts"], color="#15803d", lw=1.0, label="two-stage")
                if r["cts"] is not None:
                    ax.plot(tt, r["cts"], color="#c2410c", lw=1.0, ls="--", label="CTS model")
                ax.axhline(0, color="k", lw=0.4)
                ax.set_title(f"{r['label']}: CTS model R2 {r['r2']:.2f}", fontsize=7)
                ax.tick_params(labelsize=6)
                if jj == 0:
                    ax.set_ylabel(LABELS[k], fontsize=7)
        axes[0, 0].legend(fontsize=6, frameon=False, loc="upper left")
        fig.suptitle(f"{sub} CTS task {rl(t)}: region time series (first run per session), one row per drift setting",
                     fontsize=11)
        fig.tight_layout()
        fig.savefig(fdir / f"{sub}_task-CTS_target-{t}_driftcheck_timeseries.png", dpi=95)
        plt.close(fig)
    log.info("drift check (CTS) -> %s", fdir)
    print(tab.groupby("setting")[["fir_cvr2", "ts_cvr2", "cts_back_r2", "powerlaw_n", "resid_lowfreq_frac",
                                  "task_var_removed"]].median().reindex(keys).round(3).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
