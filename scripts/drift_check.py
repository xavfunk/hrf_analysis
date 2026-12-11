"""Drift handling check on the HRF task's region time series (exploratory; nothing in the pipeline changes).

Settings compared (all with the same per-run intercept and aCompCor components):
  dct010  cosine drift regressors < 0.01 Hz in the model (current pipeline)
  dct020  cosine drift regressors < 0.02 Hz
  dct025  cosine drift regressors < 0.025 Hz
  bw010   Butterworth high-pass 0.01 Hz (4th order, zero phase) applied per run to the data AND to the design
          (FIR basis, aCompCor); no cosines
  block010 cosines < 0.01 Hz + a sustained block regressor per run (boxcar over the stimulation period convolved
          with the canonical HRF; nuisance: removed from the data shown)

Per subject x session x region target (settings roi_grids of the HRF task):
  - FIR: partial R2 and leave-one-run-out cvR2 of the region FIR fit;
  - double gamma: shape fitted to the region FIR curve of that setting (twostage grid), (i) gain refitted to the
    time series -> R2 / cvR2, (ii) taken back with the amplitude of the FIR-curve fit (as in roiseries) -> R2;
  - residual (FIR model) power below 0.03 Hz as a fraction of the total (Welch);
  - per run: fraction of the canonical task regressor's variance removed by the drift handling alone.
Figures: scripts output in figures/sub-XX/sub-XX_driftcheck/ (summary, residual spectra, 3 x 3 HRF grid by dose per
setting, time series per ROI with one row per setting) and a table summary/sub-XX/…_desc-driftcheck.tsv.

    pixi run python scripts/drift_check.py --sub 19 --settings settings_local.yml
"""

from __future__ import annotations

import argparse
import copy
import logging

import numpy as np
import pandas as pd
from scipy import signal

from hrf_analysis import io
from hrf_analysis.config import condition_names, discover_sessions, load_settings, out_dir, sub_label

log = logging.getLogger("drift_check")
SETTINGS = [("dct010", 0.010, None), ("dct020", 0.020, None), ("dct025", 0.025, None), ("bw010", None, 0.010),
            ("block010", 0.010, None)]          # block010: cosines < 0.01 Hz + sustained block regressor per run
LABELS = {"dct010": "cosines < 0.01 Hz (current)", "dct020": "cosines < 0.02 Hz", "dct025": "cosines < 0.025 Hz",
          "bw010": "Butterworth HP 0.01 Hz", "block010": "cosines < 0.01 Hz + block regressor"}
COLORS = {"dct010": "0.3", "dct020": "#1f77b4", "dct025": "#2ca02c", "bw010": "#d62728", "block010": "#9467bd"}


def _filter_runs(M: np.ndarray, run_idx: np.ndarray, b, a) -> np.ndarray:
    """Zero-phase filter every non-constant column within each run (constant columns, e.g. intercepts, kept)."""
    out = M.copy()
    for r in np.unique(run_idx):
        rows = run_idx == r
        seg = M[rows]
        nonconst = seg.std(0) > 1e-12
        if nonconst.any():
            out[np.ix_(rows, nonconst)] = signal.filtfilt(b, a, seg[:, nonconst], axis=0, padtype="odd")
    return out


def _add_block(des, sess, tr: float, stimdur: float):
    """Append a sustained block regressor per run (boxcar first onset .. end of last stimulus, convolved with the
    canonical HRF) to that run's nuisance block."""
    from nilearn.glm.first_level.hemodynamic_models import spm_hrf

    from hrf_analysis.fir import Design

    h = spm_hrf(tr, oversampling=1)
    cols, X = [], des.X
    for k, dm in enumerate(sess.designs):
        on = np.flatnonzero(dm.sum(1))
        box = np.zeros(dm.shape[0])
        if len(on):
            box[on[0]:min(dm.shape[0], on[-1] + int(np.ceil(stimdur / tr)))] = 1.0
        reg = np.convolve(box, h)[:dm.shape[0]]
        col = np.zeros((X.shape[0], 1))
        col[des.run_idx == k, 0] = reg
        X = np.hstack([X, col])
        cols.append(X.shape[1] - 1)
    nuis = [np.append(nc, c) for nc, c in zip(des.nuis_cols, cols)]
    return Design(X, des.n_fir, des.run_idx, nuis, des.times, des.n_cond, des.preclean_nuisance)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sub", required=True)
    p.add_argument("--settings")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s", datefmt="%H:%M:%S")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from hrf_analysis.confounds import canonical_regressor, load_confounds
    from hrf_analysis.fir import Design, build_design, fit, load_session_data
    from hrf_analysis.flatmaps import dose_sessions
    from hrf_analysis.group import _dg_fit
    from hrf_analysis.masks import load_session_masks
    from hrf_analysis.targets import Context, average_timeseries, resolve_targets
    from hrf_analysis.twostage import condition_regressors, condition_setup, gamma_bank

    base = load_settings(args.settings, [], task="HRF")
    sub = sub_label(args.sub, base)
    tr = base["data"]["tr"]
    fs = 1.0 / tr
    dt = float(base["twostage"]["dt"])
    stimdur = float(base["data"]["stimdur"])
    tnames = list(dict.fromkeys(t for g in base.get("roi_grids") or [] for t in g["targets"]))
    plain = (base.get("roi_grids") or [{}])[0].get("targets", [])
    names, pulses, _ = condition_setup(base)
    _, gbank = gamma_bank(dt)
    doses = dose_sessions(base, sub)
    rows, spectra, series, curves = [], {}, {}, {}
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
        # canonical task regressor per run (for the task-variance-removed check)
        canon = [canonical_regressor(dm, tr) for dm in sess.designs]
        for key, hp, bw in SETTINGS:      # noqa: B007
            st = copy.deepcopy(base)
            st["confounds"]["highpass_hz"] = hp if hp is not None else 1e-6        # 1e-6: no cosines
            des = build_design(st, sess, confs)
            if key.startswith("block"):
                des = _add_block(des, sess, tr, stimdur)
                log.info("%s %s: design with block regressor, condition number %.3g (without: %.3g)", ses, key,
                         np.linalg.cond(des.X), np.linalg.cond(build_design(st, sess, confs).X))
            y_reg = y_reg0.copy()
            if bw is not None:
                b_, a_ = signal.butter(4, bw, btype="highpass", fs=fs)
                des = Design(_filter_runs(des.X, des.run_idx, b_, a_), des.n_fir, des.run_idx, des.nuis_cols,
                             des.times, des.n_cond, des.preclean_nuisance)
                y_reg = _filter_runs(y_reg, des.run_idx, b_, a_)
            # task variance removed by the drift handling alone (cosines / filter, no aCompCor)
            removed = []
            for k, c in enumerate(canon):
                c = c - c.mean()
                if bw is not None:
                    cr = signal.filtfilt(b_, a_, c, padtype="odd")
                else:
                    from hrf_analysis.confounds import dct_basis

                    D = np.column_stack([np.ones(len(c)), dct_basis(len(c), tr, st["confounds"]["highpass_hz"])])
                    cr = c - D @ np.linalg.lstsq(D, c, rcond=None)[0]
                removed.append(1 - (cr ** 2).sum() / (c ** 2).sum())
            res = fit(des, y_reg)
            B = np.linalg.pinv(des.X) @ y_reg
            resid = y_reg - des.X @ B
            clean = y_reg - des.X[:, des.n_fir:] @ B[des.n_fir:]
            nuis = [des.X[bounds[k]:bounds[k + 1]][:, des.nuis_cols[k]] for k in range(len(sess.designs))]
            for j, t in enumerate(targets):
                # double gamma: shape from this setting's region FIR curve
                i_dg, r2_shape, a_dg, _, _, _ = _dg_fit(des.times, B[:des.n_fir, j], stimdur, dt)
                regs = condition_regressors(sess, st, gbank[i_dg], names, pulses, dt)
                Xr = np.vstack(regs)
                if bw is not None:
                    Xr = _filter_runs(Xr, des.run_idx, b_, a_)
                    regs = [Xr[bounds[k]:bounds[k + 1]] for k in range(len(regs))]
                from hrf_analysis.twostage import _design_for

                dg_des = _design_for(regs, nuis)
                dg = fit(dg_des, y_reg[:, [j]])
                back = Xr[:, 0] * a_dg
                fir_pred = des.X[:, :des.n_fir] @ B[:des.n_fir, j]
                r2_back = []
                for k in range(len(sess.designs)):
                    sl = slice(bounds[k], bounds[k + 1])
                    yy = clean[sl, j]
                    ss = ((yy - yy.mean()) ** 2).sum()
                    r2_back.append(1 - ((yy - back[sl]) ** 2).sum() / ss if ss > 0 else np.nan)
                f, P = signal.welch(resid[:, j], fs=fs, nperseg=min(64, bounds[1]))
                low = float(P[f < 0.03].sum() / P.sum())
                spectra.setdefault(t.name, {}).setdefault(key, []).append(P / P.sum())
                spectra["_f"] = f
                rows.append({"sub": sub, "ses": ses, "dose": doses.get(ses, ""), "target": t.name, "setting": key,
                             "n_voxels": t.n_voxels, "fir_r2": float(res["r2"][j]), "fir_cvr2": float(res["cvr2"][j]),
                             "dg_r2": float(dg["r2"][0]), "dg_cvr2": float(dg["cvr2"][0]),
                             "dg_back_r2": float(np.nanmean(r2_back)), "dg_shape_r2": r2_shape,
                             "resid_lowfreq_frac": low, "task_var_removed": float(np.mean(removed))})
                curves.setdefault(key, {}).setdefault(t.name, {})[doses.get(ses, ses)] = (des.times,
                                                                                       B[:des.n_fir, j].copy())
                if t.name in plain:
                    for k in range(len(sess.designs)):
                        sl = slice(bounds[k], bounds[k + 1])
                        series.setdefault(t.name, {}).setdefault(key, []).append(
                            {"label": f"{ses} ({doses.get(ses, '?')}) run {sess.runs[k]}", "y": clean[sl, j],
                             "fir": fir_pred[sl], "dg": back[sl], "r2": r2_back[k]})
        log.info("%s %s: %d targets x %d settings", sub, ses, len(targets), len(SETTINGS))

    tab = pd.DataFrame(rows)
    tab.to_csv(out_dir(base, "summary", sub) / f"{sub}_task-HRF_desc-driftcheck.tsv", sep="\t", index=False)
    fdir = out_dir(base, "figures", sub) / f"{sub}_driftcheck"
    fdir.mkdir(parents=True, exist_ok=True)
    keys = [k for k, _, _ in SETTINGS]
    rl = lambda t: t.removesuffix("_before")

    # summary: rows = metrics, columns = targets (plain and lv), x = setting; points = sessions, line = mean
    metrics = [("fir_cvr2", "FIR cvR2"), ("dg_cvr2", "double gamma cvR2 (gain refitted)"),
               ("dg_back_r2", "double gamma R2 (taken back)"), ("resid_lowfreq_frac", "residual power < 0.03 Hz")]
    for tg, nm in ((plain, ""), ([t for t in tnames if t not in plain], "lv")):
        tg = [t for t in tg if t in set(tab.target)]
        if not tg:
            continue
        fig, axes = plt.subplots(len(metrics), len(tg), figsize=(2.3 * len(tg), 2.3 * len(metrics)), squeeze=False)
        for j, t in enumerate(tg):
            for i, (col, ttl) in enumerate(metrics):
                ax = axes[i, j]
                d = tab[tab.target == t].pivot_table(index="ses", columns="setting", values=col)[keys]
                for _, r in d.iterrows():
                    ax.plot(range(len(keys)), r.values, color="0.75", lw=0.8, marker="o", ms=2.5)
                ax.plot(range(len(keys)), d.mean().values, color="k", lw=1.6, marker="s", ms=5)
                ax.set_xticks(range(len(keys)), keys, fontsize=6, rotation=45)
                ax.tick_params(labelsize=7)
                if i == 0:
                    ax.set_title(rl(t), fontsize=10)
                if j == 0:
                    ax.set_ylabel(ttl, fontsize=8)
        tv = tab.groupby("setting")["task_var_removed"].mean().reindex(keys)
        fig.suptitle(f"{sub} HRF task: drift handling ({'local vein exclusion' if nm else 'Wang ROIs'}); grey = sessions, "
                     f"black = mean\ntask regressor variance removed by drift handling alone: "
                     + ", ".join(f"{k} {100 * v:.1f} %" for k, v in tv.items()), fontsize=10)
        fig.tight_layout()
        fig.savefig(fdir / f"{sub}_task-HRF_driftcheck{nm}_summary.png", dpi=110)
        plt.close(fig)

    # residual spectra per ROI (plain), one line per setting (mean over sessions)
    f = spectra["_f"]
    tg = [t for t in plain if t in spectra]
    nr = int(np.ceil(len(tg) / 3))
    fig, axes = plt.subplots(nr, 3, figsize=(13, 3.2 * nr), squeeze=False, sharex=True)
    for ax, t in zip(axes.flat, tg):
        for k in keys:
            ax.semilogy(f, np.mean(spectra[t][k], 0), color=COLORS[k], lw=1.2, label=LABELS[k])
        ax.axvline(0.01, color="0.5", ls=":", lw=0.8)
        ax.axvline(0.02, color="0.5", ls=":", lw=0.8)
        ax.set_title(rl(t), fontsize=10)
    for ax in axes.flat[len(tg):]:
        ax.axis("off")
    for ax in axes[-1]:
        ax.set_xlabel("frequency (Hz)")
    for ax in axes[:, 0]:
        ax.set_ylabel("residual power (fraction)")
    axes.flat[0].legend(fontsize=7, frameon=False)
    fig.suptitle(f"{sub} HRF task: spectrum of the FIR-model residuals per setting (mean over sessions; Welch)",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(fdir / f"{sub}_task-HRF_driftcheck_residualspectra.png", dpi=110)
    plt.close(fig)

    # HRF grid per setting: one panel per ROI, doses overlaid (region FIR curves of that setting)
    order = [d for d in ((base.get("group") or {}).get("condition_order") or []) if d]
    dcol = {"placebo": "0.45", "5 mg": "#21908d", "10 mg": "#8fd744"}
    for tg, nm in ((plain, ""), ([t for t in tnames if t not in plain], "lv")):
        tg = [t for t in tg if t in curves[keys[0]]]
        if not tg:
            continue
        nr = int(np.ceil(len(tg) / 3))
        for k in keys:
            fig, axes = plt.subplots(nr, 3, figsize=(13, 3.4 * nr), squeeze=False, sharex=True)
            for ax, t in zip(axes.flat, tg):
                per = curves[k][t]
                levs = [d for d in order if d in per] + [d for d in per if d not in order]
                for lev in levs:
                    tt, yv = per[lev]
                    ax.plot(tt, yv, color=dcol.get(lev, None), lw=1.6, marker="o", ms=2.5, label=str(lev))
                ax.axhline(0, color="k", lw=0.4), ax.axvline(0, color="k", lw=0.4)
                nv = tab[(tab.target == t) & (tab.setting == k)]["n_voxels"].median()
                ax.set_title(f"{rl(t)} ({nv:.0f} voxels)", fontsize=10)
            for ax in axes.flat[len(tg):]:
                ax.axis("off")
            for ax in axes[-1]:
                ax.set_xlabel("time from onset (s)")
            for ax in axes[:, 0]:
                ax.set_ylabel("% signal change")
            axes.flat[0].legend(fontsize=8, frameon=False)
            fig.suptitle(f"{sub} HRF task, region FIR by dose: {LABELS[k]}"
                         + (" (local vein exclusion)" if nm else ""), fontsize=11)
            fig.tight_layout()
            fig.savefig(fdir / f"{sub}_task-HRF_driftcheck{nm}_setting-{k}_hrf_by-dose.png", dpi=110)
            plt.close(fig)

    # time series per ROI: rows = settings, columns = runs
    for t, per in series.items():
        ncol = len(per[keys[0]])
        fig, axes = plt.subplots(len(keys), ncol, figsize=(4.6 * ncol, 2.0 * len(keys)), squeeze=False, sharey=True)
        for i, k in enumerate(keys):
            for jj, r in enumerate(per[k]):
                ax = axes[i, jj]
                tt = np.arange(len(r["y"])) * tr
                ax.plot(tt, r["y"], color="0.55", lw=0.8, label="data (nuisance removed)")
                ax.plot(tt, r["fir"], color="#1f4e9c", lw=1.0, label="FIR")
                ax.plot(tt, r["dg"], color="#15803d", lw=1.0, label="double gamma (taken back)")
                ax.axhline(0, color="k", lw=0.4)
                ax.set_title(f"{r['label']}: DG R2 {r['r2']:.2f}", fontsize=7)
                ax.tick_params(labelsize=6)
                if jj == 0:
                    ax.set_ylabel(LABELS[k], fontsize=7)
        axes[0, 0].legend(fontsize=6, frameon=False, loc="upper left")
        fig.suptitle(f"{sub} HRF task {rl(t)}: region time series per run, one row per drift setting", fontsize=11)
        fig.tight_layout()
        fig.savefig(fdir / f"{sub}_task-HRF_target-{t}_driftcheck_timeseries.png", dpi=95)
        plt.close(fig)
    log.info("drift check -> %s", fdir)
    print(tab.groupby(["setting"])[["fir_cvr2", "dg_cvr2", "dg_back_r2", "resid_lowfreq_frac", "task_var_removed"]]
          .median().reindex(keys).round(3).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
