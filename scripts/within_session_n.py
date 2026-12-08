"""Does the CTS power-law exponent n drift within a session?

Single-trial betas of the joint HRF+CTS GLMsingle fit (type D, % signal change) are split into run blocks
(default: runs 1-2, 3-4, 5-6), averaged per condition, and fit with A * d**n (single-pulse conditions):
- region level: mean beta over the selected voxels per trial, bootstrap over trials (within block x condition);
- voxel level: n per voxel and block, summarised by the median (and the paired change vs the first block).
Voxels: session-average CTS two-stage (FIR-HRF) cvR2 >= --cvr2 (the flatmaps' joint selection).

    pixi run python scripts/within_session_n.py --sub 19 --settings settings_local.yml
"""

from __future__ import annotations

import argparse
import logging

import nibabel as nib
import numpy as np

from hrf_analysis.config import discover_sessions, load_settings, out_dir, select_task, sub_label
from hrf_analysis.durationmaps import fit_power_grid

log = logging.getLogger("within_session_n")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sub", required=True)
    p.add_argument("--settings")
    p.add_argument("--blocks", default="1,2;3,4;5,6", help="CTS run blocks, e.g. '1,2;3,4;5,6'")
    p.add_argument("--cvr2", type=float, default=0.025)
    p.add_argument("--n-boot", type=int, default=2000)
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s", datefmt="%H:%M:%S")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from hrf_analysis.flatmaps import dose_sessions

    settings = load_settings(args.settings, [], task="CTS")
    sub = sub_label(args.sub, settings)
    root = settings["paths"]["output"]
    conds = settings["data"]["conditions"]
    blocks = [[int(r) for r in b.split(",")] for b in args.blocks.split(";")]
    sessions = [ses for _, ses in discover_sessions(select_task(settings, "CTS"), [sub], require_bold=False)]
    doses = dose_sessions(settings, sub)

    # joint voxel selection: session-average CTS two-stage cvR2
    cv = [nib.load(root / f"twostage/{sub}/{s}/{sub}_{s}_task-CTS_desc-fircvr2.nii.gz") for s in sessions]
    with np.errstate(invalid="ignore"):
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            cvm = np.nanmean([np.asanyarray(i.dataobj, dtype=np.float32) for i in cv], 0)
    mask = np.nan_to_num(cvm, nan=-1) >= args.cvr2
    log.info("%s: %d voxels with session-average CTS two-stage cvR2 >= %g", sub, mask.sum(), args.cvr2)

    rng = np.random.default_rng(0)
    n_grid = np.linspace(-1, 2, 601)
    results = {}
    for ses in sessions:
        gdir = root / "glmsingle" / sub / ses
        info = np.load(gdir / "glmsingle_raw_task-HRFCTS" / "DESIGNINFO.npy", allow_pickle=True).item()
        import json

        meta = json.loads((gdir / f"{sub}_{ses}_task-HRFCTS_desc-glmsingle.json").read_text())
        names = meta["conditions"]
        stim = np.asarray(info["stimorder"]).ravel()
        ntr = [int(n) for n in np.asarray(info["numtrialrun"]).ravel()]
        run_of = np.repeat(np.arange(len(ntr)), ntr)          # index into meta["bold"]
        is_cts = np.array(["task-CTS" in meta["bold"][r] for r in run_of])
        cts_run = np.array([meta["runs"][r] for r in run_of])  # CTS run number (1-6)
        single = [k for k, nm in enumerate(names) if nm in conds and len(conds[nm]) == 1 and nm != "stim"]
        d = np.array([sum(x[1] for x in conds[names[k]]) for k in single])
        order = np.argsort(d)
        single, d = [single[i] for i in order], d[order]
        isi = names.index("isi_64") if "isi_64" in names else None

        img = nib.load(gdir / f"{sub}_{ses}_task-HRFCTS_desc-betas.nii.gz")
        log.info("%s %s: loading %s", sub, ses, img.shape)
        B = np.asanyarray(img.dataobj, dtype=np.float32)[mask]          # (V, n_trials)
        roi = B.mean(0)                                                 # region-mean beta per trial
        res = {"d": d, "blocks": []}
        for bl in blocks + [sorted({r for b in blocks for r in b})]:  # last = all runs
            sel = is_cts & np.isin(cts_run, bl)
            idx = [np.flatnonzero(sel & (stim == k)) for k in single]
            curve = np.array([roi[i].mean() for i in idx])
            pw = fit_power_grid(d, curve[:, None], n_grid)
            boot_n, boot_A = [], []
            for _ in range(args.n_boot):
                cb = np.array([roi[rng.choice(i, len(i))].mean() for i in idx])
                bp = fit_power_grid(d, cb[:, None], n_grid)
                boot_n.append(bp["n"][0]), boot_A.append(bp["A"][0])
            vcurve = np.stack([B[:, i].mean(1) for i in idx])          # (n_d, V)
            vp = fit_power_grid(d, vcurve, n_grid)
            isi_ratio = (roi[np.flatnonzero(sel & (stim == isi))].mean() / curve[list(d).index(d[-2])]
                         if isi is not None else np.nan)
            res["blocks"].append({"runs": bl, "curve": curve, "n": float(pw["n"][0]), "A": float(pw["A"][0]),
                                  "r2": float(pw["r2"][0]), "n_ci": np.percentile(boot_n, [2.5, 97.5]),
                                  "A_ci": np.percentile(boot_A, [2.5, 97.5]), "vox_n": vp["n"], "vox_A": vp["A"],
                                  "isi_ratio": float(isi_ratio), "n_trials": [len(i) for i in idx]})
            b = res["blocks"][-1]
            log.info("%s %s runs %s: n = %.3f [%.3f, %.3f], A = %.2f, R2 = %.2f, voxel median n = %.3f",
                     sub, ses, bl, b["n"], *b["n_ci"], b["A"], b["r2"], np.nanmedian(vp["n"]))
        results[ses] = res
        del B

    # ---- figure ----
    nb = len(blocks)
    cols = plt.cm.viridis(np.linspace(0.1, 0.85, nb))
    fig, axes = plt.subplots(len(sessions), 4, figsize=(17, 3.6 * len(sessions)), squeeze=False)
    for i, ses in enumerate(sessions):
        r = results[ses]
        d_ms = r["d"] * 1000
        lab = f"{ses} ({doses.get(ses, '?')})"
        ax = axes[i, 0]
        dd = np.geomspace(d_ms[0], d_ms[-1], 100)
        for j, b in enumerate(r["blocks"][:nb]):
            ax.plot(d_ms, b["curve"], "o", color=cols[j])
            ax.plot(dd, b["A"] * (dd / 1000) ** b["n"], "-", color=cols[j],
                    label=f"runs {'-'.join(map(str, b['runs']))}: n={b['n']:.2f}")
        ax.set_xscale("log"), ax.set_xlabel("duration (ms)"), ax.set_ylabel("mean beta (% signal change)")
        ax.set_xticks(d_ms, [f"{v:.0f}" for v in d_ms]), ax.minorticks_off()
        ax.set_title(f"{lab}: region-mean duration curve", fontsize=10), ax.legend(fontsize=8, frameon=False)
        # n per block (region level with bootstrap CI) + voxel median
        for k, (key, title) in enumerate((("n", "exponent n"), ("A", "scale A"))):
            ax = axes[i, 1 + k]
            x = np.arange(nb)
            vals = [b[key] for b in r["blocks"][:nb]]
            ci = np.array([b[f"{key}_ci"] for b in r["blocks"][:nb]])
            ax.errorbar(x, vals, yerr=[np.array(vals) - ci[:, 0], ci[:, 1] - np.array(vals)], fmt="o-", color="k",
                        capsize=3, label="region mean (95% bootstrap CI)")
            vm = [np.nanmedian(b[f"vox_{key}"]) for b in r["blocks"][:nb]]
            ax.plot(x, vm, "s--", color="tab:red", label="voxel median")
            allb = r["blocks"][-1]
            ax.axhline(allb[key], color="0.6", lw=1, ls=":", label="all runs (region mean)")
            ax.set_xticks(x, [f"runs {'-'.join(map(str, b['runs']))}" for b in r["blocks"][:nb]])
            ax.set_title(f"{lab}: {title}", fontsize=10)
            if i == 0:
                ax.legend(fontsize=7, frameon=False)
        # voxelwise change of n: last block - first block
        ax = axes[i, 3]
        dn = r["blocks"][nb - 1]["vox_n"] - r["blocks"][0]["vox_n"]
        dn = dn[np.isfinite(dn)]
        ax.hist(np.clip(dn, -1, 1), bins=60, color="0.4")      # outer bars: |change| >= 1 (incl. fits at the n-grid edges)
        ax.axvline(0, color="k", lw=0.8)
        ax.axvline(np.median(dn), color="tab:red", lw=1.5, label=f"median {np.median(dn):+.3f}")
        ax.set_xlabel(f"voxel n (runs {'-'.join(map(str, blocks[-1]))}) - n (runs {'-'.join(map(str, blocks[0]))})")
        ax.set_title(f"{lab}: voxelwise change in n", fontsize=10), ax.legend(fontsize=8, frameon=False)
    fig.suptitle(f"{sub}: CTS exponent across the session (joint HRF+CTS GLMsingle single-trial betas; "
                 f"{int(mask.sum())} voxels, CTS two-stage cvR2 >= {args.cvr2})", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    out = out_dir(settings, "figures", sub) / f"{sub}_task-CTS_within-session-exponent.png"
    fig.savefig(out, dpi=130)
    log.info("figure -> %s", out)

    # table
    rows = ["ses\tdose\truns\tn\tn_lo\tn_hi\tA\tA_lo\tA_hi\tr2\tisi_ratio\tvoxel_median_n\ttrials_per_condition"]
    for ses in sessions:
        for b in results[ses]["blocks"]:
            rows.append("\t".join(map(str, [ses, doses.get(ses, ""), "-".join(map(str, b["runs"])),
                                            f"{b['n']:.4f}", f"{b['n_ci'][0]:.4f}", f"{b['n_ci'][1]:.4f}",
                                            f"{b['A']:.4f}", f"{b['A_ci'][0]:.4f}", f"{b['A_ci'][1]:.4f}",
                                            f"{b['r2']:.3f}", f"{b['isi_ratio']:.3f}",
                                            f"{np.nanmedian(b['vox_n']):.4f}", min(b["n_trials"])])))
    tab = out_dir(settings, "summary", sub) / f"{sub}_task-CTS_within-session-exponent.tsv"
    tab.write_text("\n".join(rows) + "\n")
    log.info("table -> %s", tab)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
