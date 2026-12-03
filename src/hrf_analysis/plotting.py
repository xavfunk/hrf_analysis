"""QC figures."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def plot_masks(bold_path, mask_paths: dict, out) -> None:
    from nilearn import plotting
    from nilearn.image import mean_img

    bg = mean_img(str(bold_path), copy_header=True)
    fig, axes = plt.subplots(len(mask_paths), 1, figsize=(10, 3 * len(mask_paths)))
    for ax, (name, p) in zip(np.atleast_1d(axes), mask_paths.items()):
        plotting.plot_roi(str(p), bg_img=bg, axes=ax, title=name, display_mode="ortho", draw_cross=False)
    fig.savefig(out, dpi=100, bbox_inches="tight")
    plt.close(fig)


def plot_target_curves(df, epochs, out, title="", focus=None) -> None:
    """One panel per aggregation; sessions in colour; FIR solid (LORO folds thin), GLMsingle dashed,
    epoch average dotted (average_before only)."""
    aggs = [a for a in ("average_before", "average_after") if a in set(df.aggregation)]
    if not aggs:
        return
    sessions = sorted(df.ses.unique())
    colors = dict(zip(sessions, plt.cm.viridis(np.linspace(0, 0.85, len(sessions)))))
    fig, axes = plt.subplots(1, len(aggs), figsize=(5.5 * len(aggs), 4), sharey=True, squeeze=False)
    for ax, agg in zip(axes[0], aggs):
        focus = focus if focus is not None else df.condition.iloc[0]
        d = df[(df.aggregation == agg) & (df.condition == focus)]
        for ses in sessions:
            c = colors[ses]
            fir = d[(d.stream == "fir") & (d.ses == ses)]
            for fold, f in fir.groupby("fold"):
                if fold == "all":
                    ax.plot(f.time, f.value, "-o", ms=3, color=c, label=f"{ses} FIR")
                    if f["sem"].notna().any():
                        ax.fill_between(f.time, f.value - f["sem"], f.value + f["sem"], color=c, alpha=0.2, lw=0)
                else:
                    ax.plot(f.time, f.value, "-", color=c, lw=0.6, alpha=0.5)
            g = d[(d.stream == "glmsingle") & (d.ses == ses)]
            if len(g):
                ax.plot(g.time, g.value, "--", color=c, label=f"{ses} GLMsingle")
            if agg == "average_before" and epochs is not None:
                e = epochs[epochs.ses == ses]
                if "condition" in e:
                    e = e[e.condition == focus]
                if len(e):
                    ax.plot(e.time, e["mean"], ":", color=c, label=f"{ses} epoch avg")
        fir_t = d[d.stream == "fir"].time
        if len(fir_t):
            ax.set_xlim(fir_t.min() - 0.5, fir_t.max() + 0.5)
        ax.axhline(0, color="k", lw=0.5)
        ax.axvline(0, color="k", lw=0.5)
        ax.set(title=agg.replace("_", " "), xlabel="time from onset (s)")
    axes[0, 0].set_ylabel("% signal change")
    axes[0, -1].legend(fontsize=7, frameon=False, ncol=1 + len(sessions) // 4)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


def plot_selection(mean_epi, affine, selected, excluded, region, out, title="", n_slices=8) -> None:
    """Mean EPI with the ROI outline (white), excluded low-intensity voxels (blue) and the selected voxels (red).

    Top row: orthogonal views through the selection's centre of mass; bottom: axial mosaic across its extent.
    """
    import nibabel as nib
    from nibabel.affines import apply_affine
    from nilearn import plotting

    def img(a):
        return nib.Nifti1Image(np.asarray(a, np.float32), affine)

    bg = img(mean_epi)
    ijk = np.argwhere(selected)
    com = tuple(apply_affine(affine, ijk.mean(0)))
    z = apply_affine(affine, ijk)[:, 2]
    cuts = np.linspace(np.percentile(z, 5), np.percentile(z, 95), n_slices)
    vmax = float(np.percentile(mean_epi[mean_epi > 0], 99)) if (mean_epi > 0).any() else None

    fig = plt.figure(figsize=(14, 7))
    for k, (mode, cut, rect) in enumerate((("ortho", com, (0, 0.5, 1, 0.5)), ("z", cuts, (0, 0, 1, 0.5)))):
        disp = plotting.plot_anat(bg, display_mode=mode, cut_coords=cut, figure=fig, axes=rect,
                                  draw_cross=False, annotate=(k == 0), vmax=vmax, dim=0,
                                  title=title if k == 0 else None)
        if region is not None:
            disp.add_contours(img(region), levels=[0.5], colors="white", linewidths=0.6)
        if excluded is not None and excluded.any():
            disp.add_overlay(img(excluded), cmap=matplotlib.colors.ListedColormap(["#3b78ff"]), threshold=0.5,
                             alpha=0.6)
        disp.add_overlay(img(selected), cmap=matplotlib.colors.ListedColormap(["#ff2a2a"]), threshold=0.5)
    fig.text(0.01, 0.01, "red: selected   blue: excluded (low intensity)   white: ROI", fontsize=9, color="k")
    fig.savefig(out, dpi=110, facecolor="white")
    plt.close(fig)


def plot_glmsingle_maps(settings, sub, ses, fig_dir, n_slices=12) -> None:
    """Slice mosaics of the GLMsingle (type D) maps, plus an HRF-index histogram, written to ``fig_dir``.

    HRF index, ridge fraction and per-run HRF index are shown only where R2 > ``glmsingle.figure_r2_thr`` (%).
    """
    from pathlib import Path

    import nibabel as nib
    from nilearn import plotting

    from .config import file_prefix, result_path

    fig_dir = Path(fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    pre = file_prefix(settings, sub, ses)
    thr = float(settings["glmsingle"].get("figure_r2_thr", 10))

    def load(desc):
        p = result_path(settings, "glmsingle", sub, ses, desc, create=False)
        return nib.load(p) if p.exists() else None

    mv, r2 = load("meanvol"), load("r2")
    if mv is None or r2 is None:
        return
    aff = mv.affine
    r2d = np.nan_to_num(np.asanyarray(r2.dataobj, dtype=np.float32), nan=0.0)
    good = r2d > thr
    # explicit axial cuts spanning the brain (nilearn picks cuts from the overlay, which fails for sparse maps)
    from nibabel.affines import apply_affine

    zs = apply_affine(aff, np.argwhere(np.asanyarray(mv.dataobj) > 0))[:, 2]
    cuts = list(np.linspace(np.percentile(zs, 8), np.percentile(zs, 92), n_slices))

    def show(img_data, name, title, **kw):
        img = nib.Nifti1Image(np.asarray(img_data, np.float32), aff)
        disp = plotting.plot_stat_map(img, bg_img=mv, display_mode="z", cut_coords=cuts, title=title,
                                      draw_cross=False, black_bg=True, dim=0, **kw)
        disp.savefig(str(fig_dir / f"{pre}_map-{name}.png"), dpi=100)
        disp.close()

    disp = plotting.plot_anat(mv, display_mode="z", cut_coords=cuts, title=f"{sub} {ses} mean volume",
                              draw_cross=False, dim=0)
    disp.savefig(str(fig_dir / f"{pre}_map-meanvol.png"), dpi=100)
    disp.close()
    show(r2d, "r2", f"{sub} {ses} GLMsingle type-D R2 (%), > {thr:g}", threshold=thr, cmap="hot", vmax=60,
         symmetric_cbar=False)
    idx = np.asanyarray(load("hrfindex").dataobj, dtype=np.float32)
    show(np.where(good, idx, 0), "hrfindex", f"{sub} {ses} HRF index (1 = early, 20 = late), R2 > {thr:g}",
         threshold=0.5, cmap="jet", vmin=1, vmax=20, symmetric_cbar=False)
    if (fv := load("fracvalue")) is not None:
        show(np.where(good, np.asanyarray(fv.dataobj, dtype=np.float32), 0), "fracvalue",
             f"{sub} {ses} ridge fraction (1 = no shrinkage), R2 > {thr:g}", threshold=1e-3, cmap="viridis",
             vmin=0, vmax=1, symmetric_cbar=False)
    if (npool := load("noisepool")) is not None:
        disp = plotting.plot_roi(npool, bg_img=mv, display_mode="z", cut_coords=cuts, draw_cross=False, dim=0,
                                 title=f"{sub} {ses} GLMdenoise noise pool (WM/CSF)", cmap="autumn")
        disp.savefig(str(fig_dir / f"{pre}_map-noisepool.png"), dpi=100)
        disp.close()

    # HRF index: histogram (all runs together and per run) for well-fit voxels
    runs = load("hrfindexrun")
    fig, ax = plt.subplots(figsize=(6, 3.5))
    bins = np.arange(0.5, 21.5)
    ax.hist(idx[good], bins=bins, color="k", alpha=0.35, label="session")
    if runs is not None:
        rd = np.asanyarray(runs.dataobj, dtype=np.float32)
        rd = rd[..., None] if rd.ndim == 3 else rd
        for r in range(rd.shape[-1]):
            ax.hist(rd[..., r][good], bins=bins, histtype="step", lw=1.5, label=f"run {r + 1}")
    ax.set(xlabel="HRF index (library)", ylabel="voxels", title=f"{sub} {ses}: HRF index, R2 > {thr:g}%",
           xticks=range(1, 21, 2))
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / f"{pre}_hrfindex_hist.png", dpi=110)
    plt.close(fig)
