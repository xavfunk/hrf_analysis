"""Voxelwise duration maps for CTS: power-law (compression) and log-Gaussian (duration tuning) fits.

Per voxel, the response amplitude of the single-pulse conditions (dur_2 ... dur_64; ``isi_64`` excluded
from the fits; the null trial ``dur_0`` enters as a d = 0 point with ``include_null``: its measured amplitude for
two-stage sources (nominal event, see twostage), 0 for GLMsingle sources, where it is not modelled) is taken from a
fitted stream (``durationmaps.source``):

- ``twostage_fir`` / ``twostage_glmsingle`` (default ``twostage_fir``): gain x unit response of the voxel's HRF;
  ``measure: peak`` = gain x peak of the condition's predicted response, ``auc`` = gain x total duration;
- ``glmsingle`` / ``glmsingle_joint``: per-condition mean amplitude (template fixed per voxel, so peak and AUC differ
  only by a constant).

Two models, both fitted by grid search with closed-form linear parameters (vectorised, no starting values):

- power law R = A * d**n (d in s; least squares on the linear scale, any sign of R): maps of A, n, R2;
- log-Gaussian R = baseline + amp * exp(-(ln d - ln mu)**2 / (2 sigma**2)), amp > 0: maps of mu (preferred
  duration, ms), sigma (width, natural-log units), amp, baseline, R2.

- compressive temporal summation (Zhou et al. 2018, ``durationmaps.zhou``): neural response
  r(t) = L(t)**n / (sigma**n + L(t)**n), L = stimulus * IRF, IRF = t exp(-t / tau) (unit area; optional transient
  term omega as in Zhou et al. 2019); predicted amplitude of a condition = g * integral r dt (the BOLD response
  integrates the sub-second neural response). Grid over (tau, sigma, n) with closed-form g >= 0; the condition's
  actual pulses are used, so isi_64 can be fitted too (``include_isi``). Maps: tau (ms), sigma, n, g, R2. The
  integral is proportional to the AUC measure; for these short stimuli the peak measure differs from it by ~1 %.

``R2Gain`` = R2(Gaussian) - R2(power law); ``R2GainAdj`` the same with adjusted R2 (4 vs 2 parameters); ``GaussDrop``
= how far the tuning curve falls below its peak at the shortest/longest tested duration (smaller side). ``tuned`` =
mu inside ``durationmaps.tuned_mu_ms`` (the grid reaches beyond the tested durations so monotonic voxels can put
mu outside instead of piling up at the edge), R2GainAdj > ``tuned_min_r2_gain``, GaussDrop >= ``tuned_min_drop`` and
a responsive voxel (two-stage cvR2 > ``min_cvr2``, or GLMsingle R2 > ``min_glmsingle_r2`` %). In-sample fits of 4 parameters to 6 points: interpret mu only where ``tuned``, and prefer
the session-averaged maps (sessions differ in dose).

Outputs: ``<output>/durationmaps/sub-XX/[ses-YY/]…_desc-<source><Measure><Map>.nii.gz`` (+ ``sesavg`` maps at subject
level) and mosaics in ``figures/sub-XX/…_durationmaps/``.
"""

from __future__ import annotations

import json
import logging

import nibabel as nib
import numpy as np

from . import io
from .config import discover_sessions, file_prefix, out_dir, result_path, select_task

log = logging.getLogger(__name__)
MAPS = ("ExpA", "ExpN", "ExpR2", "IsiRatio", "GaussMu", "GaussSigma", "GaussAmp", "GaussBase", "GaussR2", "R2Gain",
        "R2GainAdj", "GaussDrop", "ZhouTau", "ZhouSigma", "ZhouN", "ZhouG", "ZhouR2", "Tuned", "Responsive")


# ---------------------------------------------------------------------------
# Grid fits (Y: (n_dur, V))
# ---------------------------------------------------------------------------
def fit_power_grid(d: np.ndarray, Y: np.ndarray, n_grid: np.ndarray) -> dict:
    """y = A d**n: for each n, A = <y, g> / <g, g>; pick the n with the smallest SSE. Returns A, n, r2 (V,)."""
    sst = ((Y - Y.mean(0)) ** 2).sum(0)
    best = np.full(Y.shape[1], np.inf)
    A_b, n_b = np.full(Y.shape[1], np.nan), np.full(Y.shape[1], np.nan)
    zero = d <= 0
    for n in n_grid:
        if zero.any() and n <= 0:          # a d = 0 point (null trial): only compressive/expansive n > 0 defined
            continue
        g = np.where(zero, 0.0, np.abs(d) ** n)
        A = g @ Y / (g @ g)
        sse = ((Y - np.outer(g, A)) ** 2).sum(0)
        better = sse < best
        best[better], A_b[better], n_b[better] = sse[better], A[better], n
    with np.errstate(divide="ignore", invalid="ignore"):
        r2 = np.where(sst > 0, 1 - best / sst, np.nan)
    return {"A": A_b, "n": n_b, "r2": r2, "sse": best}


def fit_loggauss_grid(d: np.ndarray, Y: np.ndarray, mu_grid: np.ndarray, sigma_grid: np.ndarray) -> dict:
    """y = b + a exp(-(ln d - ln mu)^2 / 2 sigma^2), a > 0, by grid over (mu, sigma) with closed-form (a, b)."""
    ld = np.log(d)
    sst = ((Y - Y.mean(0)) ** 2).sum(0)
    V = Y.shape[1]
    best = np.full(V, np.inf)
    out = {k: np.full(V, np.nan) for k in ("mu", "sigma", "amp", "base")}
    for mu in mu_grid:
        for sg in sigma_grid:
            g = np.exp(-(ld - np.log(mu)) ** 2 / (2 * sg ** 2))
            G = np.column_stack([g, np.ones_like(g)])
            if np.linalg.matrix_rank(G) < 2:
                continue
            P = np.linalg.pinv(G)                     # (2, n_dur)
            coef = P @ Y                              # (2, V)
            sse = ((Y - G @ coef) ** 2).sum(0)
            ok = (coef[0] > 0) & (sse < best)
            best[ok] = sse[ok]
            out["mu"][ok], out["sigma"][ok], out["amp"][ok], out["base"][ok] = mu, sg, coef[0, ok], coef[1, ok]
    with np.errstate(divide="ignore", invalid="ignore"):
        out["r2"] = np.where(np.isfinite(best) & (sst > 0), 1 - best / sst, np.nan)
    return out


_ZHOU_CACHE: dict = {}


def zhou_irf(t: np.ndarray, tau: float, omega: float = 0.0, transient_factor: float = 1.5) -> np.ndarray:
    """Neural impulse response t exp(-t/tau), unit sum (Zhou et al. 2018); omega > 0 subtracts a delayed transient
    t exp(-t/(transient_factor tau)) (Zhou et al. 2019). t, tau in the same unit."""
    g1 = t * np.exp(-t / tau)
    g1 /= g1.sum()
    if not omega:
        return g1
    g2 = t * np.exp(-t / (transient_factor * tau))
    return g1 - omega * g2 / g2.sum()


def zhou_bank(pulse_sets: list, cfg: dict) -> tuple[np.ndarray, np.ndarray]:
    """Summed CTS-model response (seconds) of every condition for every grid point.

    pulse_sets: per condition [[onset_s, duration_s], ...]. Returns params (G, 3: tau_s, sigma, n) and S (G, n_cond).
    """
    from scipy.signal import fftconvolve

    from .twostage import add_box

    z = cfg.get("zhou") or {}
    key = (repr(pulse_sets), repr(sorted(z.items())))
    if key in _ZHOU_CACHE:
        return _ZHOU_CACHE[key]
    dt = float(z.get("dt_ms", 1.0)) / 1000
    irf_len = float(z.get("irf_length_s", 5.0))
    end = max(on + du for ps in pulse_sets for on, du in ps)
    n_t = int(np.ceil((end + irf_len) / dt))
    stim = np.zeros((len(pulse_sets), n_t))
    for c, ps in enumerate(pulse_sets):
        for on, du in ps:
            add_box(stim[c], on, on + du, dt)
    space = np.linspace if z.get("grid_spacing", "log") == "linear" else np.geomspace
    taus = space(*np.asarray(z.get("tau_range_ms", [5, 400]), float) / 1000, int(z.get("n_tau", 25)))
    sigmas = space(*np.asarray(z.get("sigma_range", [1e-3, 1.0]), float), int(z.get("n_sigma", 31)))
    nz = z.get("n", [1.0, 4.0])
    ns = np.array([float(nz)]) if np.isscalar(nz) else np.linspace(*nz, int(z.get("n_n", 13)))
    omega = float(z.get("omega", 0.0))
    t_irf = np.arange(0, irf_len, dt)
    params, S = [], []
    for tau in taus:
        L = np.abs(fftconvolve(stim, zhou_irf(t_irf, tau, omega)[None], axes=1)[:, :n_t])   # (C, n_t)
        for n in ns:
            Ln = L ** n
            r = Ln[None] / (sigmas[:, None, None] ** n + Ln[None])                        # (n_sigma, C, n_t)
            S.append(r.sum(-1) * dt)
            params += [(tau, sg, n) for sg in sigmas]
    out = (np.array(params), np.concatenate(S).astype(np.float64))
    _ZHOU_CACHE[key] = out
    return out


def zhou_predict(pulse_sets: list, tau_s: float, sigma: float, n: float, cfg: dict) -> np.ndarray:
    """Summed CTS-model response (seconds, gain 1) of each condition for one parameter set."""
    from scipy.signal import fftconvolve

    from .twostage import add_box

    z = cfg.get("zhou") or {}
    dt = float(z.get("dt_ms", 1.0)) / 1000
    irf_len = float(z.get("irf_length_s", 5.0))
    end = max(on + du for ps in pulse_sets for on, du in ps)
    n_t = int(np.ceil((end + irf_len) / dt))
    stim = np.zeros((len(pulse_sets), n_t))
    for c, ps in enumerate(pulse_sets):
        for on, du in ps:
            add_box(stim[c], on, on + du, dt)
    t_irf = np.arange(0, irf_len, dt)
    L = np.abs(fftconvolve(stim, zhou_irf(t_irf, tau_s, float(z.get("omega", 0.0)))[None], axes=1)[:, :n_t])
    Ln = L ** n
    return (Ln / (sigma ** n + Ln)).sum(-1) * dt


def fit_zhou_grid(Y: np.ndarray, params: np.ndarray, S: np.ndarray, chunk: int = 4000) -> dict:
    """Best (tau, sigma, n) per voxel for amplitudes Y (n_cond, V), gain g = max(<y, s> / <s, s>, 0)."""
    V = Y.shape[1]
    out = {k: np.full(V, np.nan) for k in ("tau", "sigma", "n", "g", "r2")}
    SS = (S ** 2).sum(1)                                                   # (G,)
    ok_g = SS > 0
    S, SS, P = S[ok_g], SS[ok_g], params[ok_g]
    for i in range(0, V, chunk):
        y = Y[:, i:i + chunk].astype(np.float64)
        bad = ~np.isfinite(y).all(0)                                       # e.g. no isi amplitude: left NaN
        y[:, bad] = 0.0
        yy = (y ** 2).sum(0)
        YS = S @ y                                                         # (G, v)
        g = np.maximum(YS / SS[:, None], 0)
        sse = yy[None] - 2 * g * YS + g ** 2 * SS[:, None]
        b = sse.argmin(0)
        cols = np.arange(y.shape[1])
        sst = ((y - y.mean(0)) ** 2).sum(0)
        out["tau"][i:i + chunk] = P[b, 0] * 1000
        out["sigma"][i:i + chunk], out["n"][i:i + chunk] = P[b, 1], P[b, 2]
        out["g"][i:i + chunk] = g[b, cols]
        with np.errstate(divide="ignore", invalid="ignore"):
            out["r2"][i:i + chunk] = np.where(sst > 0, 1 - sse[b, cols] / sst, np.nan)
        for k in out:
            out[k][i:i + chunk][bad] = np.nan
    return out


def zhou_fit(Y: np.ndarray, isi: np.ndarray | None, pulses, cfg: dict) -> dict | None:
    """CTS-model maps (ZhouTau/Sigma/N/G/R2) for single-pulse amplitudes Y (n_dur, V) [+ isi (V,)]."""
    z = cfg.get("zhou") or {}
    if not z.get("enabled", True) or pulses is None:
        return None
    single_p, isi_p = pulses
    sets, Yz = list(single_p), Y
    if z.get("include_isi", True) and isi is not None and isi_p is not None:
        sets, Yz = sets + [isi_p], np.vstack([Y, isi[None]])
    params, S = zhou_bank(sets, cfg)
    f = fit_zhou_grid(Yz, params, S)
    return {"ZhouTau": f["tau"], "ZhouSigma": f["sigma"], "ZhouN": f["n"], "ZhouG": f["g"], "ZhouR2": f["r2"]}


def condition_pulses(settings: dict, single: list) -> tuple[list, list | None]:
    """Pulses of the single-pulse conditions (in the given order) and of the first multi-pulse condition (isi)."""
    conds = settings["data"]["conditions"]
    multi = [k for k, p in conds.items() if len(p) > 1]
    return [conds[k] for k in single], (conds[multi[0]] if multi else None)


def duration_fits(d: np.ndarray, Y: np.ndarray, isi: np.ndarray | None, ref32: np.ndarray | None, cfg: dict,
                  chunk: int = 50000, pulses=None) -> dict:
    """All maps for amplitudes Y (n_dur, V); isi / ref32: amplitude of isi_64 and dur_32 (V,) for the ratio."""
    mu_grid = np.geomspace(*np.asarray(cfg.get("mu_range_ms", [4, 2100])) / 1000, int(cfg.get("n_mu", 41)))
    sg_grid = np.linspace(*cfg.get("sigma_range", [0.2, 3.0]), int(cfg.get("n_sigma", 20)))
    n_grid = np.linspace(*cfg.get("n_range", [-1.0, 2.0]), int(cfg.get("n_n", 301)))
    V = Y.shape[1]
    pos = d > 0
    res = {k: np.full(V, np.nan, np.float32) for k in MAPS}
    for i in range(0, V, chunk):
        sl = slice(i, i + chunk)
        y = Y[:, sl]
        pw = fit_power_grid(d, y, n_grid)
        ga = fit_loggauss_grid(d[pos], y[pos], mu_grid, sg_grid)       # log(d): no d = 0 point
        res["ExpA"][sl], res["ExpN"][sl], res["ExpR2"][sl] = pw["A"], pw["n"], pw["r2"]
        res["GaussMu"][sl], res["GaussSigma"][sl] = ga["mu"] * 1000, ga["sigma"]
        res["GaussAmp"][sl], res["GaussBase"][sl], res["GaussR2"][sl] = ga["amp"], ga["base"], ga["r2"]
    zf = zhou_fit(Y, isi, pulses, cfg)
    if zf is not None:
        for k, v in zf.items():
            res[k] = v.astype(np.float32)
    res["R2Gain"] = res["GaussR2"] - res["ExpR2"]
    # adjusted R2 (penalises the Gaussian's 4 parameters against the power law's 2; N = number of durations)
    adj = lambda r2, k, N: 1 - (1 - r2) * (N - 1) / max(N - k, 1)
    res["R2GainAdj"] = (adj(res["GaussR2"], 4, int(pos.sum())) - adj(res["ExpR2"], 2, len(d))).astype(np.float32)
    # fall-off of the tuning curve from its peak at the shortest and longest tested duration (the smaller of the two)
    with np.errstate(invalid="ignore", divide="ignore"):
        lmu, sg = np.log(res["GaussMu"] / 1000), res["GaussSigma"]
        g_lo = np.exp(-(np.log(d[pos].min()) - lmu) ** 2 / (2 * sg ** 2))
        g_hi = np.exp(-(np.log(d[pos].max()) - lmu) ** 2 / (2 * sg ** 2))
        res["GaussDrop"] = (1 - np.maximum(g_lo, g_hi)).astype(np.float32)
    if isi is not None and ref32 is not None:
        with np.errstate(divide="ignore", invalid="ignore"):
            res["IsiRatio"] = np.where(ref32 > 0, isi / ref32, np.nan).astype(np.float32)
    return res


def tuned_mask(res: dict, responsive: np.ndarray, cfg: dict) -> np.ndarray:
    """mu inside the tested range, adjusted-R2 gain over the power law, a real fall-off on both sides, responsive."""
    lo, hi = cfg.get("tuned_mu_ms", [30, 400])
    with np.errstate(invalid="ignore"):
        return (responsive & (res["GaussMu"] >= lo) & (res["GaussMu"] <= hi) & (res["GaussAmp"] > 0)
                & (res["R2GainAdj"] > cfg.get("tuned_min_r2_gain", 0.1))
                & (res["GaussDrop"] >= cfg.get("tuned_min_drop", 0.25)))


# ---------------------------------------------------------------------------
# Amplitudes from a stream
# ---------------------------------------------------------------------------
def _load(path) -> np.ndarray:
    return np.asanyarray(nib.load(path).dataobj, dtype=np.float32)


def amplitudes(settings: dict, sub, ses, source: str, measure: str):
    """(single-pulse names, durations (s), amplitudes (n_single, X, Y, Z), isi amplitude, dur_32 amplitude,
    responsive mask, reference image)."""
    from .twostage import pulse_response

    c = settings["durationmaps"]
    conds = settings["data"]["conditions"]
    single = [k for k, p in conds.items() if len(p) == 1]
    multi = [k for k, p in conds.items() if len(p) > 1]
    null = [k for k, p in conds.items() if len(p) == 0] if c.get("include_null", True) else []
    dur = {k: float(sum(x[1] for x in p)) for k, p in conds.items()}
    if source.startswith("twostage_"):
        src = source.removeprefix("twostage_")
        meta = json.loads(result_path(settings, "twostage", sub, ses, src, "json", create=False).read_text())
        names = meta["conditions"]
        p = result_path(settings, "twostage", sub, ses, f"{src}betas", create=False)
        img = nib.load(p)
        betas = np.asanyarray(img.dataobj, dtype=np.float32)
        hid = _load(result_path(settings, "twostage", sub, ses, f"{src}hrfid", create=False)).astype(int) - 1
        cvr2 = _load(result_path(settings, "twostage", sub, ses, f"{src}cvr2", create=False))
        responsive = np.nan_to_num(cvr2, nan=-1) > c.get("min_cvr2", 0.03)
        if measure == "auc":       # gain x area of the modelled event (nominal event for null trials)
            scale = {k: np.full(hid.shape, sum(x[1] for x in meta["pulses"][k]), np.float32) for k in names}
        elif measure == "peak":
            bank = np.load(result_path(settings, "twostage", sub, ses, f"{src}hrfbank", "npy", create=False))
            scale = {}
            for k in names:
                pk = np.array([pulse_response(bank[g], meta["pulses"][k], meta["dt"]).max() for g in range(len(bank))])
                scale[k] = np.where(hid >= 0, pk[np.clip(hid, 0, None)], np.nan).astype(np.float32)
        else:
            raise ValueError(f"durationmaps.measure must be peak or auc, got {measure!r}")
        amp = {k: betas[..., names.index(k)] * scale[k] for k in names}
    elif source in ("glmsingle", "glmsingle_joint"):
        gs = select_task(settings, (settings.get("joint") or {}).get("name", "HRFCTS")) if source == "glmsingle_joint" \
            else settings
        meta = json.loads(result_path(gs, "glmsingle", sub, ses, "glmsingle", "json", create=False).read_text())
        names = meta["conditions"]
        p = result_path(gs, "glmsingle", sub, ses, "condbetas", create=False)
        img = nib.load(p)
        cb = np.asanyarray(img.dataobj, dtype=np.float32)
        r2 = _load(result_path(gs, "glmsingle", sub, ses, "r2", create=False))
        responsive = np.nan_to_num(r2, nan=0) > c.get("min_glmsingle_r2", 5.0)
        amp = {k: cb[..., names.index(k)] for k in names}
    else:
        raise ValueError(f"unknown durationmaps.source {source!r}")
    single = sorted([k for k in single if k in amp], key=dur.get)
    for k in null:            # d = 0 point: measured null-trial response (FIR / two-stage), 0 where not modelled
        if k not in amp:
            if source.startswith("twostage_"):
                log.warning("%s %s: %s not in the two-stage fit (refit twostage to include it): d = 0 point left out",
                            sub, ses, k)
                continue
            amp[k] = np.zeros_like(next(iter(amp.values())))           # GLMsingle: null trials not modelled -> 0
        single = [k] + single
    Y = np.stack([amp[k] for k in single])
    isi = ref = None
    if multi and multi[0] in amp:
        same = [k for k in single if abs(dur[k] - dur[multi[0]]) < 1e-3]
        if same:
            isi, ref = amp[multi[0]], amp[same[0]]
    ref_img = nib.Nifti1Image(np.zeros(img.shape[:3], np.uint8), img.affine)
    return single, np.array([dur[k] for k in single]), Y, isi, ref, responsive, ref_img


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------
def _save_maps(res: dict, mask: np.ndarray, ref_img, path_for) -> None:
    for k, v in res.items():
        io.save_nifti(np.asarray(v)[mask] if np.asarray(v).shape == mask.shape else v, mask, ref_img, path_for(k),
                      fill=np.nan if k not in ("Tuned", "Responsive") else 0)


def run_durationmaps(settings: dict, sub, overwrite: bool = False) -> None:
    import warnings

    warnings.filterwarnings("ignore", "Mean of empty slice", RuntimeWarning)   # voxels without data in a session
    c = settings["durationmaps"]
    source, measure = c.get("source", "twostage_fir"), c.get("measure", "peak")
    tag = source.replace("_", "") + measure.capitalize()
    sessions = [s for _, s in discover_sessions(settings, [sub])]
    stack, resp_stack, ref_img, bg, ses_used = [], [], None, [], []
    for ses in sessions:
        try:
            single, d, Y, isi, ref32, responsive, ref_img = amplitudes(settings, sub, ses, source, measure)
        except FileNotFoundError as e:
            log.warning("%s %s: durationmaps input missing (%s), skipped", sub, ses, e)
            continue
        mask = np.isfinite(Y).all(0) & (np.abs(Y).sum(0) > 0)
        pulses = condition_pulses(settings, single)
        res = duration_fits(d, Y[:, mask], None if isi is None else isi[mask], None if ref32 is None else ref32[mask], c,
                            pulses=pulses)
        res["Responsive"] = responsive[mask].astype(np.float32)
        res["Tuned"] = tuned_mask(res, responsive[mask], c).astype(np.float32)
        _save_maps(res, mask, ref_img, lambda k, s=ses: result_path(settings, "durationmaps", sub, s, f"{tag}{k}"))
        log.info("%s %s durationmaps (%s, %s): %d voxels, %d responsive, %d tuned (mu %s ms); median n %.2f in "
                 "responsive voxels", sub, ses, source, measure, int(mask.sum()), int(res["Responsive"].sum()),
                 int(res["Tuned"].sum()), c.get("tuned_mu_ms", [30, 400]),
                 float(np.nanmedian(res["ExpN"][res["Responsive"] > 0])) if res["Responsive"].any() else np.nan)
        full = np.full(Y.shape, np.nan, np.float32)
        full[:, mask] = Y[:, mask]
        stack.append((full, isi, ref32))
        resp_stack.append(responsive)
        ses_used.append(ses)
        if c.get("plots", True):
            from .masks import mean_epi

            bg.append(mean_epi(settings, sub, ses))
            _plot(settings, sub, ses, tag, res, mask, ref_img, bg[-1], single, d)
    if len(stack) > 1:
        # session-averaged amplitude curves (sessions differ in dose): more signal for the tuning fits
        Ym = np.nanmean([s[0] for s in stack], 0)
        isi_m = np.nanmean([s[1] for s in stack], 0) if all(s[1] is not None for s in stack) else None
        ref_m = np.nanmean([s[2] for s in stack], 0) if all(s[2] is not None for s in stack) else None
        resp_m = np.mean(resp_stack, 0) >= 0.5                                  # responsive in most sessions
        mask = np.isfinite(Ym).all(0) & (np.abs(Ym).sum(0) > 0)
        res = duration_fits(d, Ym[:, mask], None if isi_m is None else isi_m[mask],
                            None if ref_m is None else ref_m[mask], c, pulses=pulses)
        res["Responsive"] = resp_m[mask].astype(np.float32)
        res["Tuned"] = tuned_mask(res, resp_m[mask], c).astype(np.float32)
        d_out = out_dir(settings, "durationmaps", sub)
        pre = file_prefix(settings, sub)
        _save_maps(res, mask, ref_img, lambda k: d_out / f"{pre}_ses-avg_desc-{tag}{k}.nii.gz")
        log.info("%s session average durationmaps: %d responsive, %d tuned", sub, int(res["Responsive"].sum()),
                 int(res["Tuned"].sum()))
        if c.get("plots", True) and bg:
            _plot(settings, sub, "ses-avg", tag, res, mask, ref_img, np.mean(bg, 0), single, d)
    if stack:
        _dose_maps(settings, sub, tag, d, stack, resp_stack, ses_used, ref_img, np.mean(bg, 0) if bg else None,
                   pulses=pulses)


def _safe(label: str) -> str:
    return "".join(ch for ch in str(label) if ch.isalnum())


def _dose_maps(settings, sub, tag, d, stack, resp_stack, ses_used, ref_img, bg_arr, pulses=None) -> None:
    """Per dose: power-law fit (A, n, R2), CTS-model fit (Zhou*) and isi_64 / dur_32 ratio on the dose's session-averaged amplitudes; difference maps
    of n, A and the ratio between doses.

    Contrasts: ``durationmaps.dose_contrasts`` ([[a, b], ...] -> a - b), default: every dose vs the reference, then
    the remaining pairs in ``group.condition_order`` (10 mg - placebo, 5 mg - placebo, 10 mg - 5 mg). Differences are
    computed where the voxel is responsive at both doses (responsive in most sessions of that dose).
    """
    from .config import sub_label
    from .group import load_conditions

    cond, cfg = load_conditions(settings)
    if cond is None:
        return
    c = settings["durationmaps"]
    lab = cfg["label"]
    s_lab = sub_label(sub, settings)
    dose_of = {}
    for ses in ses_used:
        hit = cond[(cond["sub"] == s_lab) & (cond["ses"] == ses)]
        if len(hit):
            dose_of[ses] = hit[lab].iloc[0]
    levels = [lv for lv in cfg["order"] if lv in set(dose_of.values())]
    if len(levels) < 2:
        log.info("%s: fewer than two doses with data, no dose difference maps", s_lab)
        return
    n_grid = np.linspace(*c.get("n_range", [-1.0, 2.0]), int(c.get("n_n", 301)))
    d_out = out_dir(settings, "durationmaps", sub)
    pre = file_prefix(settings, sub)
    fits, resp = {}, {}
    for lev in levels:
        idx = [k for k, ses in enumerate(ses_used) if dose_of.get(ses) == lev]
        Ym = np.nanmean([stack[k][0] for k in idx], 0)
        resp[lev] = np.mean([resp_stack[k] for k in idx], 0) >= 0.5
        ok = np.isfinite(Ym).all(0) & (np.abs(Ym).sum(0) > 0)
        A = np.full(ok.shape, np.nan, np.float32)
        n = np.full(ok.shape, np.nan, np.float32)
        r2 = np.full(ok.shape, np.nan, np.float32)
        Yv = Ym[:, ok]
        for i in range(0, Yv.shape[1], 50000):
            pw = fit_power_grid(d, Yv[:, i:i + 50000], n_grid)
            sl = np.flatnonzero(ok)[i:i + 50000]
            A.flat[sl], n.flat[sl], r2.flat[sl] = pw["A"], pw["n"], pw["r2"]
        fits[lev] = {"ExpA": A, "ExpN": n, "ExpR2": r2}
        isi_lev = (np.nanmean([stack[k][1] for k in idx], 0) if all(stack[k][1] is not None for k in idx) else None)
        zf = zhou_fit(Yv, None if isi_lev is None else isi_lev[ok], pulses, c)
        if zf is not None:
            for k, v in zf.items():
                full = np.full(ok.shape, np.nan, np.float32)
                full[ok] = v
                fits[lev][k] = full
        # isi_64 / dur_32 on the dose's session-averaged amplitudes (same measure as the fits)
        if all(stack[k][1] is not None and stack[k][2] is not None for k in idx):
            isi_m = np.nanmean([stack[k][1] for k in idx], 0)
            ref_m = np.nanmean([stack[k][2] for k in idx], 0)
            with np.errstate(divide="ignore", invalid="ignore"):
                fits[lev]["IsiRatio"] = np.where(ref_m > 0, isi_m / ref_m, np.nan).astype(np.float32)
        for k, v in fits[lev].items():
            m = np.isfinite(v)
            io.save_nifti(v[m], m, ref_img, d_out / f"{pre}_{lab}-{_safe(lev)}_desc-{tag}{k}.nii.gz", fill=np.nan)
        log.info("%s %s: dose map from sessions %s; median n %.2f in responsive voxels", s_lab, lev,
                 [ses_used[k] for k in idx], float(np.nanmedian(n[resp[lev]])) if resp[lev].any() else np.nan)
    pairs = c.get("dose_contrasts")
    if not pairs:
        ref = cfg.get("reference")
        pairs = [[lv, ref] for lv in levels if ref and lv != ref and ref in levels]
        pairs += [[a, b] for i, b in enumerate(levels) for a in levels[i + 1:] if b != ref and [a, b] not in pairs]
    for a, b in pairs:
        if a not in fits or b not in fits:
            continue
        both = resp[a] & resp[b]
        name = f"{_safe(a)}Vs{_safe(b)}"
        for k in ("ExpN", "ExpA", "IsiRatio"):
            if k not in fits[a] or k not in fits[b]:
                continue
            diff = fits[a][k] - fits[b][k]
            m = both & np.isfinite(diff)
            io.save_nifti(diff[m], m, ref_img, d_out / f"{pre}_contrast-{name}_desc-{tag}d{k}.nii.gz", fill=np.nan)
            vals = diff[m]
            log.info("%s %s - %s: d%s median %.3f (IQR %.3f to %.3f) in %d voxels responsive at both", s_lab, a, b,
                     k, *(np.nanpercentile(vals, [50, 25, 75]) if vals.size else [np.nan] * 3), int(m.sum()))
            if c.get("plots", True) and bg_arr is not None and vals.size:
                _plot_diff(settings, sub, f"{a} - {b}", f"contrast-{name}_desc-{tag}d{k}", diff, m, ref_img, bg_arr,
                           {"ExpN": "exponent n", "ExpA": "scale A", "IsiRatio": "isi_64 / dur_32 ratio"}[k])


def _plot_diff(settings, sub, label, stem, diff, m, ref_img, bg_arr, what) -> None:
    from nibabel.affines import apply_affine
    from nilearn import plotting

    fig_dir = out_dir(settings, "figures", sub) / f"{file_prefix(settings, sub)}_durationmaps"
    fig_dir.mkdir(parents=True, exist_ok=True)
    aff = ref_img.affine
    zs = apply_affine(aff, np.argwhere(bg_arr > 0))[:, 2]
    cuts = list(np.linspace(np.percentile(zs, 8), np.percentile(zs, 92), 12))
    vol = np.zeros(m.shape, np.float32)
    vol[m] = diff[m]
    lim = float(np.nanpercentile(np.abs(diff[m]), 98)) or 1.0
    disp = plotting.plot_stat_map(nib.Nifti1Image(vol, aff), bg_img=nib.Nifti1Image(bg_arr.astype(np.float32), aff),
                                  display_mode="z", cut_coords=cuts, cmap="RdBu_r", vmin=-lim, vmax=lim,
                                  symmetric_cbar=True, threshold=1e-9, draw_cross=False, black_bg=True, dim=0,
                                  title=f"{sub} {what}: {label} (voxels responsive at both doses)")
    disp.savefig(str(fig_dir / f"{file_prefix(settings, sub)}_{stem}.png"), dpi=100)
    disp.close()


def _plot(settings, sub, ses, tag, res, mask, ref_img, bg_arr, single, d) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from nibabel.affines import apply_affine
    from nilearn import plotting

    fig_dir = out_dir(settings, "figures", sub) / f"{file_prefix(settings, sub)}_durationmaps"
    fig_dir.mkdir(parents=True, exist_ok=True)
    aff = ref_img.affine
    bg = nib.Nifti1Image(bg_arr.astype(np.float32), aff)
    zs = apply_affine(aff, np.argwhere(bg_arr > 0))[:, 2]
    cuts = list(np.linspace(np.percentile(zs, 8), np.percentile(zs, 92), 12))
    resp = res["Responsive"] > 0
    tuned = res["Tuned"] > 0

    def vol(vals, sel):
        out = np.zeros(mask.shape, np.float32)
        v = np.where(sel, vals, 0)
        out[mask] = np.nan_to_num(v)
        return nib.Nifti1Image(out, aff)

    specs = [("ExpN", resp, "exponent n (responsive voxels)", "viridis", 0, 1),
             ("ExpA", resp, "scale A (responsive voxels)", "hot", None, None),
             ("IsiRatio", resp, "isi_64 / dur_32 (responsive voxels)", "coolwarm", 0.5, 1.5),
             ("R2GainAdj", resp, "adjusted R2 gain Gaussian - power law (responsive)", "RdBu_r", -0.5, 0.5),
             ("GaussMu", tuned, f"preferred duration mu, ms (tuned voxels, n={int(tuned.sum())})", "plasma",
              None, None),
             ("GaussSigma", tuned, "tuning width sigma, log units (tuned voxels)", "viridis", None, None)]
    for key, sel, title, cmap, vmin, vmax in specs:
        vals = res[key]
        if not np.any(sel & np.isfinite(vals)):
            continue
        if vmin is None:
            vmin, vmax = np.nanpercentile(vals[sel], [2, 98])
        thr = 1e-6 if key not in ("R2Gain", "R2GainAdj") else 0.0
        disp = plotting.plot_stat_map(vol(vals, sel), bg_img=bg, display_mode="z", cut_coords=cuts, cmap=cmap,
                                      vmin=vmin, vmax=vmax, symmetric_cbar=False, threshold=thr, draw_cross=False,
                                      black_bg=True, dim=0, title=f"{sub} {ses} {title}")
        disp.savefig(str(fig_dir / f"{file_prefix(settings, sub)}_{ses}_desc-{tag}{key}.png"), dpi=100)
        disp.close()
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.5))
    if tuned.any():
        axes[0].hist(res["GaussMu"][tuned], bins=np.geomspace(10, 1000, 25), color="0.3")
        axes[0].set_xscale("log")
    axes[0].set(title=f"preferred duration, tuned voxels (n={int(tuned.sum())})", xlabel="mu (ms)")
    axes[1].hist(res["ExpN"][resp], bins=40, color="0.3")
    axes[1].set(title=f"exponent n, responsive voxels (n={int(resp.sum())})", xlabel="n")
    axes[2].hist(res["R2GainAdj"][resp], bins=40, color="0.3")
    axes[2].axvline(settings["durationmaps"].get("tuned_min_r2_gain", 0.1), color="r", lw=1)
    axes[2].set(title="adjusted R2 gain Gaussian - power law (responsive)", xlabel="delta adjusted R2")
    fig.suptitle(f"{sub} {ses} durationmaps ({tag}; durations {', '.join(f'{1000 * x:.0f}' for x in d)} ms)")
    fig.tight_layout()
    fig.savefig(fig_dir / f"{file_prefix(settings, sub)}_{ses}_desc-{tag}_hist.png", dpi=110)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Group figure: per-participant difference maps, one row per participant
# ---------------------------------------------------------------------------
PARAM_LABELS = {"ExpN": "exponent n", "ExpA": "scale A", "IsiRatio": "isi_64 / dur_32 ratio"}


def plot_contrast_mosaics(settings: dict, subs=None) -> list:
    """For every dose contrast x parameter (dExpN, dExpA, dIsiRatio): one figure, one row per participant, axial
    slices densely sampled from the bottom of the participant's difference map up to ``durationmaps.mosaic_z_max_mm``
    (world z, mm). Shared symmetric colour scale per figure. Returns the written paths."""
    import re

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize
    from nibabel.affines import apply_affine
    from nilearn import plotting

    from .config import discover_subjects, sub_label
    from .masks import mean_epi

    c = settings["durationmaps"]
    tag = c.get("source", "twostage_fir").replace("_", "") + c.get("measure", "peak").capitalize()
    n_sl, z_max = int(c.get("mosaic_slices", 14)), float(c.get("mosaic_z_max_mm", 35))
    root = settings["paths"]["output"] / "durationmaps"
    subs = [sub_label(s, settings) for s in subs] if subs else discover_subjects(settings, require_bold=False)
    pat = re.compile(rf"_contrast-(\w+?)_desc-{tag}d(ExpN|ExpA|IsiRatio)\.nii\.gz$")
    found = {}                                        # (contrast, param) -> {sub: path}
    for s in subs:
        for f in sorted((root / s).glob(f"{s}_*_contrast-*_desc-{tag}d*.nii.gz")):
            m = pat.search(f.name)
            if m:
                found.setdefault((m.group(1), m.group(2)), {})[s] = f
    fig_dir = out_dir(settings, "figures") / "group" / "durationmaps"
    fig_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for (contrast, param), paths in sorted(found.items()):
        rows = [s for s in subs if s in paths]
        data = {s: nib.load(paths[s]) for s in rows}
        allv = np.concatenate([np.asanyarray(img.dataobj)[np.isfinite(np.asanyarray(img.dataobj))]
                               for img in data.values()])
        lim = float(np.nanpercentile(np.abs(allv), 98)) if allv.size else 1.0
        user = (c.get("mosaic_limits") or {}).get(param)          # number: +-value; [vmin, vmax]: explicit
        vmin, vmax = (-lim, lim) if user is None else ((-float(user), float(user)) if np.isscalar(user)
                                                       else (float(user[0]), float(user[1])))
        fig_w, row_h = 1.25 * n_sl + 2.2, 1.35
        fig = plt.figure(figsize=(fig_w, row_h * len(rows) + 0.9))
        H = row_h * len(rows) + 0.9
        for i, s in enumerate(rows):
            img = data[s]
            v = np.asanyarray(img.dataobj, dtype=np.float32)
            ok = np.isfinite(v)
            z = apply_affine(img.affine, np.argwhere(ok))[:, 2]
            z_lo = float(np.percentile(z, 1)) if z.size else -20.0
            z_hi = min(z_max, float(np.percentile(z, 99))) if z.size else z_max
            cuts = list(np.linspace(z_lo, max(z_hi, z_lo + 1), n_sl))
            sessions = sorted(p.name for p in (settings["paths"]["output"] / "masks" / s).glob("ses-*"))
            try:
                bg_arr = np.mean([mean_epi(settings, s, se) for se in sessions], 0)
                bg = nib.Nifti1Image(bg_arr.astype(np.float32), img.affine)
            except Exception:                                  # noqa: BLE001 - background is cosmetic
                bg = None
            vol = nib.Nifti1Image(np.where(ok, v, 0).astype(np.float32), img.affine)
            # crop x/y to the data extent (+ margin) so the slices zoom into the occipital response
            if ok.any():
                ij = np.argwhere(ok)
                mg = int(c.get("mosaic_margin_vox", 8))
                # percentile range of the data positions (mosaic_crop_percentiles): scattered voxels elsewhere
                # (frontal/parietal stragglers) don't widen the occipital view
                plo, phi = c.get("mosaic_crop_percentiles", [5, 95])
                lo_i = np.percentile(ij, plo, axis=0).astype(int)
                hi_i = np.percentile(ij, phi, axis=0).astype(int)
                # crop the voxel axes that map to world x (L/R) and y (A/P); keep the axis mapping to z (S/I) whole
                codes = nib.aff2axcodes(img.affine)
                sl = tuple(slice(None) if codes[ax] in ("S", "I") else
                           slice(max(lo_i[ax] - mg, 0), hi_i[ax] + mg + 1) for ax in range(3))
                vol = vol.slicer[sl]
                bg = bg.slicer[sl] if bg is not None else None
            y0 = (H - 0.6 - row_h * (i + 1)) / H
            rect = [1.1 / fig_w, y0, (fig_w - 2.2) / fig_w, row_h / H * 0.95]
            plotting.plot_stat_map(vol, bg_img=bg, display_mode="z", cut_coords=cuts, cmap="RdBu_r", vmin=vmin,
                                   vmax=vmax, symmetric_cbar=False, threshold=1e-9, colorbar=False, annotate=False,
                                   draw_cross=False, black_bg=True, dim=0, figure=fig, axes=rect)
            fig.text(0.1 / fig_w, y0 + row_h / H * 0.45, f"{s}\nn={int(ok.sum())}", fontsize=8, va="center",
                     color="w")
            fig.text(rect[0] + rect[2], y0 + 0.02 / H, f"z {cuts[0]:.0f}…{cuts[-1]:.0f} mm", fontsize=6,
                     ha="right", color="w")
        cax = fig.add_axes([(fig_w - 0.95) / fig_w, 0.3 / H, 0.15 / fig_w, (H - 1.2) / H])
        cb = fig.colorbar(ScalarMappable(Normalize(vmin, vmax), "RdBu_r"), cax=cax)
        cb.set_label(f"delta {PARAM_LABELS[param]}", color="w")
        cb.ax.tick_params(colors="w")
        a, b = contrast.split("Vs") if "Vs" in contrast else (contrast, "")
        fig.text(0.5, (H - 0.3) / H, f"{PARAM_LABELS[param]}: {a} - {b} per participant ({tag}; voxels responsive at "
                 f"both doses; {n_sl} axial slices up to z={z_max:.0f} mm; shared colour scale)", ha="center",
                 fontsize=10, color="w")
        out = fig_dir / f"group_task-{settings['data']['task']}_contrast-{contrast}_desc-{tag}d{param}_mosaic.png"
        fig.savefig(out, dpi=90, facecolor="k")
        plt.close(fig)
        written.append(out)
        log.info("durationmaps mosaic %s d%s: %d participants -> %s", contrast, param, len(rows), out.name)
    if not found:
        log.warning("no durationmaps contrast maps found under %s (run durationmaps with dose labels first)", root)
    return written
