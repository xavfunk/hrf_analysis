"""CTS (multi-condition target task): FIR, GLMsingle, joint GLMsingle, two-stage, summary and group."""

import copy
import json

import numpy as np
import pandas as pd
import pytest

from hrf_analysis import confounds, fir, glmsingle_run, masks, summarize, twostage
from hrf_analysis.config import condition_names, result_path, select_task

from .conftest import CTS_DUR, CTS_GAIN

pytest.importorskip("glmsingle")


@pytest.fixture
def cts(settings):
    """HRF-task outputs (FIR + GLMsingle) in place, CTS confounds computed; returns (hrf_settings, cts_settings)."""
    h = copy.deepcopy(settings)
    c = select_task(h, "CTS")
    roi_targets = [
        {"name": "brain_vox", "selection": "all_in_mask", "mask": "brain", "aggregation": "voxel"},
        {"name": "V1_before", "selection": "roi", "roi": "V1", "aggregation": "average_before"},
        {"name": "V1_after", "selection": "roi", "roi": "V1", "aggregation": "average_after"},
    ]
    c["targets"] = roi_targets
    masks.make_masks(h, "01")
    for ses in ("01", "02"):
        confounds.make_confounds(h, "01", ses)
        fir.run_fir(h, "01", ses)
        confounds.make_confounds(c, "01", ses)
    glmsingle_run.run_glmsingle(h, "01", "01")
    return h, c


def test_task_selection(settings):
    c = select_task(settings, "CTS")
    assert condition_names(c)[0] == "dur_0" and len(condition_names(c)) == 8
    j = select_task(settings, "HRFCTS")
    assert condition_names(j) == condition_names(c)[1:] + ["stim"]


def test_fir_cts_conditions(cts):
    _, c = cts
    fir.run_fir(c, "01", "01")
    reg = pd.read_csv(result_path(c, "fir", "01", "01", "regions", "tsv"), sep="\t")
    assert set(reg.condition) == set(condition_names(c))                 # dur_0 included in FIR
    peak = reg[(reg.target == "V1_before") & (reg.fold == "all")].groupby("condition").beta.max()
    assert peak["dur_64"] > peak["dur_2"] and abs(reg.loc[reg.condition == "dur_0", "beta"]).max() < peak["dur_64"]


def test_glmsingle_cts_drops_null(cts):
    _, c = cts
    glmsingle_run.run_glmsingle(c, "01", "01")
    meta = json.loads(result_path(c, "glmsingle", "01", "01", "glmsingle", "json").read_text())
    assert meta["conditions"] == condition_names(c)[1:]                   # dur_0 dropped
    assert all(n == 4 for n in meta["n_trials_per_condition"].values())   # 2 runs x 2 events per condition
    reg = pd.read_csv(result_path(c, "glmsingle", "01", "01", "regions", "tsv"), sep="\t")
    b = reg[reg.target == "V1_before"].set_index("condition").meanbeta
    assert b["dur_64"] > b["dur_2"]


def test_joint_glmsingle(cts):
    _, c = cts
    j = select_task(c, "HRFCTS")
    glmsingle_run.run_glmsingle(j, "01", "01")
    meta = json.loads(result_path(j, "glmsingle", "01", "01", "glmsingle", "json").read_text())
    assert meta["conditions"][-1] == "stim" and len(meta["bold"]) == 4    # 2 CTS + 2 HRF runs


@pytest.mark.parametrize("source", ["glmsingle", "fir"])
def test_twostage_recovers_gains(cts, source):
    _, c = cts
    twostage.run_twostage(c, "01", "01", sources=[source])
    reg = pd.read_csv(result_path(c, "twostage", "01", "01", f"{source}regions", "tsv"), sep="\t")
    r = reg[reg.target == "V1_before"].set_index("condition")
    names = [n for n in condition_names(c) if n != "dur_0"]
    est = r.loc[names, "beta"].to_numpy()
    true = CTS_GAIN[1:]
    # gains fall with duration (sub-linear summation) and are recovered up to a common scale
    assert np.corrcoef(np.log(np.clip(est[2:], 1e-6, None)), np.log(true[2:]))[0, 1] > 0.8
    assert est[names.index("dur_64")] < est[names.index("dur_8")]
    assert r["cvr2"].iloc[0] > 0.2


def test_cts_summary_and_group(cts):
    from hrf_analysis.group import run_group

    _, c = cts
    for ses in ("01", "02"):
        fir.run_fir(c, "01", ses)
    glmsingle_run.run_glmsingle(c, "01", "01")
    glmsingle_run.run_glmsingle(select_task(c, "HRFCTS"), "01", "01")
    twostage.run_twostage(c, "01", "01")
    c["summary"]["plots"] = True
    tc, mt = summarize.summarize_subject(c, "01")
    assert {"fir", "glmsingle", "glmsingle_joint", "twostage_glmsingle", "twostage_fir"} <= set(mt.stream)
    assert "stim" not in set(mt[mt.stream == "glmsingle_joint"].condition)   # only CTS conditions
    auc = mt[(mt.stream == "twostage_fir") & (mt.target == "V1_before") & (mt.ses == "ses-01")].set_index("condition").auc
    assert auc["dur_64"] > auc["dur_2"]
    run_group(c)
    figs = {f.name for f in (c["paths"]["output"] / "figures" / "group").glob("*task-CTS*")}
    assert any(n.endswith("_conditions.png") for n in figs) and any(n.endswith("_duration.png") for n in figs)
    assert any(n.endswith("_dose_summary.png") for n in figs)
    pl = pd.read_csv(c["paths"]["output"] / "group" / "group_task-CTS_desc-powerlaw.tsv", sep="\t")
    n_fir = pl[(pl.stream == "twostage_fir") & (pl.target == "V1_before") & (pl.measure == "auc")]["n"]
    assert ((n_fir > 0.2) & (n_fir < 0.8)).all()                         # simulated AUC ~ d^0.5


def test_pulse_area_exact_at_coarse_dt():
    """Regressor area equals the pulse duration even when pulses are shorter than dt (17 ms at dt = 50 ms)."""
    h = np.zeros(200)
    h[0] = 1 / 0.05                                   # unit-integral impulse at dt = 0.05
    for dur in (2 / 120, 4 / 120, 0.5):
        r = twostage.pulse_response(h, [[0.0, dur]], 0.05)
        assert r.sum() * 0.05 == pytest.approx(dur, rel=1e-9)


def test_power_law_fit_recovers_exponent():
    from hrf_analysis.group import fit_power_law

    d = np.array([2, 4, 8, 16, 32, 64]) / 120
    A, n, r2 = fit_power_law(d, 10 * d ** 0.4)
    assert A == pytest.approx(10, rel=1e-4) and n == pytest.approx(0.4, abs=1e-4) and r2 == pytest.approx(1)


def test_joint_uses_target_task_targets(settings):
    import copy as _c

    s = _c.deepcopy(settings)
    s["tasks"]["CTS"]["targets"] = [{"name": "cts_only", "selection": "roi", "roi": "V1",
                                     "aggregation": "average_before"}]
    assert [t["name"] for t in select_task(s, "HRFCTS")["targets"]] == ["cts_only"]


def test_fixed_voxel_set_same_across_sessions(cts):
    from hrf_analysis.targets import Context, resolve_targets
    from hrf_analysis import io as _io

    _, c = cts
    c = copy.deepcopy(c)
    c["targets"] = [{"name": "fix", "selection": "roi_topk", "roi": "V1", "metric": "fir_cvr2", "metric_task": "HRF",
                     "metric_source": "all_sessions", "k": 30, "exclude_low_intensity": 20,
                     "low_intensity_reference": "local", "low_intensity_source": "all_sessions",
                     "aggregation": "average_before"}]
    sel = []
    for ses in ("01", "02"):
        sess = _io.load_session(c, "01", ses)
        (t,), _ = resolve_targets(Context(c, sess.sub, sess.ses, sess.ref_img, masks.load_session_masks(c, "01", ses)))
        sel.append(t.mask)
    assert np.array_equal(sel[0], sel[1]) and sel[0].sum() == 30


def test_simcheck_recovers_true_exponent(cts):
    from hrf_analysis.simcheck import run_simcheck

    _, c = cts
    c = copy.deepcopy(c)
    for ses in ("01", "02"):
        fir.run_fir(c, "01", ses)
    c["simcheck"] = {"targets": ["V1_before"], "n_true": 0.3, "A": 10.0, "n_reps": 20, "seed": 1}
    df = run_simcheck(c, "01")
    assert {"own", "common"} == set(df.scenario) and {"fir", "twostage_fir"} <= set(df.estimator)
    med = df[(df.estimator == "twostage_fir") & (df.measure == "auc")].groupby("scenario")["n"].median()
    assert (abs(med - 0.3) < 0.15).all()


def test_durationmap_fits_tuned_vs_monotonic():
    from hrf_analysis.durationmaps import duration_fits, tuned_mask

    rng = np.random.default_rng(0)
    d = np.array([2, 4, 8, 16, 32, 64]) / 120
    tuned = 0.5 + 2.0 * np.exp(-(np.log(d) - np.log(0.12)) ** 2 / (2 * 0.7 ** 2))   # peak at 120 ms
    mono = 4.0 * d ** 0.35
    Y = np.column_stack([tuned + 0.02 * rng.standard_normal(6), mono + 0.02 * rng.standard_normal(6)])
    res = duration_fits(d, Y, None, None, {})
    assert 90 < res["GaussMu"][0] < 160 and res["R2Gain"][0] > 0.3                 # tuned voxel found
    assert abs(res["ExpN"][1] - 0.35) < 0.05 and abs(res["ExpA"][1] - 4.0) < 0.3      # power law recovered
    flags = tuned_mask(res, np.array([True, True]), {"tuned_mu_ms": [30, 400], "tuned_min_r2_gain": 0.1})
    assert flags.tolist() == [True, False]


def test_durationmaps_runs_on_twostage(cts):
    from hrf_analysis.durationmaps import run_durationmaps

    _, c = cts
    c = copy.deepcopy(c)
    for ses in ("01", "02"):
        twostage.run_twostage(c, "01", ses, sources=["fir"])
    c["durationmaps"] = {"source": "twostage_fir", "measure": "peak", "plots": True}
    run_durationmaps(c, "01")
    d_out = c["paths"]["output"] / "durationmaps" / "sub-01"
    n_map = sorted(d_out.glob("ses-01/*desc-twostagefirPeakExpN.nii.gz"))
    assert n_map and list(d_out.glob("*ses-avg_desc-twostagefirPeakGaussMu.nii.gz"))
    import nibabel as nib
    from hrf_analysis.masks import load_roi
    n = np.asanyarray(nib.load(n_map[0]).dataobj)
    roi = load_roi(c, "01", "V1", nib.load(n_map[0]))
    assert 0.2 < np.nanmedian(n[roi & np.isfinite(n)]) < 0.8                        # simulated summation d^0.5


def test_durationmaps_dose_contrasts(cts, tmp_path):
    from hrf_analysis.durationmaps import run_durationmaps

    _, c = cts
    c = copy.deepcopy(c)
    for ses in ("01", "02"):
        twostage.run_twostage(c, "01", ses, sources=["fir"])
    csv = tmp_path / "rand.csv"
    csv.write_text(",ses-01,ses-02\nsub-01,placebo,10 mg\n")
    c["group"].update({"conditions_file": str(csv), "condition_label": "dose",
                       "condition_order": ["placebo", "5 mg", "10 mg"], "condition_reference": "placebo"})
    c["durationmaps"] = {"source": "twostage_fir", "measure": "peak", "plots": False, "min_cvr2": 0.0}
    run_durationmaps(c, "01")
    d_out = c["paths"]["output"] / "durationmaps" / "sub-01"
    for k in ("dExpN", "dExpA", "dIsiRatio"):
        assert list(d_out.glob(f"*contrast-10mgVsplacebo_desc-twostagefirPeak{k}.nii.gz")), k
    assert list(d_out.glob("*dose-placebo_desc-twostagefirPeakExpN.nii.gz"))


def test_zhou_cts_model_recovers_parameters():
    """Noise-free CTS-model amplitudes (Zhou et al. 2018) are fitted back to the generating grid point."""
    import numpy as np

    from hrf_analysis.durationmaps import fit_zhou_grid, zhou_bank

    pulses = [[[0.0, d]] for d in (0.0167, 0.0333, 0.0667, 0.1333, 0.2667, 0.5333)] + [[[0.0, 0.1333], [0.6667, 0.1333]]]
    cfg = {"zhou": {"n": [1.0, 4.0], "n_n": 7, "n_tau": 9, "n_sigma": 9}}
    P, S = zhou_bank(pulses, cfg)
    assert S.shape == (len(P), 7) and np.all(np.diff(S[:, :6], axis=1) >= -1e-12)   # monotonic in duration
    idx = np.array([3, 100, 250, 400])
    f = fit_zhou_grid((S[idx] * 7.0).T, P, S)
    np.testing.assert_allclose(f["tau"] / 1000, P[idx, 0])
    np.testing.assert_allclose(f["n"], P[idx, 2])
    np.testing.assert_allclose(f["g"], 7.0, rtol=1e-6)
    assert np.all(f["r2"] > 0.999999)
