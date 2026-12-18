import copy

import numpy as np
import pandas as pd
import pytest

from hrf_analysis import confounds, fir, io, masks, summarize
from hrf_analysis.config import discover_sessions, result_path

from .conftest import TR, stim_response


def _corr(a, b):
    return float(np.corrcoef(a, b)[0, 1])


def test_discovery_and_alignment(settings):
    assert discover_sessions(settings) == [("sub-01", "ses-01"), ("sub-01", "ses-02")]
    sess = io.load_session(settings, "01", "01")
    assert sess.n_runs == 2 and all(d.shape[0] == 156 for d in sess.designs)
    with pytest.raises(ValueError):
        io.align_design(np.zeros((160, 1)), 150, 4)


def test_masks(settings, dataset):
    _, lab, _ = dataset
    paths = masks.make_masks(settings, "01")
    m = masks.load_masks(settings, "01")
    assert m["wmcsf"].any() and m["wmcsf"].sum() < np.isin(lab, [2, 4]).sum()   # eroded
    assert not (m["wmcsf"] & (lab == 3)).any()                                     # never cortex
    assert (m["brain"] >= (lab > 0)).all()
    assert all(p.exists() for p in paths.values())


@pytest.fixture
def prepped(settings):
    masks.make_masks(settings, "01")
    for ses in ("01", "02"):
        confounds.make_confounds(settings, "01", ses)
    return settings


def _region_betas(settings, ses="01", target="V1_before"):
    df = pd.read_csv(result_path(settings, "fir", "01", ses, "regions", "tsv"), sep="\t")
    df = df[(df.target == target) & (df.fold == "all")].sort_values("time")
    return df.time.to_numpy(), df.beta.to_numpy()


def test_fir_recovers_hrf(prepped):
    s = prepped
    fir.run_fir(s, "01", "01")
    t, b = _region_betas(s)
    truth = stim_response(t)
    assert _corr(b, truth) > 0.95
    assert 1.0 < b.max() < 3.5           # simulated amplitude 2 % at the response peak
    m = pd.read_csv(result_path(s, "fir", "01", "01", "regionmetrics", "tsv"), sep="\t")
    assert (m.cvr2 > 0.2).all()
    for desc in ("betas", "r2", "cvr2"):
        assert result_path(s, "fir", "01", "01", desc).exists()


@pytest.mark.parametrize("mode", ["none", "canonical", "fir_design"])
@pytest.mark.parametrize("strategy", ["in_model", "preclean"])
def test_confound_options(prepped, mode, strategy):
    s = copy.deepcopy(prepped)
    s["confounds"]["orthogonalize"] = mode
    s["confounds"]["strategy"] = strategy
    fir.run_fir(s, "01", "01", skip_voxel=True)
    t, b = _region_betas(s)
    assert _corr(b, stim_response(t)) > 0.9


def test_acompcor_improves_fit(prepped):
    with_c = copy.deepcopy(prepped)
    fir.run_fir(with_c, "01", "01", skip_voxel=True)
    without = copy.deepcopy(prepped)
    without["confounds"]["n_acompcor"] = 0
    without["paths"]["output"] = prepped["paths"]["output"].parent / "out_noconf"
    masks.make_masks(without, "01")
    fir.run_fir(without, "01", "01", skip_voxel=True)
    t, b1 = _region_betas(with_c)
    _, b0 = _region_betas(without)
    truth = stim_response(t)
    assert np.abs(b1 - 2 * truth).mean() < 0.5 * np.abs(b0 - 2 * truth).mean()


def test_orthogonalize_removes_task():
    rng = np.random.default_rng(1)
    basis = rng.standard_normal((100, 3))
    conf = basis @ rng.standard_normal((3, 2)) + rng.standard_normal((100, 2))
    out = confounds.orthogonalize(conf, basis)
    assert np.allclose(np.column_stack([basis, np.ones(100)]).T @ out, 0, atol=1e-8)


def test_before_vs_after_and_summary(prepped):
    s = prepped
    for ses in ("01", "02"):
        fir.run_fir(s, "01", ses)
    tc, mt = summarize.summarize_subject(s, "01")
    fir_tc = tc[(tc.stream == "fir") & (tc.fold == "all") & (tc.ses == "ses-01")]
    before = fir_tc[fir_tc.aggregation == "average_before"].sort_values("time").value.to_numpy()
    after = fir_tc[fir_tc.aggregation == "average_after"].sort_values("time").value.to_numpy()
    assert np.allclose(before, after, atol=0.05)          # OLS is linear: identical up to float error
    ttp = mt[(mt.stream == "fir") & (mt.aggregation == "average_before")].time_to_peak
    true_ttp = summarize.hrf_metrics(np.arange(-3.2, 24, 0.05), stim_response(np.arange(-3.2, 24, 0.05)))["time_to_peak"]
    assert (np.abs(ttp - true_ttp) < 1.0).all()
    assert {"voxel", "average_before", "average_after"} <= set(mt.aggregation)


def test_topk_other_sessions(prepped):
    s = copy.deepcopy(prepped)
    s["targets"] = [{"name": "V1_top20", "selection": "roi_topk", "roi": "V1", "metric": "fir_cvr2", "k": 20,
                     "aggregation": "average_before"}]
    fir.run_fir(s, "01", "01")                     # ses-02 has no voxel fits yet -> target skipped
    assert not result_path(s, "fir", "01", "01", "regions", "tsv").exists()
    fir.run_fir(s, "01", "02")                     # selection from ses-01 cvR2
    df = pd.read_csv(result_path(s, "fir", "01", "02", "regionmetrics", "tsv"), sep="\t")
    assert df.n_voxels.tolist() == [20]


def test_hrf_metrics_analytic():
    t = np.arange(0, 30, 0.1)
    y = np.exp(-0.5 * ((t - 5) / 1.5) ** 2)
    m = summarize.hrf_metrics(t, y, dt=0.05)
    assert abs(m["time_to_peak"] - 5) < 0.06
    assert abs(m["fwhm"] - 2.3548 * 1.5) < 0.15


def test_fir_matches_nideconv():
    """Our design + OLS equals nideconv's own ResponseFitter for a single run without nuisance."""
    import nideconv

    rng = np.random.default_rng(3)
    n = 156
    onsets = np.arange(5, 140, 9) * TR
    y = rng.standard_normal((n, 2))
    X = fir.fir_basis_run([onsets], n, TR, [-3.2, 24.0])
    rf = nideconv.ResponseFitter(input_signal=y, sample_rate=1 / TR)
    rf.add_event("stim", onsets=onsets, basis_set="fir", interval=[-3.2, 24.0], n_regressors=17)
    rf.fit()
    ours = np.linalg.lstsq(np.column_stack([np.ones(n), X]), y, rcond=None)[0][1:]
    assert np.allclose(ours, rf.betas.loc["stim"].to_numpy(), atol=1e-8)


def test_empty_design_runs(settings, dataset, tmp_path):
    """Sessions whose design has an extra, empty run (sub-05/sub-19 ses-02 in the real data)."""
    import shutil

    root, _, _ = dataset
    s = copy.deepcopy(settings)
    new = tmp_path / "derivs"
    shutil.copytree(root, new)
    s["paths"]["aot_prep"], s["paths"]["design_matrices"] = new / "aot_prep", new / "design_matrices"
    f = new / "design_matrices/sub-01/ses-01/sub-01_ses-01_task-HRF_dms.npy"
    dms = np.load(f)
    np.save(f, np.concatenate([dms, np.zeros_like(dms[:1])]))   # 3 design runs, 2 BOLD runs, last empty
    sess = io.load_session(s, "01", "01")
    assert sess.n_runs == 2 and all(d.any() for d in sess.designs)
    np.save(f, np.concatenate([dms[:1], np.zeros_like(dms[:1])]))  # 2 design runs, 2nd empty -> drop BOLD run 2
    sess = io.load_session(s, "01", "01")
    assert sess.runs == [1]


def test_zero_run_design_skipped(settings, dataset, tmp_path):
    """sub-03 ses-04 / sub-14 ses-02 in the real data have designs of shape (0, 160, 1)."""
    import shutil

    root, _, _ = dataset
    s = copy.deepcopy(settings)
    new = tmp_path / "derivs"
    shutil.copytree(root / "design_matrices", new / "design_matrices")
    s["paths"]["design_matrices"] = new / "design_matrices"
    np.save(new / "design_matrices/sub-01/ses-02/sub-01_ses-02_task-HRF_dms.npy", np.zeros((0, 160, 1)))
    assert discover_sessions(s) == [("sub-01", "ses-01")]


def test_exclude_low_intensity(prepped):
    from hrf_analysis.targets import Context, resolve_targets

    s = copy.deepcopy(prepped)
    s["targets"] = [{"name": "V1", "selection": "roi", "roi": "V1", "aggregation": "average_after"},
                    {"name": "V1_bright", "selection": "roi", "roi": "V1", "aggregation": "average_after",
                     "exclude_low_intensity": 20}]
    sess = io.load_session(s, "01", "01")
    ctx = Context(s, sess.sub, sess.ses, sess.ref_img, masks.load_masks(s, "01"))
    (full, bright), _ = resolve_targets(ctx)
    assert bright.n_voxels == pytest.approx(0.8 * full.n_voxels, abs=2)
    m = ctx.mean_epi()
    assert m[bright.mask].min() >= m[full.mask & ~bright.mask].max()


def test_exclude_low_intensity_local(prepped):
    from hrf_analysis.targets import Context, resolve_targets

    s = copy.deepcopy(prepped)
    s["targets"] = [{"name": "V1_local", "selection": "roi", "roi": "V1", "aggregation": "average_after",
                     "exclude_low_intensity": 20, "low_intensity_reference": "local", "low_intensity_fwhm_mm": 5}]
    sess = io.load_session(s, "01", "01")
    ctx = Context(s, sess.sub, sess.ses, sess.ref_img, masks.load_masks(s, "01"))
    (t,), _ = resolve_targets(ctx)
    rel = ctx.relative_epi(5.0)
    assert t.excluded.sum() > 0 and rel[t.mask].min() >= rel[t.excluded].max()


def test_icc1_known_values():
    from hrf_analysis.group import icc1

    rng = np.random.default_rng(0)
    subj = rng.normal(0, 2, 200)                                  # between-subject SD 2
    rows = [{"sub": i, "v": m + rng.normal(0, 1)} for i, m in enumerate(subj) for _ in range(3)]  # within SD 1
    icc, sdb, sdw, n = icc1(pd.DataFrame(rows), "v")
    assert n == 200 and abs(sdw - 1) < 0.1 and abs(icc - 4 / 5) < 0.06


def test_group_step(prepped):
    from hrf_analysis.group import run_group

    s = prepped
    for ses in ("01", "02"):
        fir.run_fir(s, "01", ses)
    summarize.summarize_subject(s, "01")
    s["summary"]["plots"] = True
    run_group(s)
    g = s["paths"]["output"] / "group"
    rel = pd.read_csv(g / "group_task-HRF_desc-reliability.tsv", sep="\t")
    assert {"icc1", "sd_between", "sd_within"} <= set(rel.columns) and len(rel)
    figs = list((s["paths"]["output"] / "figures" / "group").glob("*.png"))
    assert any(f.name.endswith("_hrf.png") for f in figs) and any(f.name.endswith("_metrics.png") for f in figs)


def test_conditions_loading_and_stats(settings, tmp_path):
    from hrf_analysis.group import attach_conditions, condition_stats, load_conditions, subject_condition_means

    csv = tmp_path / "rand.csv"
    csv.write_text(",ses-01,ses-02,ses-03,ses-04,ses-00\n"
                   "sub-01,placebo,5 mg,10 mg,,none\n"
                   "sub-02,10 mg,placebo,5 mg,10 mg,none\n"
                   "sub-03,5 mg,10 mg,placebo,,none\n")
    s = copy.deepcopy(settings)
    s["group"] = {"conditions_file": str(csv), "condition_label": "dose",
                  "condition_order": ["placebo", "5 mg", "10 mg"], "condition_reference": "placebo",
                  "condition_ignore": ["none"]}
    cond, cfg = load_conditions(s)
    assert len(cond) == 10 and set(cond.dose) == {"placebo", "5 mg", "10 mg"}   # ses-00 'none' dropped
    rows = []
    for sub, ses, dose in cond.itertuples(index=False):
        peak = {"placebo": 5.0, "5 mg": 6.0, "10 mg": 7.0}[dose] + (0.5 if ses == "ses-04" else 0.0)
        rows.append({"stream": "fir", "sub": sub, "ses": ses, "target": "V1", "aggregation": "average_before",
                     "peak": peak, "time_to_peak": 5.0, "fwhm": 4.0, "undershoot": -1.0})
    rows.append({"stream": "fir", "sub": "sub-09", "ses": "ses-01", "target": "V1", "aggregation": "average_before",
                 "peak": 1.0, "time_to_peak": 5.0, "fwhm": 4.0, "undershoot": -1.0})   # no assignment
    mt = attach_conditions(pd.DataFrame(rows), cond, "dose")
    assert mt.loc[mt["sub"] == "sub-09", "dose"].isna().all()
    sm = subject_condition_means(mt, "dose")
    assert sm.loc[(sm["sub"] == "sub-02") & (sm.dose == "10 mg"), "peak"].item() == pytest.approx(7.25)
    st = condition_stats(mt, cfg).set_index(["metric", "dose"])
    assert st.loc[("peak", "5 mg"), "diff_vs_ref"] == pytest.approx(1.0)
    assert st.loc[("peak", "10 mg"), "n_pairs"] == 3


def test_group_without_region_targets(prepped):
    """Only a voxel target: summary tables keep their header, group step warns instead of crashing."""
    from hrf_analysis.group import run_group

    s = copy.deepcopy(prepped)
    s["targets"] = [t for t in s["targets"] if t["aggregation"] == "voxel"]
    fir.run_fir(s, "01", "01")
    tc, _ = summarize.summarize_subject(s, "01")
    assert tc.empty
    f = s["paths"]["output"] / "summary" / "sub-01" / "sub-01_task-HRF_desc-timecourses.tsv"
    assert pd.read_csv(f, sep="\t").columns.tolist()[:3] == ["stream", "sub", "ses"]
    run_group(s)   # must not raise


def test_load_roi_sources_and_groups(tmp_path):
    """masks.roi_sources (<source>:<name>, under paths.output) and masks.roi_groups (union, nested)."""
    import nibabel as nib
    import numpy as np

    from hrf_analysis.masks import load_roi

    aff = np.eye(4)
    ref = nib.Nifti1Image(np.zeros((4, 4, 4), np.uint8), aff)
    d = tmp_path / "rois" / "sub-01"
    d.mkdir(parents=True)
    for name, idx in (("A", 0), ("B", 1), ("C", 2)):
        a = np.zeros((4, 4, 4), np.uint8)
        a[idx] = 1
        nib.Nifti1Image(a, aff).to_filename(d / f"sub-01_label-{name}_mask.nii.gz")
    settings = {"paths": {"output": tmp_path, "rois": tmp_path / "none"}, "data": {"sub_zfill": 2},
                "masks": {"roi_pattern": "{sub}_{roi}.nii.gz",
                          "roi_sources": {"atl": "rois/{sub}/{sub}_label-{roi}_mask.nii.gz"},
                          "roi_groups": {"AB": ["atl:A", "atl:B"], "ABC": ["AB", "atl:C"], "AX": ["atl:A", "atl:X"]}}}
    assert load_roi(settings, "01", "atl:B", ref).sum() == 16
    assert load_roi(settings, "01", "AB", ref).sum() == 32
    assert load_roi(settings, "01", "ABC", ref).sum() == 48
    assert load_roi(settings, "01", "AX", ref).sum() == 16          # missing member: warning, union of the rest
    assert load_roi(settings, "01", "atl:X", ref) is None


def test_threshold_topk_selector():
    """threshold_topk: voxels >= thr, or the k best when fewer than k pass."""
    import numpy as np

    from hrf_analysis.targets import SELECTORS

    class Ctx:
        def __init__(self, metric):
            self.masks = {"brain": np.ones(metric.shape, bool)}
            self._m = metric

        def named_mask(self, name):
            return np.ones(self._m.shape, bool)

        def metric_map(self, spec):
            return self._m

    m = np.linspace(0, 0.1, 1000).reshape(10, 10, 10)
    sel = SELECTORS["threshold_topk"]
    spec = {"name": "t", "roi": "R", "metric": "fir_cvr2", "thr": 0.025, "k": 100}
    assert sel(spec, Ctx(m)).sum() == (m >= 0.025).sum()            # 750 pass -> threshold
    out = sel({**spec, "thr": 0.099}, Ctx(m))                        # 10 pass -> top 100
    assert out.sum() == 100 and m[out].min() >= np.sort(m.ravel())[-100]


def test_session_replacements(settings):
    """data.session_replacements: the replaced session disappears from discovery."""
    from hrf_analysis.config import discover_sessions

    pairs = discover_sessions(settings, require_bold=False)
    sub, ses = pairs[0]
    others = [p for p in pairs if p[0] == sub and p[1] != ses]
    if not others:
        return
    s = {**settings, "data": {**settings["data"], "session_replacements": {sub: {others[0][1]: ses}}}}
    new = discover_sessions(s, require_bold=False)
    assert (sub, ses) not in new and others[0] in new
