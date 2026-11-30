import nibabel as nib
import numpy as np
import pandas as pd
import pytest

from hrf_analysis import glmsingle_run, masks, summarize
from hrf_analysis.config import result_path

pytest.importorskip("glmsingle")


def test_glmsingle_wmcsf_noise_pool(settings):
    masks.make_masks(settings, "01")
    glmsingle_run.run_glmsingle(settings, "01", "01")   # raises if the noise pool != WM/CSF mask
    m = masks.load_masks(settings, "01")
    pool = np.asanyarray(nib.load(result_path(settings, "glmsingle", "01", "01", "noisepool")).dataobj) > 0
    assert np.array_equal(pool, m["wmcsf"])
    reg = pd.read_csv(result_path(settings, "glmsingle", "01", "01", "regions", "tsv"), sep="\t")
    assert reg.loc[0, "target"] == "V1_before" and reg.loc[0, "meanbeta"] > 0.5
    # GLMsingle's library HRF peaks for the ROI should be in a plausible range
    _, mt = summarize.summarize_subject(settings, "01")
    g = mt[(mt.stream == "glmsingle") & (mt.target.str.startswith("V1"))]
    assert len(g) >= 2 and g.time_to_peak.between(3, 8).all()


def test_include_mask_truthiness():
    m = np.zeros((3, 1, 1), bool).view(glmsingle_run._IncludeMask)
    assert bool(m) is True
    assert (np.ones((3, 1, 1)) * m).sum() == 0


def test_glmsingle_outputs_and_figures(settings, tmp_path, monkeypatch):
    """Extra type-D fields, no-ridge betas, figures in figures/, raw .npy removed, nothing written to the cwd."""
    import copy

    s = copy.deepcopy(settings)
    s["glmsingle"]["save_figures"] = True
    monkeypatch.chdir(tmp_path)
    masks.make_masks(s, "01")
    glmsingle_run.run_glmsingle(s, "01", "02")
    for desc in ("hrfindexrun", "r2run", "fracvalue", "meanbetaTypeB", "meanbetaTypeC"):
        assert result_path(s, "glmsingle", "01", "02", desc).exists(), desc
    run_idx = nib.load(result_path(s, "glmsingle", "01", "02", "hrfindexrun"))
    assert run_idx.shape[-1] == 2                       # one volume per run
    raw = result_path(s, "glmsingle", "01", "02", "x").parent / "glmsingle_raw"
    assert not (raw / "TYPED_FITHRF_GLMDENOISE_RR.npy").exists() and not (raw / "RUNWISEFIR.npy").exists()
    figs = list((s["paths"]["output"] / "figures" / "sub-01").glob("*ses-02*_glmsingle/*.png"))
    names = {f.name for f in figs}
    assert any(n.endswith("map-hrfindex.png") for n in names) and "xvaltrend.png" in names, names
    assert not list(tmp_path.glob("GLMestimatesingletrial*"))
