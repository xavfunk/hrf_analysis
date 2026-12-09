"""Synthetic dataset: one subject, two sessions, two runs each, known HRF, structured WM/CSF noise."""

from __future__ import annotations

import nibabel as nib
import numpy as np
import pytest
from scipy.stats import gamma

from hrf_analysis.config import load_settings

TR, N_DES, N_DUMMY = 1.6, 160, 4
N_VOL = N_DES - N_DUMMY
SHAPE = (14, 14, 12)
AFFINE = np.diag([1.25, 1.25, 1.25, 1.0])


def true_hrf(t):
    t = np.clip(t, 0, None)
    return gamma.pdf(t, 6) - gamma.pdf(t, 16) / 6.0


def stim_response(times, stimdur=1.6, dt=0.01):
    """Response to a 1.6 s box at t=0, peak-normalised, evaluated at ``times``."""
    tf = np.arange(0, 40, dt)
    r = np.convolve((tf < stimdur).astype(float), true_hrf(tf))[: len(tf)] * dt
    r /= r.max()
    return np.interp(times, tf, r, left=0.0)


def make_labels():
    """aseg-like labels: brain ellipsoid = cortex (3), with a WM block (2) and a CSF block (4)."""
    x, y, z = np.indices(SHAPE)
    c = (np.array(SHAPE) - 1) / 2
    brain = ((x - c[0]) / 6.5) ** 2 + ((y - c[1]) / 6.5) ** 2 + ((z - c[2]) / 5.5) ** 2 <= 1
    lab = np.where(brain, 3, 0)
    lab[4:10, 4:10, 4:8] = 2      # WM
    lab[6:8, 6:8, 5:7] = 4        # CSF inside WM
    roi = np.zeros(SHAPE, bool)
    roi[1:4, 4:10, 3:9] = True    # "V1": cortex slab
    roi &= lab == 3
    return lab, roi


# CTS conditions in design order: pulses [[onset, duration], ...] (same as settings.yml tasks.CTS)
CTS_PULSES = [[], [[0, 2 / 120]], [[0, 4 / 120]], [[0, 8 / 120]], [[0, 16 / 120]], [[0, 32 / 120]],
              [[0, 64 / 120]], [[0, 16 / 120], [80 / 120, 16 / 120]]]
CTS_DUR = np.array([sum(p[1] for p in ps) for ps in CTS_PULSES])
CTS_GAIN = np.where(CTS_DUR > 0, CTS_DUR, 1.0) ** -0.5          # true gain per second: sub-linear summation


def cts_response(dms_run, amp=16.0, dt=0.01):
    """Synthetic CTS response (N_DES,): sum over events of gain_c * (pulses_c conv unit-integral HRF)."""
    tf = np.arange(0, N_DES * TR + 40, dt)
    h = true_hrf(np.arange(0, 32, dt))
    h /= h.sum() * dt
    stim = np.zeros(len(tf))
    for c, pulses in enumerate(CTS_PULSES):
        for row in np.flatnonzero(dms_run[:, c]):
            for on, dur in pulses:
                a = int(round((row * TR + on) / dt))
                stim[a:a + max(1, int(round(dur / dt)))] += amp * CTS_GAIN[c]
    resp = np.convolve(stim, h)[: len(tf)] * dt
    return resp[np.round(np.arange(N_DES) * TR / dt).astype(int)]


def make_run(rng, design_col, lab, roi, amp=2.0, noise_amp=1.5, resp=None):
    t = np.arange(N_DES) * TR
    # neural events -> BOLD response sampled at TR (onsets on the TR grid)
    if resp is None:
        resp = np.zeros(N_DES)
        for i in np.flatnonzero(design_col):
            resp += stim_response(t - t[i])
    # structured noise: 3 smooth sources present in WM/CSF and leaking into cortex
    src = np.stack([np.convolve(rng.standard_normal(N_DES), np.ones(6) / 6, "same") for _ in range(3)], 1)
    src = (src - src.mean(0)) / src.std(0)
    drift = np.linspace(-1, 1, N_DES)[:, None] * 0.5
    V = np.prod(SHAPE)
    # shared loading (survives ROI averaging, like physiological noise) + voxel-specific loading
    mix = (np.array([[1.0], [-0.7], [0.5]]) + 0.5 * rng.standard_normal((3, V))) * noise_amp
    data = 1000 + (src @ mix) + drift * rng.standard_normal(V) + rng.standard_normal((N_DES, V)) * 0.8
    task_vox = (lab.reshape(-1) == 3)
    gain = np.where(roi.reshape(-1), amp, 0.3 * amp) * task_vox
    data += resp[:, None] * gain[None] * 10  # 10 = 1% of 1000 per unit -> amp in % signal change
    data[:, lab.reshape(-1) == 0] = rng.standard_normal((N_DES, int((lab == 0).sum()))) * 5 + 50
    data = data[N_DUMMY:]  # aot_prep removed the dummies
    return data.T.reshape(SHAPE + (N_VOL,)).astype(np.float32)


@pytest.fixture(scope="session")
def dataset(tmp_path_factory):
    root = tmp_path_factory.mktemp("derivatives")
    rng = np.random.default_rng(0)
    lab, roi = make_labels()
    sub = "sub-01"
    fs = root / "freesurfer" / sub / "mri"
    fs.mkdir(parents=True)
    nib.MGHImage(lab.astype(np.int32), AFFINE).to_filename(fs / "aseg.mgz")
    rdir = root / "rois" / sub
    rdir.mkdir(parents=True)
    nib.Nifti1Image(roi.astype(np.uint8), AFFINE).to_filename(rdir / f"{sub}_space-T1w_res-1p25mm_roi-V1_mask.nii.gz")
    for ses in ("ses-01", "ses-02"):
        func = root / "aot_prep" / sub / ses / "func"
        func.mkdir(parents=True)
        dms = np.zeros((2, N_DES, 1))
        for r in range(2):
            # like the real HRF designs: 10 events/run, first at TR 15, ISI 11-15 TRs (17.6-24 s)
            onsets = list(15 + np.concatenate([[0], np.cumsum(rng.integers(11, 16, 9))]))
            dms[r, onsets, 0] = 1
            img = make_run(rng, dms[r, :, 0], lab, roi)
            name = f"{sub}_{ses}_task-HRF_rec-nordicstc_run-{r + 1:02d}_part-mag_bold_space-T1w_res-1p25mm_transform-affine.nii.gz"
            nib.Nifti1Image(img, AFFINE).to_filename(func / name)
        dd = root / "design_matrices" / sub / ses
        dd.mkdir(parents=True)
        np.save(dd / f"{sub}_{ses}_task-HRF_dms.npy", dms)
        # CTS: 2 runs, 8 conditions x 2 events, ISI 8-10 TRs (separate RNG so the HRF data stay unchanged)
        rng_c = np.random.default_rng(100 + int(ses[-2:]))
        dms_c = np.zeros((2, N_DES, 8))
        for r in range(2):
            order = rng_c.permutation(np.repeat(np.arange(8), 2))
            onset = 8
            for c in order:
                dms_c[r, onset, c] = 1
                onset += int(rng_c.integers(8, 11))
            img = make_run(rng_c, None, lab, roi, amp=1.0, resp=cts_response(dms_c[r]))
            name = f"{sub}_{ses}_task-CTS_rec-nordicstc_run-{r + 1:02d}_part-mag_bold_space-T1w_res-1p25mm_transform-affine.nii.gz"
            nib.Nifti1Image(img, AFFINE).to_filename(func / name)
        np.save(dd / f"{sub}_{ses}_task-CTS_dms.npy", dms_c)
    return root, lab, roi


@pytest.fixture
def settings(dataset, tmp_path):
    root, _, _ = dataset
    s = load_settings(overrides=[f"paths.derivatives={root}", f"paths.output={tmp_path / 'out'}",
                                 "masks.erode=1", "masks.brain_dilate=0", "confounds.n_acompcor=3",
                                 "summary.plots=false", "fir.voxel_chunk=500"])
    # pin everything the synthetic data depends on, so tests do not follow project settings.yml edits
    s["paths"]["rois"] = root / "rois"
    s["masks"]["roi_pattern"] = "{sub}/{sub}_space-T1w_res-1p25mm_roi-{roi}_mask.nii.gz"
    s["masks"]["roi_groups"] = {}     # synthetic ROI files (e.g. V1) instead of the atlas groups in settings.yml
    s["twostage"]["sources"] = ["glmsingle", "fir"]   # keep testing both two-stage HRF sources
    s["group"] = {**(s.get("group") or {}), "conditions_file": None}
    s["targets"] = [
        {"name": "brain_vox", "selection": "all_in_mask", "mask": "brain", "aggregation": "voxel"},
        {"name": "V1_before", "selection": "roi", "roi": "V1", "aggregation": "average_before"},
        {"name": "V1_after", "selection": "roi", "roi": "V1", "aggregation": "average_after"},
    ]
    return s
