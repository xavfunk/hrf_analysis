"""aCompCor (FIR stream) and drift regressors.

aCompCor follows prf_analysis/AOTprf/pRFprep.py::run_acompcor (nipype ``ACompCor`` inside the WM+CSF mask,
logging the largest correlation between a component and the task). Differences: pre-filtering is a DCT
high-pass inside nipype (the SG window of 301 TRs from prf_analysis is longer than an HRF run), and the raw
components are saved. Orthogonalization is not baked in. It is applied at fit time
(``confounds.orthogonalize``) so it can be switched without recomputing.
"""

from __future__ import annotations

import json
import logging
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from . import io
from .config import out_dir, ses_label, sub_label

log = logging.getLogger(__name__)


def confounds_path(settings: dict, sub, ses, run: int) -> Path:
    d = out_dir(settings, "confounds", sub, ses, create=False)
    s, se = sub_label(sub, settings), ses_label(ses)
    return d / f"{s}_{se}_task-{settings['data']['task']}_run-{run:02d}_desc-confounds_timeseries.tsv"


def dct_basis(n_vols: int, tr: float, highpass_hz: float) -> np.ndarray:
    """Cosine drift regressors (no constant) for one run, shape (n_vols, k); k may be 0."""
    from nilearn.glm.first_level.design_matrix import create_cosine_drift

    frame_times = np.arange(n_vols) * tr
    drift = create_cosine_drift(highpass_hz, frame_times)
    return drift[:, :-1]  # last column is the constant


def canonical_regressor(dm: np.ndarray, tr: float) -> np.ndarray:
    """Task regressor convolved with the SPM canonical HRF (sampled at TR), summed over conditions."""
    from nilearn.glm.first_level.hemodynamic_models import spm_hrf

    hrf = spm_hrf(tr, oversampling=1)
    stim = dm.sum(1)
    return np.convolve(stim, hrf)[: len(stim)]


def run_acompcor(bold: Path, mask: Path, n_components: int, tr: float, highpass_hz: float) -> pd.DataFrame:
    from nipype.algorithms.confounds import ACompCor

    with tempfile.TemporaryDirectory() as tmp:
        ac = ACompCor()
        ac.inputs.realigned_file = str(bold)
        ac.inputs.mask_files = [str(mask)]
        ac.inputs.num_components = n_components
        ac.inputs.pre_filter = "cosine"
        ac.inputs.high_pass_cutoff = 1.0 / highpass_hz
        ac.inputs.repetition_time = tr
        ac.inputs.header_prefix = "acompcor_"
        ac.inputs.components_file = str(Path(tmp) / "components.tsv")
        res = ac.run(cwd=tmp)
        comps = pd.read_csv(res.outputs.components_file, sep="\t")
    comps.columns = [f"acompcor_{i:02d}" for i in range(comps.shape[1])]
    if comps.shape[1] < n_components:
        log.warning("%s: only %d aCompCor components available", bold.name, comps.shape[1])
    return comps


def make_confounds(settings: dict, sub, ses, overwrite: bool = False) -> list[Path]:
    from .masks import mask_paths

    sess = io.load_session(settings, sub, ses)
    c, tr = settings["confounds"], settings["data"]["tr"]
    mask = mask_paths(settings, sub)["wmcsf"]
    if not mask.exists():
        raise FileNotFoundError(f"{mask} missing; run the masks step first")
    written, report = [], {}
    for path, run, dm in zip(sess.bold_paths, sess.runs, sess.designs):
        out = confounds_path(settings, sub, ses, run)
        if out.exists() and not overwrite:
            written.append(out)
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        comps = run_acompcor(path, mask, c["n_acompcor"], tr, c["highpass_hz"])
        if len(comps) != dm.shape[0]:
            raise ValueError(f"{path.name}: {len(comps)} confound rows vs {dm.shape[0]} design rows")
        comps.to_csv(out, sep="\t", index=False, float_format="%.6g")
        reg = canonical_regressor(dm, tr)
        corr = [float(np.corrcoef(comps[col], reg)[0, 1]) for col in comps]
        i = int(np.nanargmax(np.abs(corr)))
        log.info("%s run-%02d: max |corr| aCompCor vs canonical task regressor = %.3f (%s)",
                 sub, run, abs(corr[i]), comps.columns[i])
        report[f"run-{run:02d}"] = dict(zip(comps.columns, corr))
        written.append(out)
    if report:
        rep = out_dir(settings, "confounds", sub, ses) / "acompcor_task_correlation.json"
        rep.write_text(json.dumps(report, indent=2))
    return written


def load_confounds(settings: dict, sub, ses, run: int) -> np.ndarray:
    p = confounds_path(settings, sub, ses, run)
    if not p.exists():
        raise FileNotFoundError(f"{p} missing; run the confounds step first")
    return pd.read_csv(p, sep="\t").to_numpy(dtype=float)


def orthogonalize(conf: np.ndarray, basis: np.ndarray | None) -> np.ndarray:
    """Remove from each confound column what is explained by ``basis`` (+ intercept)."""
    if basis is None or conf.size == 0:
        return conf
    B = np.column_stack([basis, np.ones(len(conf))])
    beta, *_ = np.linalg.lstsq(B, conf, rcond=None)
    return conf - B @ beta
