# hrf_analysis

HRF calibration (1.6 s noise-pattern task). Two parallel estimation streams run on each session separately:

- **FIR deconvolution**: nideconv builds the FIR design; OLS fit with aCompCor + DCT drift as nuisance.
- **GLMsingle**: the eroded FreeSurfer WM+CSF mask replaces GLMsingle's noise pool.

Both run at the voxel level and the region level (averaging before or after fitting), and SLURM arrays run them on the cluster.

## Setup
```bash
pixi install          # or: just install
just test             # synthetic-data tests (≈10 s)
```
Edit `settings.yml` (at least `paths.derivatives` and `slurm.partition`), or override any key per call with
`--set key.sub=value`.

## Steps
| step | unit | output (`<derivatives>/hrf_analysis/…`) |
|---|---|---|
| `masks` | subject | `masks/`: eroded WM+CSF mask and brain mask on the BOLD grid (+ QC png) |
| `confounds` | session | `confounds/`: aCompCor components per run, task-correlation log (FIR stream only) |
| `fir` | session | `fir/`: FIR betas (4D, one volume per bin), R², LORO-cvR² maps; `average_before` region tables + epoch averages |
| `glmsingle` | session | `glmsingle/`: HRF index (1-based), R², mean/single-trial betas, noise pool; region table |
| `summarize` | subject | `summary/`: tidy timecourse + metrics tables (all targets × aggregations × streams × sessions), per-voxel metric maps; `figures/` |
| `group` | all subjects | `group/`: concatenated tables + reliability (between/within-subject SD, ICC(1) over sessions); `figures/group/`: per region target, group HRF curves, metrics per subject (dots = sessions), reliability, FIR vs GLMsingle agreement |
|  |  | with `group.conditions_file` (e.g. `randomization_CTS.csv`): sessions get a `dose` label; extra figures `*_hrf_by-dose.png`, `*_metrics_by-dose.png` (paired, vs placebo), dose-coloured stream agreement, `desc-conditions.tsv` (per-dose means, paired differences vs reference, uncorrected t-tests), and dose-adjusted ICC in `desc-reliability.tsv` |

```bash
just sessions                                   # what was found
just run masks --sub 19
just run fir --sub 19 --ses 01 --set confounds.orthogonalize=fir_design
just submit glmsingle --sub 19 20               # one SLURM array task per session
just pipeline                                   # masks → confounds → fir → (fir --skip-voxel ‖ glmsingle) → summarize → group
just pipeline --dry-run                         # write job scripts to <output>/logs/jobs without submitting
```

## Confounds (decisions)
- **WM+CSF mask**: ported from `prf_analysis/AOTprf/mriconvert_fsmask2fiducial.py`, with the same aseg labels. The mask is eroded in FreeSurfer space and resampled (nearest neighbour) onto the subject's BOLD grid. The default is a Python implementation (nibabel/scipy/nilearn), so jobs don't need FreeSurfer. `masks.method: freesurfer_cli` runs the original `mri_binarize`/`mri_convert` commands.
- **FIR**: aCompCor (`confounds.n_acompcor`, nipype `ACompCor` as in `prf_analysis/AOTprf/pRFprep.py`). The components enter the FIR design as per-run nuisance columns (`strategy: in_model`), or `preclean` regresses them out first. Intercept + DCT drift (`highpass_hz`) are always in the model.
- **Orthogonalization** of the components is optional: `none` (default) | `canonical` (prf_analysis: against the HRF-convolved regressor + intercept) | `fir_design` (against the full FIR basis). It is applied at fit time, so switching it doesn't require recomputing confounds.
- **GLMsingle** gets no aCompCor regressors. The WM+CSF mask is its GLMdenoise noise pool (see the `glmsingle_run.py` docstring for how, including a GLMsingle quirk: `brainexclude` is really an include mask, and plain arrays crash it). The saved noise pool is checked to equal the mask on every run. Set `glmsingle.noise_pool: default` for GLMsingle's own pool.

## Targets (voxel selection × aggregation)
Configured in `settings.yml → targets`. Selections: `all_in_mask`, `roi`, `roi_topk`, `threshold`, `intersect`. To add your own, write a function decorated with `@selector("name")` in `targets.py`.
- `voxel`: every voxel (from the voxelwise fits); metrics are written as NIfTI maps.
- `average_before`: the ROI-mean PSC time series is fitted. For GLMsingle it is appended as a pseudo-voxel, so it gets the same HRF-library / denoising / ridge treatment.
- `average_after`: voxelwise estimates are averaged in `summarize`.
- Fit-based selections (`metric: fir_cvr2 | fir_r2 | glmsingle_r2`) use the **other sessions** of the same subject by default (`metric_source`), so they don't double-dip. Such `average_before` targets need the voxelwise fits of the other sessions first, so rerun `just run fir --skip-voxel` once all sessions are done. External maps work too: give `metric` a NIfTI path pattern with `{sub}`/`{ses}`.
- ROI masks are found via `masks.roi_pattern` under `paths.rois`. ROIs not on the BOLD grid are resampled; missing ones are skipped with a warning.

## Data checks built in
- Design (160 rows) vs BOLD length: equal, or BOLD shorter by exactly `data.n_dummies` (the first rows are dropped); anything else is an error.
- Design runs without events are dropped. sub-05 ses-02 and sub-19 ses-02 have an empty third design run. If the BOLD count matches only the non-empty runs, they are paired in order, with a warning. Check that this pairing is right.
- All runs of a subject must share one grid (masks are made once per subject).

## Notes from the simulations (`tests/`)
- aCompCor in the model recovers the simulated HRF ~5× more accurately when structured WM/CSF noise leaks into cortex.
- Regressing drift out *before* modelling the task removed ~20 % of the response peak. That is why drift always stays in the FIR model.
- GLMsingle's library HRFs are sampled at the TR (peaks at 3.2/4.8/6.4 s), so its time-to-peak is coarse. Compare shapes with FIR in `summarize` (the library curves are evaluated at 0.1 s there).

`legacy/` holds the earlier one-off scripts for reference.

## Tasks: HRF and CTS
`--task` selects the task (default `data.task`). Each task's conditions and pulse timing, stimulus duration and
targets live under `tasks.<task>` in `settings.yml`. Outputs share folders but carry `task-<task>` in their names.

| stream | HRF | CTS |
|---|---|---|
| `fir` | 1 condition | 8 conditions incl. `dur_0` (null trials) |
| `glmsingle` | stimdur 1.6 s | stimdur 0.267 s, `dur_0` dropped; per-condition mean betas (`desc-condbetas`) |
| `glmsingle_joint` | — | GLMsingle on HRF + CTS runs together (`--task HRFCTS`, `joint.stimdur`, a compromise) |
| `twostage_glmsingle` / `twostage_fir` | — | per-voxel impulse HRF from the HRF task (GLMsingle library index / double gamma fitted to the FIR), then a fixed-HRF GLM of CTS with each condition's real pulses (incl. the double pulse of `isi_64`); gain per condition in % signal change per second of stimulation |

- **CTS voxel selection** (`hrf500_*` targets): top-500 cortical voxels by the HRF task's FIR cvR² *from the same
  session*, which is independent of the CTS data (`metric_task: HRF, metric_source: same_session`).
- **Order:** the CTS chain needs the HRF task's FIR and GLMsingle outputs, so run `pixi run hrf submit pipeline`
  (HRF) first, then `pixi run hrf submit pipeline --task CTS` (or `--after <HRF job id>`).
- **Figures for multi-condition tasks:** per subject and group, `*_conditions.png` (curves per condition and
  AUC/peak against condition, all streams) and `*_conditions_by-dose.png`; the single-condition figures show
  `group.focus_condition` (`dur_64` for CTS).
- **Precision of two-stage gains:** a pulse of duration *d* gives a regressor of area *d*, so the gain (response per
  second of stimulation) of the shortest pulses (17-33 ms) has the largest relative uncertainty. In simulations,
  gains came out within ~8 % of the truth for 67-800 ms pulses and within ~20 % for 17-33 ms. Pulses are put on the
  `twostage.dt` grid with fractional bin coverage, so their regressor area is exact even when shorter than dt.

## CTS robustness tools
- **Outcome measure** for duration curves and power-law fits: `group.duration_metric` (`peak` default, `auc`,
  `early` = mean over `summary.early_window_s`, the rising phase). All of `group.duration_metrics` are fitted
  (`group/…_desc-powerlaw.tsv`, column `measure`); the dose summary has a panel with the exponent per measure.
- **Fixed voxel set:** targets `hrf500fix_*` / `hrf500lvfix_*` pick the same voxels in every session
  (`metric_source: all_sessions`, `low_intensity_source: all_sessions`). Swap to anatomical ROIs once they exist.
- **HRF-task metrics in the CTS voxels:** stream `hrftask_fir` in the CTS summaries; the group figure
  `*_hrf_correlation.png` (table `desc-hrfchange.tsv`) relates each subject's change in exponent (dose − placebo)
  to the change in HRF time to peak / FWHM / undershoot / peak in the same voxels.
- **Simulation check:** `pixi run hrf simcheck --task CTS --sub 19` simulates identical neural compression in
  every session (`simcheck.n_true`), convolved with each session's own measured HRF or one common HRF, with the
  session's real residual noise (phase-randomised), and re-estimates n with FIR and both two-stage variants
  (`summary/sub-XX/…_desc-simcheck*.tsv`, `figures/sub-XX/…_simcheck.png`). Linear hemodynamics only: it bounds
  HRF-shape + noise effects, not non-linear vascular effects.
- **Voxelwise duration maps:** `pixi run hrf durationmaps --task CTS` (also in the CTS pipeline after `twostage`).
  Per session and on session-averaged amplitudes: power law (`ExpA`, `ExpN`, `ExpR2`), `IsiRatio`, log-Gaussian
  duration tuning (`GaussMu` preferred duration in ms, `GaussSigma`, `GaussAmp`, `GaussR2`), model comparison
  (`R2Gain`, `R2GainAdj`, `GaussDrop`) and `Tuned` / `Responsive` masks, in `<output>/durationmaps/`, with mosaics
  in `figures/sub-XX/…_durationmaps/`. Thresholds under `durationmaps` in `settings.yml`. On sub-19 the exponent
  maps reproduce across sessions (r ≈ 0.5–0.65); "tuned" voxels did not (overlap below chance), so treat tuning
  maps as exploratory until confirmed across sessions/subjects.
- **Per-participant difference mosaics:** `pixi run hrf durationfigs --task CTS` (also at the end of `group`):
  one figure per dose contrast x parameter (dExpN, dExpA, dIsiRatio) in `figures/group/durationmaps/`, one row
  per participant, `durationmaps.mosaic_slices` axial slices up to world z = `mosaic_z_max_mm` (35 mm), cropped
  to the occipital extent of each participant's data, shared colour scale.

## Flatmaps (pycortex)
`pixi run -e viz hrf flatmaps --sub 19` renders the main results on the subject's flatmap from the pycortex
database in `paths.pycortex` (default `<derivatives>/pycortex/db`), into `figures/sub-XX/sub-XX_flatmaps/`. pycortex
lives in its own pixi environment (`viz`); the global pycortex config is not changed. On first use the transform
`hrf_bold` (database surfaces, which are in scanner coordinates, to the BOLD grid) is saved into the database. Maps,
masks, thresholds and colour ranges are listed under `flatmaps.maps` in `settings.yml`. On SLURM:
`pixi run hrf submit flatmaps` (runs in the `viz` environment automatically).
