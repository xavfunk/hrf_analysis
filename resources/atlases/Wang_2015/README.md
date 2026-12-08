# Wang et al. (2015) retinotopic atlas, fsaverage

Maximum-probability labels (25 areas + background) on the fsaverage surface (163842 vertices per hemisphere).

- `{lh,rh}.wang2015_atlas.mgz`: per-vertex labels 0..25, copied unchanged from neuropythy
  (`neuropythy/lib/data/fsaverage/surf/{lh,rh}.wang15_mplbl.v1_0.mgz`,
  https://github.com/noahbenson/neuropythy), the ProbAtlas v4 maximum-probability map resampled to fsaverage.
- `{lh,rh}.wang2015_atlas.annot`: the same labels as FreeSurfer annotations, written by
  `aot_roi/scripts/convert_wang_mgz_to_annot.py`.

Label order (1..25): V1v V1d V2v V2d V3v V3d hV4 VO1 VO2 PHC1 PHC2 TO2 TO1 LO2 LO1 V3B V3A IPS0 IPS1 IPS2 IPS3
IPS4 IPS5 SPL1 FEF.

Citation: Wang L, Mruczek REB, Arcaro MJ, Kastner S (2015) Probabilistic maps of visual topography in human
cortex. Cerebral Cortex 25:3911-3931.
