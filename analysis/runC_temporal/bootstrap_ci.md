# Significance analysis

Cluster bootstrap, 4000 draws, resampling unit = **date**. Intervals are 95 % percentile intervals.

## mode=temporal

| method | tiles | Landsat RMSE [K] | Landsat bias [K] | ECOSTRESS RMSE [K] | MODIS RMSE [K] | grad r |
|---|---|---|---|---|---|---|
| modis_nearest | 3600 | 3.172 [2.631, 3.747] | -0.425 [-1.485, 0.622] | 3.662 [2.765, 4.472] | 0.000 [0.000, 0.000] | 0.017 [0.010, 0.023] |
| modis_smooth | 3600 | 3.152 [2.612, 3.725] | -0.427 [-1.487, 0.621] | 3.629 [2.734, 4.443] | 0.274 [0.249, 0.302] | 0.045 [0.035, 0.055] |
| rf_landsat | 3600 | 4.148 [3.498, 4.888] | 0.713 [-0.740, 2.286] | 5.240 [3.883, 6.704] | 3.830 [2.749, 5.115] | 0.404 [0.361, 0.441] |
| tsharp | 3600 | 3.233 [2.682, 3.803] | -0.591 [-1.657, 0.451] | 3.955 [3.054, 4.746] | 0.173 [0.145, 0.201] | 0.326 [0.281, 0.366] |
| rf | 3600 | 3.102 [2.623, 3.609] | -0.716 [-1.729, 0.249] | 3.379 [2.601, 4.116] | 0.944 [0.832, 1.064] | 0.257 [0.207, 0.304] |
| phyco_student:full | 3600 | 3.066 [2.516, 3.657] | -0.349 [-1.451, 0.750] | 3.670 [2.722, 4.512] | 0.569 [0.498, 0.651] | 0.469 [0.430, 0.505] |
| phyco_teacher:full | 3600 | 3.077 [2.534, 3.654] | -0.252 [-1.360, 0.865] | 3.713 [2.714, 4.615] | 0.703 [0.596, 0.835] | 0.322 [0.291, 0.352] |


## Paired differences (method - reference)

Negative means the method beats the reference. `significant` is true only when the 95 % interval excludes
zero; anything else is inside run-to-run noise and must not be described as an
improvement in the paper.

| experiment | method | metric | diff [K] | 95 % CI | significant |
|---|---|---|---|---|---|
| mode=temporal | modis_nearest | ls_rmse | +0.105 | [+0.000, +0.227] | **yes** |
| mode=temporal | modis_nearest | eco_rmse | -0.008 | [-0.258, +0.197] | no |
| mode=temporal | modis_nearest | modis_rmse | -0.569 | [-0.651, -0.498] | **yes** |
| mode=temporal | modis_nearest | ls_gradcorr | -0.452 | [-0.487, -0.414] | **yes** |
| mode=temporal | modis_smooth | ls_rmse | +0.086 | [-0.019, +0.206] | no |
| mode=temporal | modis_smooth | eco_rmse | -0.042 | [-0.288, +0.160] | no |
| mode=temporal | modis_smooth | modis_rmse | -0.295 | [-0.374, -0.228] | **yes** |
| mode=temporal | modis_smooth | ls_gradcorr | -0.424 | [-0.459, -0.386] | **yes** |
| mode=temporal | phyco_teacher:full | ls_rmse | +0.011 | [-0.063, +0.084] | no |
| mode=temporal | phyco_teacher:full | eco_rmse | +0.043 | [-0.060, +0.167] | no |
| mode=temporal | phyco_teacher:full | modis_rmse | +0.134 | [+0.089, +0.188] | **yes** |
| mode=temporal | phyco_teacher:full | ls_gradcorr | -0.147 | [-0.166, -0.128] | **yes** |
| mode=temporal | rf | ls_rmse | +0.036 | [-0.180, +0.215] | no |
| mode=temporal | rf | eco_rmse | -0.292 | [-0.495, -0.059] | **yes** |
| mode=temporal | rf | modis_rmse | +0.375 | [+0.256, +0.492] | **yes** |
| mode=temporal | rf | ls_gradcorr | -0.212 | [-0.240, -0.183] | **yes** |
| mode=temporal | rf_landsat | ls_rmse | +1.082 | [+0.498, +1.772] | **yes** |
| mode=temporal | rf_landsat | eco_rmse | +1.570 | [+0.118, +3.331] | **yes** |
| mode=temporal | rf_landsat | modis_rmse | +3.261 | [+2.201, +4.496] | **yes** |
| mode=temporal | rf_landsat | ls_gradcorr | -0.065 | [-0.096, -0.040] | **yes** |
| mode=temporal | tsharp | ls_rmse | +0.167 | [+0.021, +0.319] | **yes** |
| mode=temporal | tsharp | eco_rmse | +0.284 | [-0.031, +0.577] | no |
| mode=temporal | tsharp | modis_rmse | -0.396 | [-0.489, -0.316] | **yes** |
| mode=temporal | tsharp | ls_gradcorr | -0.143 | [-0.171, -0.117] | **yes** |
