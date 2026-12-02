# Significance analysis

Cluster bootstrap, 4000 draws, resampling unit = **date**. Intervals are 95 % percentile intervals.

## mode=spatial

| method | tiles | Landsat RMSE [K] | Landsat bias [K] | ECOSTRESS RMSE [K] | MODIS RMSE [K] | grad r |
|---|---|---|---|---|---|---|
| modis_nearest | 3600 | 3.186 [2.618, 3.778] | -0.430 [-1.541, 0.664] | 3.642 [2.770, 4.447] | 0.000 [0.000, 0.000] | 0.022 [0.015, 0.028] |
| modis_smooth | 3600 | 3.166 [2.600, 3.756] | -0.431 [-1.542, 0.662] | 3.610 [2.739, 4.412] | 0.270 [0.247, 0.297] | 0.047 [0.035, 0.059] |
| rf_landsat | 3600 | 2.141 [1.749, 2.591] | -0.078 [-0.388, 0.169] | 4.524 [3.347, 5.724] | 2.718 [2.273, 3.186] | 0.398 [0.363, 0.428] |
| tsharp | 3600 | 3.250 [2.668, 3.835] | -0.597 [-1.700, 0.491] | 3.938 [3.042, 4.744] | 0.175 [0.146, 0.204] | 0.320 [0.273, 0.361] |
| rf | 3600 | 3.136 [2.628, 3.645] | -0.751 [-1.781, 0.265] | 3.391 [2.645, 4.120] | 0.946 [0.826, 1.078] | 0.261 [0.209, 0.310] |
| phyco_student:full | 3600 | 2.956 [2.406, 3.539] | -0.325 [-1.377, 0.724] | 3.574 [2.692, 4.405] | 0.536 [0.502, 0.572] | 0.444 [0.397, 0.486] |
| phyco_teacher:full | 3600 | 2.940 [2.400, 3.517] | -0.284 [-1.322, 0.759] | 3.579 [2.690, 4.412] | 0.591 [0.557, 0.629] | 0.298 [0.264, 0.329] |


## Paired differences (method - reference)

Negative means the method beats the reference. `significant` is true only when the 95 % interval excludes
zero; anything else is inside run-to-run noise and must not be described as an
improvement in the paper.

| experiment | method | metric | diff [K] | 95 % CI | significant |
|---|---|---|---|---|---|
| mode=spatial | modis_nearest | ls_rmse | +0.230 | [+0.166, +0.295] | **yes** |
| mode=spatial | modis_nearest | eco_rmse | +0.069 | [-0.065, +0.189] | no |
| mode=spatial | modis_nearest | modis_rmse | -0.536 | [-0.572, -0.502] | **yes** |
| mode=spatial | modis_nearest | ls_gradcorr | -0.422 | [-0.464, -0.376] | **yes** |
| mode=spatial | modis_smooth | ls_rmse | +0.210 | [+0.147, +0.276] | **yes** |
| mode=spatial | modis_smooth | eco_rmse | +0.037 | [-0.096, +0.158] | no |
| mode=spatial | modis_smooth | modis_rmse | -0.265 | [-0.300, -0.231] | **yes** |
| mode=spatial | modis_smooth | ls_gradcorr | -0.397 | [-0.438, -0.353] | **yes** |
| mode=spatial | phyco_teacher:full | ls_rmse | -0.016 | [-0.034, +0.001] | no |
| mode=spatial | phyco_teacher:full | eco_rmse | +0.006 | [-0.017, +0.029] | no |
| mode=spatial | phyco_teacher:full | modis_rmse | +0.055 | [+0.049, +0.063] | **yes** |
| mode=spatial | phyco_teacher:full | ls_gradcorr | -0.146 | [-0.162, -0.129] | **yes** |
| mode=spatial | rf | ls_rmse | +0.180 | [-0.014, +0.346] | no |
| mode=spatial | rf | eco_rmse | -0.182 | [-0.386, +0.053] | no |
| mode=spatial | rf | modis_rmse | +0.411 | [+0.292, +0.532] | **yes** |
| mode=spatial | rf | ls_gradcorr | -0.183 | [-0.212, -0.154] | **yes** |
| mode=spatial | rf_landsat | ls_rmse | -0.815 | [-1.444, -0.262] | **yes** |
| mode=spatial | rf_landsat | eco_rmse | +0.950 | [-0.139, +2.007] | no |
| mode=spatial | rf_landsat | modis_rmse | +2.182 | [+1.750, +2.635] | **yes** |
| mode=spatial | rf_landsat | ls_gradcorr | -0.046 | [-0.071, -0.022] | **yes** |
| mode=spatial | tsharp | ls_rmse | +0.294 | [+0.188, +0.402] | **yes** |
| mode=spatial | tsharp | eco_rmse | +0.365 | [+0.136, +0.626] | **yes** |
| mode=spatial | tsharp | modis_rmse | -0.361 | [-0.410, -0.313] | **yes** |
| mode=spatial | tsharp | ls_gradcorr | -0.124 | [-0.144, -0.104] | **yes** |
