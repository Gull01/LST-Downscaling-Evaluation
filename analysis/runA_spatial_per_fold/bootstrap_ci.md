# Significance analysis

Cluster bootstrap, 4000 draws, resampling unit = **date**. Intervals are 95 % percentile intervals.

## mode=spatial fold=0

| method | tiles | Landsat RMSE [K] | Landsat bias [K] | ECOSTRESS RMSE [K] | MODIS RMSE [K] | grad r |
|---|---|---|---|---|---|---|
| modis_nearest | 1200 | 3.160 [2.631, 3.690] | -0.571 [-1.583, 0.458] | 3.521 [2.685, 4.284] | 0.000 [0.000, 0.000] | 0.020 [0.010, 0.030] |
| modis_smooth | 1200 | 3.141 [2.611, 3.672] | -0.569 [-1.582, 0.461] | 3.483 [2.646, 4.242] | 0.299 [0.273, 0.326] | 0.051 [0.034, 0.067] |
| rf_landsat | 1200 | 2.249 [1.824, 2.763] | -0.174 [-0.769, 0.242] | 4.109 [2.860, 5.384] | 2.530 [2.089, 2.994] | 0.409 [0.374, 0.437] |
| tsharp | 1200 | 3.263 [2.713, 3.793] | -0.789 [-1.798, 0.231] | 3.907 [3.039, 4.680] | 0.228 [0.188, 0.269] | 0.323 [0.276, 0.366] |
| rf | 1200 | 3.149 [2.668, 3.635] | -0.635 [-1.611, 0.363] | 3.367 [2.621, 4.094] | 0.966 [0.835, 1.115] | 0.254 [0.204, 0.304] |
| phyco_student:full | 1200 | 2.977 [2.450, 3.513] | -0.505 [-1.488, 0.510] | 3.453 [2.629, 4.219] | 0.420 [0.390, 0.457] | 0.414 [0.365, 0.458] |
| phyco_teacher:full | 1200 | 2.972 [2.449, 3.500] | -0.491 [-1.467, 0.521] | 3.458 [2.632, 4.238] | 0.445 [0.414, 0.483] | 0.214 [0.178, 0.245] |

## mode=spatial fold=1

| method | tiles | Landsat RMSE [K] | Landsat bias [K] | ECOSTRESS RMSE [K] | MODIS RMSE [K] | grad r |
|---|---|---|---|---|---|---|
| modis_nearest | 1200 | 3.262 [2.611, 3.990] | -0.416 [-1.590, 0.664] | 3.798 [2.730, 4.821] | 0.000 [0.000, 0.000] | 0.006 [-0.001, 0.012] |
| modis_smooth | 1200 | 3.241 [2.590, 3.970] | -0.420 [-1.595, 0.658] | 3.770 [2.703, 4.793] | 0.241 [0.219, 0.266] | 0.035 [0.022, 0.049] |
| rf_landsat | 1200 | 2.193 [1.663, 2.778] | -0.158 [-0.563, 0.206] | 4.364 [3.192, 5.694] | 2.546 [2.149, 2.964] | 0.382 [0.339, 0.420] |
| tsharp | 1200 | 3.280 [2.631, 4.004] | -0.547 [-1.713, 0.531] | 3.989 [2.937, 4.975] | 0.136 [0.114, 0.158] | 0.308 [0.256, 0.353] |
| rf | 1200 | 3.135 [2.584, 3.725] | -0.960 [-2.012, -0.011] | 3.426 [2.556, 4.289] | 0.983 [0.841, 1.136] | 0.250 [0.194, 0.300] |
| phyco_student:full | 1200 | 3.081 [2.405, 3.826] | -0.378 [-1.519, 0.684] | 3.758 [2.638, 4.847] | 0.428 [0.404, 0.457] | 0.466 [0.416, 0.511] |
| phyco_teacher:full | 1200 | 3.061 [2.398, 3.799] | -0.334 [-1.456, 0.712] | 3.776 [2.641, 4.876] | 0.473 [0.443, 0.507] | 0.345 [0.305, 0.382] |

## mode=spatial fold=2

| method | tiles | Landsat RMSE [K] | Landsat bias [K] | ECOSTRESS RMSE [K] | MODIS RMSE [K] | grad r |
|---|---|---|---|---|---|---|
| modis_nearest | 1200 | 3.114 [2.527, 3.698] | -0.309 [-1.416, 0.847] | 3.608 [2.744, 4.404] | 0.000 [0.000, 0.000] | 0.043 [0.032, 0.053] |
| modis_smooth | 1200 | 3.097 [2.510, 3.679] | -0.310 [-1.417, 0.847] | 3.577 [2.713, 4.374] | 0.272 [0.248, 0.299] | 0.058 [0.039, 0.075] |
| rf_landsat | 1200 | 1.958 [1.659, 2.313] | 0.116 [-0.148, 0.368] | 5.020 [3.688, 6.203] | 3.078 [2.502, 3.709] | 0.406 [0.370, 0.440] |
| tsharp | 1200 | 3.201 [2.618, 3.770] | -0.470 [-1.573, 0.682] | 3.921 [3.011, 4.782] | 0.160 [0.134, 0.188] | 0.331 [0.281, 0.373] |
| rf | 1200 | 3.125 [2.590, 3.623] | -0.604 [-1.700, 0.510] | 3.381 [2.643, 4.098] | 0.890 [0.781, 1.007] | 0.282 [0.229, 0.333] |
| phyco_student:full | 1200 | 2.772 [2.235, 3.314] | -0.083 [-1.086, 0.992] | 3.509 [2.688, 4.261] | 0.758 [0.693, 0.824] | 0.449 [0.395, 0.496] |
| phyco_teacher:full | 1200 | 2.748 [2.222, 3.280] | -0.019 [-1.003, 1.045] | 3.504 [2.693, 4.248] | 0.854 [0.792, 0.919] | 0.329 [0.290, 0.363] |


## Paired differences (method - reference)

Negative means the method beats the reference. `significant` is true only when the 95 % interval excludes
zero; anything else is inside run-to-run noise and must not be described as an
improvement in the paper.

| experiment | method | metric | diff [K] | 95 % CI | significant |
|---|---|---|---|---|---|
| mode=spatial fold=0 | modis_nearest | ls_rmse | +0.184 | [+0.147, +0.222] | **yes** |
| mode=spatial fold=0 | modis_nearest | eco_rmse | +0.068 | [-0.005, +0.131] | no |
| mode=spatial fold=0 | modis_nearest | modis_rmse | -0.420 | [-0.457, -0.390] | **yes** |
| mode=spatial fold=0 | modis_nearest | ls_gradcorr | -0.394 | [-0.439, -0.343] | **yes** |
| mode=spatial fold=0 | modis_smooth | ls_rmse | +0.164 | [+0.127, +0.202] | **yes** |
| mode=spatial fold=0 | modis_smooth | eco_rmse | +0.030 | [-0.041, +0.092] | no |
| mode=spatial fold=0 | modis_smooth | modis_rmse | -0.121 | [-0.142, -0.103] | **yes** |
| mode=spatial fold=0 | modis_smooth | ls_gradcorr | -0.363 | [-0.406, -0.317] | **yes** |
| mode=spatial fold=0 | phyco_teacher:full | ls_rmse | -0.005 | [-0.017, +0.008] | no |
| mode=spatial fold=0 | phyco_teacher:full | eco_rmse | +0.004 | [-0.020, +0.030] | no |
| mode=spatial fold=0 | phyco_teacher:full | modis_rmse | +0.025 | [+0.020, +0.029] | **yes** |
| mode=spatial fold=0 | phyco_teacher:full | ls_gradcorr | -0.200 | [-0.220, -0.178] | **yes** |
| mode=spatial fold=0 | rf | ls_rmse | +0.173 | [+0.038, +0.322] | **yes** |
| mode=spatial fold=0 | rf | eco_rmse | -0.086 | [-0.326, +0.118] | no |
| mode=spatial fold=0 | rf | modis_rmse | +0.546 | [+0.434, +0.669] | **yes** |
| mode=spatial fold=0 | rf | ls_gradcorr | -0.160 | [-0.189, -0.128] | **yes** |
| mode=spatial fold=0 | rf_landsat | ls_rmse | -0.728 | [-1.339, -0.172] | **yes** |
| mode=spatial fold=0 | rf_landsat | eco_rmse | +0.656 | [-0.474, +1.791] | no |
| mode=spatial fold=0 | rf_landsat | modis_rmse | +2.110 | [+1.678, +2.571] | **yes** |
| mode=spatial fold=0 | rf_landsat | ls_gradcorr | -0.005 | [-0.036, +0.025] | no |
| mode=spatial fold=0 | tsharp | ls_rmse | +0.286 | [+0.189, +0.377] | **yes** |
| mode=spatial fold=0 | tsharp | eco_rmse | +0.453 | [+0.224, +0.732] | **yes** |
| mode=spatial fold=0 | tsharp | modis_rmse | -0.192 | [-0.235, -0.150] | **yes** |
| mode=spatial fold=0 | tsharp | ls_gradcorr | -0.091 | [-0.119, -0.061] | **yes** |
| mode=spatial fold=1 | modis_nearest | ls_rmse | +0.181 | [+0.116, +0.244] | **yes** |
| mode=spatial fold=1 | modis_nearest | eco_rmse | +0.040 | [-0.084, +0.158] | no |
| mode=spatial fold=1 | modis_nearest | modis_rmse | -0.428 | [-0.457, -0.404] | **yes** |
| mode=spatial fold=1 | modis_nearest | ls_gradcorr | -0.460 | [-0.505, -0.410] | **yes** |
| mode=spatial fold=1 | modis_smooth | ls_rmse | +0.160 | [+0.095, +0.222] | **yes** |
| mode=spatial fold=1 | modis_smooth | eco_rmse | +0.012 | [-0.112, +0.132] | no |
| mode=spatial fold=1 | modis_smooth | modis_rmse | -0.188 | [-0.211, -0.167] | **yes** |
| mode=spatial fold=1 | modis_smooth | ls_gradcorr | -0.431 | [-0.480, -0.379] | **yes** |
| mode=spatial fold=1 | phyco_teacher:full | ls_rmse | -0.019 | [-0.041, -0.001] | **yes** |
| mode=spatial fold=1 | phyco_teacher:full | eco_rmse | +0.018 | [-0.010, +0.045] | no |
| mode=spatial fold=1 | phyco_teacher:full | modis_rmse | +0.045 | [+0.034, +0.056] | **yes** |
| mode=spatial fold=1 | phyco_teacher:full | ls_gradcorr | -0.121 | [-0.137, -0.104] | **yes** |
| mode=spatial fold=1 | rf | ls_rmse | +0.055 | [-0.252, +0.322] | no |
| mode=spatial fold=1 | rf | eco_rmse | -0.332 | [-0.632, +0.008] | no |
| mode=spatial fold=1 | rf | modis_rmse | +0.555 | [+0.419, +0.694] | **yes** |
| mode=spatial fold=1 | rf | ls_gradcorr | -0.217 | [-0.250, -0.185] | **yes** |
| mode=spatial fold=1 | rf_landsat | ls_rmse | -0.888 | [-1.568, -0.276] | **yes** |
| mode=spatial fold=1 | rf_landsat | eco_rmse | +0.606 | [-0.322, +1.450] | no |
| mode=spatial fold=1 | rf_landsat | modis_rmse | +2.117 | [+1.722, +2.526] | **yes** |
| mode=spatial fold=1 | rf_landsat | ls_gradcorr | -0.084 | [-0.120, -0.054] | **yes** |
| mode=spatial fold=1 | tsharp | ls_rmse | +0.199 | [+0.108, +0.296] | **yes** |
| mode=spatial fold=1 | tsharp | eco_rmse | +0.231 | [+0.020, +0.481] | **yes** |
| mode=spatial fold=1 | tsharp | modis_rmse | -0.292 | [-0.327, -0.262] | **yes** |
| mode=spatial fold=1 | tsharp | ls_gradcorr | -0.159 | [-0.178, -0.139] | **yes** |
| mode=spatial fold=2 | modis_nearest | ls_rmse | +0.342 | [+0.220, +0.462] | **yes** |
| mode=spatial fold=2 | modis_nearest | eco_rmse | +0.099 | [-0.128, +0.312] | no |
| mode=spatial fold=2 | modis_nearest | modis_rmse | -0.758 | [-0.824, -0.693] | **yes** |
| mode=spatial fold=2 | modis_nearest | ls_gradcorr | -0.406 | [-0.452, -0.354] | **yes** |
| mode=spatial fold=2 | modis_smooth | ls_rmse | +0.325 | [+0.205, +0.444] | **yes** |
| mode=spatial fold=2 | modis_smooth | eco_rmse | +0.068 | [-0.161, +0.281] | no |
| mode=spatial fold=2 | modis_smooth | modis_rmse | -0.486 | [-0.557, -0.416] | **yes** |
| mode=spatial fold=2 | modis_smooth | ls_gradcorr | -0.390 | [-0.437, -0.338] | **yes** |
| mode=spatial fold=2 | phyco_teacher:full | ls_rmse | -0.024 | [-0.048, +0.003] | no |
| mode=spatial fold=2 | phyco_teacher:full | eco_rmse | -0.005 | [-0.029, +0.019] | no |
| mode=spatial fold=2 | phyco_teacher:full | modis_rmse | +0.096 | [+0.087, +0.106] | **yes** |
| mode=spatial fold=2 | phyco_teacher:full | ls_gradcorr | -0.120 | [-0.139, -0.099] | **yes** |
| mode=spatial fold=2 | rf | ls_rmse | +0.353 | [+0.157, +0.557] | **yes** |
| mode=spatial fold=2 | rf | eco_rmse | -0.128 | [-0.300, +0.116] | no |
| mode=spatial fold=2 | rf | modis_rmse | +0.132 | [+0.002, +0.263] | **yes** |
| mode=spatial fold=2 | rf | ls_gradcorr | -0.167 | [-0.212, -0.126] | **yes** |
| mode=spatial fold=2 | rf_landsat | ls_rmse | -0.814 | [-1.454, -0.262] | **yes** |
| mode=spatial fold=2 | rf_landsat | eco_rmse | +1.511 | [+0.146, +2.813] | **yes** |
| mode=spatial fold=2 | rf_landsat | modis_rmse | +2.320 | [+1.776, +2.913] | **yes** |
| mode=spatial fold=2 | rf_landsat | ls_gradcorr | -0.043 | [-0.072, -0.012] | **yes** |
| mode=spatial fold=2 | tsharp | ls_rmse | +0.429 | [+0.256, +0.592] | **yes** |
| mode=spatial fold=2 | tsharp | eco_rmse | +0.412 | [+0.127, +0.699] | **yes** |
| mode=spatial fold=2 | tsharp | modis_rmse | -0.598 | [-0.680, -0.517] | **yes** |
| mode=spatial fold=2 | tsharp | ls_gradcorr | -0.117 | [-0.145, -0.087] | **yes** |
