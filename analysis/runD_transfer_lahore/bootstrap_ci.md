# Significance analysis

Cluster bootstrap, 4000 draws, resampling unit = **date**. Intervals are 95 % percentile intervals.

## 

| method | tiles | Landsat RMSE [K] | Landsat bias [K] | ECOSTRESS RMSE [K] | MODIS RMSE [K] | grad r |
|---|---|---|---|---|---|---|
| phyco_student | 1500 | 3.665 [2.322, 4.885] | 0.043 [-2.518, 2.772] | 4.688 [3.803, 5.493] | 0.411 [0.377, 0.446] | 0.406 [0.297, 0.554] |
| phyco_teacher | 1500 | 3.671 [2.315, 4.892] | 0.052 [-2.520, 2.771] | 4.685 [3.801, 5.490] | 0.431 [0.398, 0.465] | 0.258 [0.179, 0.360] |
| modis_nearest | 1500 | 3.719 [2.401, 4.945] | 0.033 [-2.529, 2.755] | 4.727 [3.836, 5.544] | 0.000 [0.000, 0.000] | 0.057 [0.035, 0.079] |
| modis_smooth | 1500 | 3.699 [2.380, 4.923] | 0.030 [-2.530, 2.751] | 4.701 [3.809, 5.518] | 0.289 [0.261, 0.319] | 0.128 [0.095, 0.165] |
| tsharp | 1500 | 3.602 [2.254, 4.809] | -0.046 [-2.576, 2.619] | 4.713 [3.850, 5.519] | 0.124 [0.099, 0.150] | 0.359 [0.217, 0.504] |
| rf | 1500 | 3.725 [2.340, 5.010] | -0.189 [-2.844, 2.480] | 4.582 [3.718, 5.362] | 0.769 [0.700, 0.837] | 0.299 [0.241, 0.342] |


## Paired differences (method - reference)

Negative means the method beats the reference. `significant` is true only when the 95 % interval excludes
zero; anything else is inside run-to-run noise and must not be described as an
improvement in the paper.

| experiment | method | metric | diff [K] | 95 % CI | significant |
|---|---|---|---|---|---|
|  | modis_nearest | ls_rmse | +0.054 | [-0.002, +0.148] | no |
|  | modis_nearest | eco_rmse | +0.039 | [-0.016, +0.097] | no |
|  | modis_nearest | modis_rmse | -0.411 | [-0.446, -0.377] | **yes** |
|  | modis_nearest | ls_gradcorr | -0.349 | [-0.503, -0.250] | **yes** |
|  | modis_smooth | ls_rmse | +0.034 | [-0.017, +0.126] | no |
|  | modis_smooth | eco_rmse | +0.012 | [-0.041, +0.068] | no |
|  | modis_smooth | modis_rmse | -0.122 | [-0.135, -0.109] | **yes** |
|  | modis_smooth | ls_gradcorr | -0.278 | [-0.422, -0.188] | **yes** |
|  | phyco_teacher | ls_rmse | +0.006 | [-0.014, +0.019] | no |
|  | phyco_teacher | eco_rmse | -0.003 | [-0.012, +0.006] | no |
|  | phyco_teacher | modis_rmse | +0.020 | [+0.013, +0.027] | **yes** |
|  | phyco_teacher | ls_gradcorr | -0.148 | [-0.194, -0.115] | **yes** |
|  | rf | ls_rmse | +0.060 | [-0.254, +0.367] | no |
|  | rf | eco_rmse | -0.107 | [-0.236, +0.023] | no |
|  | rf | modis_rmse | +0.358 | [+0.307, +0.408] | **yes** |
|  | rf | ls_gradcorr | -0.107 | [-0.230, -0.017] | **yes** |
|  | tsharp | ls_rmse | -0.063 | [-0.147, +0.015] | no |
|  | tsharp | eco_rmse | +0.025 | [-0.047, +0.105] | no |
|  | tsharp | modis_rmse | -0.287 | [-0.317, -0.257] | **yes** |
|  | tsharp | ls_gradcorr | -0.048 | [-0.144, +0.055] | no |
