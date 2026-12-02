# Significance analysis

Cluster bootstrap, 4000 draws, resampling unit = **date**. Intervals are 95 % percentile intervals.

## mode=spatial

| method | tiles | Landsat RMSE [K] | Landsat bias [K] | ECOSTRESS RMSE [K] | MODIS RMSE [K] | grad r |
|---|---|---|---|---|---|---|
| phyco_student:full | 1200 | 2.977 [2.450, 3.513] | -0.502 [-1.485, 0.515] | 3.452 [2.629, 4.218] | 0.419 [0.389, 0.456] | 0.419 [0.370, 0.463] |
| phyco_teacher:full | 1200 | 2.972 [2.449, 3.500] | -0.491 [-1.467, 0.521] | 3.458 [2.632, 4.238] | 0.445 [0.414, 0.483] | 0.214 [0.178, 0.245] |
| phyco_student:no_bridge | 1200 | 3.151 [2.619, 3.690] | -0.572 [-1.585, 0.451] | 3.476 [2.658, 4.234] | 0.371 [0.336, 0.412] | 0.041 [0.021, 0.060] |
| phyco_student:no_harmonise | 1200 | 3.915 [3.063, 4.728] | -2.310 [-3.443, -1.122] | 3.103 [2.288, 3.888] | 2.296 [1.936, 2.697] | 0.435 [0.378, 0.490] |
| phyco_teacher:no_harmonise | 1200 | 3.761 [2.988, 4.537] | -1.963 [-3.076, -0.770] | 3.138 [2.343, 3.889] | 2.398 [1.999, 2.836] | 0.282 [0.243, 0.319] |
| phyco_student:no_pde | 1200 | 2.968 [2.441, 3.506] | -0.509 [-1.490, 0.504] | 3.463 [2.631, 4.242] | 0.427 [0.397, 0.464] | 0.386 [0.336, 0.431] |
| phyco_teacher:no_pde | 1200 | 2.970 [2.447, 3.499] | -0.499 [-1.475, 0.513] | 3.461 [2.633, 4.242] | 0.444 [0.413, 0.482] | 0.214 [0.179, 0.246] |
| phyco_student:no_sar | 1200 | 2.999 [2.475, 3.536] | -0.462 [-1.449, 0.554] | 3.483 [2.644, 4.265] | 0.415 [0.384, 0.454] | 0.384 [0.331, 0.434] |
| phyco_teacher:no_sar | 1200 | 2.984 [2.458, 3.515] | -0.454 [-1.436, 0.562] | 3.490 [2.635, 4.283] | 0.437 [0.404, 0.477] | 0.265 [0.229, 0.297] |
| phyco_student:no_con | 1200 | 2.928 [2.414, 3.452] | -0.564 [-1.535, 0.439] | 3.405 [2.597, 4.159] | 0.464 [0.433, 0.502] | 0.449 [0.401, 0.494] |
| phyco_teacher:no_con | 1200 | 2.914 [2.406, 3.430] | -0.561 [-1.519, 0.435] | 3.407 [2.591, 4.172] | 0.482 [0.446, 0.522] | 0.286 [0.248, 0.321] |
| phyco_student:no_cons | 1200 | 2.975 [2.447, 3.516] | -0.553 [-1.532, 0.463] | 3.456 [2.637, 4.223] | 0.423 [0.393, 0.460] | 0.424 [0.376, 0.468] |
| phyco_teacher:no_cons | 1200 | 2.971 [2.450, 3.503] | -0.541 [-1.516, 0.473] | 3.453 [2.629, 4.228] | 0.449 [0.417, 0.486] | 0.218 [0.183, 0.249] |
| phyco_student:laplace | 1200 | 3.012 [2.484, 3.552] | -0.515 [-1.505, 0.501] | 3.454 [2.634, 4.220] | 0.394 [0.364, 0.432] | 0.393 [0.349, 0.433] |
| phyco_teacher:laplace | 1200 | 3.000 [2.476, 3.533] | -0.513 [-1.495, 0.499] | 3.460 [2.633, 4.232] | 0.422 [0.391, 0.460] | 0.196 [0.162, 0.225] |
| phyco_student:direct | 1200 | 3.152 [2.619, 3.690] | -0.575 [-1.587, 0.449] | 3.476 [2.658, 4.235] | 0.371 [0.336, 0.412] | 0.041 [0.022, 0.060] |


## Paired differences (method - reference)

Negative means the method beats the reference. `significant` is true only when the 95 % interval excludes
zero; anything else is inside run-to-run noise and must not be described as an
improvement in the paper.

| experiment | method | metric | diff [K] | 95 % CI | significant |
|---|---|---|---|---|---|
| mode=spatial | phyco_student:direct | ls_rmse | +0.175 | [+0.144, +0.206] | **yes** |
| mode=spatial | phyco_student:direct | eco_rmse | +0.024 | [-0.043, +0.089] | no |
| mode=spatial | phyco_student:direct | modis_rmse | -0.048 | [-0.063, -0.033] | **yes** |
| mode=spatial | phyco_student:direct | ls_gradcorr | -0.378 | [-0.418, -0.335] | **yes** |
| mode=spatial | phyco_student:laplace | ls_rmse | +0.035 | [+0.027, +0.043] | **yes** |
| mode=spatial | phyco_student:laplace | eco_rmse | +0.002 | [-0.017, +0.019] | no |
| mode=spatial | phyco_student:laplace | modis_rmse | -0.025 | [-0.029, -0.021] | **yes** |
| mode=spatial | phyco_student:laplace | ls_gradcorr | -0.025 | [-0.031, -0.020] | **yes** |
| mode=spatial | phyco_student:no_bridge | ls_rmse | +0.174 | [+0.144, +0.205] | **yes** |
| mode=spatial | phyco_student:no_bridge | eco_rmse | +0.024 | [-0.042, +0.089] | no |
| mode=spatial | phyco_student:no_bridge | modis_rmse | -0.048 | [-0.062, -0.033] | **yes** |
| mode=spatial | phyco_student:no_bridge | ls_gradcorr | -0.378 | [-0.418, -0.335] | **yes** |
| mode=spatial | phyco_student:no_con | ls_rmse | -0.049 | [-0.089, -0.013] | **yes** |
| mode=spatial | phyco_student:no_con | eco_rmse | -0.047 | [-0.087, -0.001] | **yes** |
| mode=spatial | phyco_student:no_con | modis_rmse | +0.045 | [+0.034, +0.058] | **yes** |
| mode=spatial | phyco_student:no_con | ls_gradcorr | +0.030 | [+0.023, +0.038] | **yes** |
| mode=spatial | phyco_student:no_cons | ls_rmse | -0.002 | [-0.016, +0.012] | no |
| mode=spatial | phyco_student:no_cons | eco_rmse | +0.004 | [-0.011, +0.022] | no |
| mode=spatial | phyco_student:no_cons | modis_rmse | +0.004 | [-0.003, +0.014] | no |
| mode=spatial | phyco_student:no_cons | ls_gradcorr | +0.005 | [+0.003, +0.008] | **yes** |
| mode=spatial | phyco_student:no_harmonise | ls_rmse | +0.938 | [+0.023, +1.884] | **yes** |
| mode=spatial | phyco_student:no_harmonise | eco_rmse | -0.348 | [-1.213, +0.578] | no |
| mode=spatial | phyco_student:no_harmonise | modis_rmse | +1.877 | [+1.529, +2.269] | **yes** |
| mode=spatial | phyco_student:no_harmonise | ls_gradcorr | +0.016 | [-0.010, +0.043] | no |
| mode=spatial | phyco_student:no_pde | ls_rmse | -0.009 | [-0.017, -0.003] | **yes** |
| mode=spatial | phyco_student:no_pde | eco_rmse | +0.011 | [-0.007, +0.027] | no |
| mode=spatial | phyco_student:no_pde | modis_rmse | +0.008 | [+0.004, +0.012] | **yes** |
| mode=spatial | phyco_student:no_pde | ls_gradcorr | -0.033 | [-0.039, -0.027] | **yes** |
| mode=spatial | phyco_student:no_sar | ls_rmse | +0.022 | [+0.001, +0.044] | **yes** |
| mode=spatial | phyco_student:no_sar | eco_rmse | +0.031 | [+0.010, +0.051] | **yes** |
| mode=spatial | phyco_student:no_sar | modis_rmse | -0.004 | [-0.011, +0.003] | no |
| mode=spatial | phyco_student:no_sar | ls_gradcorr | -0.035 | [-0.048, -0.024] | **yes** |
| mode=spatial | phyco_teacher:full | ls_rmse | -0.005 | [-0.017, +0.008] | no |
| mode=spatial | phyco_teacher:full | eco_rmse | +0.006 | [-0.020, +0.033] | no |
| mode=spatial | phyco_teacher:full | modis_rmse | +0.026 | [+0.021, +0.031] | **yes** |
| mode=spatial | phyco_teacher:full | ls_gradcorr | -0.205 | [-0.226, -0.183] | **yes** |
| mode=spatial | phyco_teacher:laplace | ls_rmse | +0.023 | [+0.014, +0.032] | **yes** |
| mode=spatial | phyco_teacher:laplace | eco_rmse | +0.008 | [-0.008, +0.023] | no |
| mode=spatial | phyco_teacher:laplace | modis_rmse | +0.003 | [-0.001, +0.007] | no |
| mode=spatial | phyco_teacher:laplace | ls_gradcorr | -0.223 | [-0.246, -0.198] | **yes** |
| mode=spatial | phyco_teacher:no_con | ls_rmse | -0.063 | [-0.112, -0.018] | **yes** |
| mode=spatial | phyco_teacher:no_con | eco_rmse | -0.045 | [-0.099, +0.023] | no |
| mode=spatial | phyco_teacher:no_con | modis_rmse | +0.063 | [+0.048, +0.079] | **yes** |
| mode=spatial | phyco_teacher:no_con | ls_gradcorr | -0.132 | [-0.149, -0.113] | **yes** |
| mode=spatial | phyco_teacher:no_cons | ls_rmse | -0.006 | [-0.025, +0.014] | no |
| mode=spatial | phyco_teacher:no_cons | eco_rmse | +0.001 | [-0.028, +0.031] | no |
| mode=spatial | phyco_teacher:no_cons | modis_rmse | +0.030 | [+0.022, +0.038] | **yes** |
| mode=spatial | phyco_teacher:no_cons | ls_gradcorr | -0.201 | [-0.221, -0.178] | **yes** |
| mode=spatial | phyco_teacher:no_harmonise | ls_rmse | +0.784 | [-0.036, +1.700] | no |
| mode=spatial | phyco_teacher:no_harmonise | eco_rmse | -0.314 | [-1.143, +0.540] | no |
| mode=spatial | phyco_teacher:no_harmonise | modis_rmse | +1.979 | [+1.598, +2.404] | **yes** |
| mode=spatial | phyco_teacher:no_harmonise | ls_gradcorr | -0.137 | [-0.161, -0.109] | **yes** |
| mode=spatial | phyco_teacher:no_pde | ls_rmse | -0.007 | [-0.018, +0.005] | no |
| mode=spatial | phyco_teacher:no_pde | eco_rmse | +0.009 | [-0.017, +0.037] | no |
| mode=spatial | phyco_teacher:no_pde | modis_rmse | +0.025 | [+0.019, +0.031] | **yes** |
| mode=spatial | phyco_teacher:no_pde | ls_gradcorr | -0.204 | [-0.224, -0.182] | **yes** |
| mode=spatial | phyco_teacher:no_sar | ls_rmse | +0.007 | [-0.020, +0.034] | no |
| mode=spatial | phyco_teacher:no_sar | eco_rmse | +0.038 | [-0.003, +0.074] | no |
| mode=spatial | phyco_teacher:no_sar | modis_rmse | +0.018 | [+0.010, +0.027] | **yes** |
| mode=spatial | phyco_teacher:no_sar | ls_gradcorr | -0.153 | [-0.170, -0.132] | **yes** |
