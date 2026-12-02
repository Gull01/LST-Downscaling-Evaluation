# Evaluating land surface temperature downscaling: temporal leakage and single-reference validation

Code, evaluation records and analysis for the paper

> Nawaz, G. *Temporal leakage and single-reference validation mislead the evaluation of land surface temperature downscaling.* Manuscript submitted to Remote Sensing of Environment.

Seven methods downscale MODIS land surface temperature (LST) to 10 m over Islamabad and Rawalpindi, Pakistan, and are transferred without retraining to Lahore. Each method is scored against two independent thermal references (Landsat at 100 m, ECOSTRESS at 70 m) and on consistency with the source MODIS field. Scoring uses folds blocked in space and, separately, in time, with paired cluster-bootstrap intervals over acquisition dates.

The headline result is that a random forest trained on the city's own Landsat is the most accurate method under spatially blocked folds and the least accurate once acquisition dates are held out. About 2 K of its apparent skill came from training and test data that shared satellite overpasses.

## What you can reproduce, and what it needs

| Goal | Needs | Time |
|---|---|---|
| Every table and interval in the paper | this repository, Python with numpy | under a minute |
| Figures 2b to 8 | the above plus matplotlib | under a minute |
| Retrain the models and regenerate the records | Google Earth Engine access, about 25 GB of disk, one GPU | many hours |

The first two need no imagery and no GPU. They start from `records/`, which holds the per-tile results written by the runs reported in the paper.

## 1. Reproduce the statistics

```bash
pip install numpy matplotlib

python 11_analysis.py records/runA_spatial/cv_tiles.csv          --out analysis/runA_spatial_pooled  --split-by mode      --n-boot 4000
python 11_analysis.py records/runA_spatial/cv_tiles.csv          --out analysis/runA_spatial_per_fold --split-by mode,fold --n-boot 4000
python 11_analysis.py records/runB_ablations/cv_tiles.csv        --out analysis/runB_ablations       --split-by mode      --n-boot 4000
python 11_analysis.py records/runC_temporal/cv_tiles.csv         --out analysis/runC_temporal        --split-by mode      --n-boot 4000
python 11_analysis.py records/runD_transfer_lahore/transfer_tiles.csv --out analysis/runD_transfer_lahore --split-by mode --n-boot 4000 --ref phyco_student
```

Each run writes `bootstrap_ci.csv` (each method's metrics with 95 % intervals), `bootstrap_pairwise.csv` (paired differences against the reference method) and a readable `bootstrap_ci.md`. The outputs are already in `analysis/`, and rerunning gives identical numbers because the seed is fixed.

Why the bootstrap resamples dates and not tiles: tiles from one acquisition share an atmosphere, a MODIS granule and a Landsat scene, so they are not independent. Resampling tiles would make every difference look significant. `11_analysis.py --unit tile` shows how much that would flatter the results.

## 2. Reproduce the figures

```bash
python figures/make_figures.py      # writes figures/out/Fig2b ... Fig8 as PDF and 600 dpi TIFF
```

Figure 1 (study area) and Figure 2a (semivariogram) need the gridded imagery. `notebooks/kaggle/figures_variogram_study_area.ipynb` computes both from the arrays (CPU only), and `figures/make_fig1_study_area.py` assembles Figure 1 from its output plus Natural Earth and geoBoundaries layers.

## 3. Rerun the full pipeline

The input data are all open, and the scripts regenerate them from the archives.

```bash
pip install -r requirements.txt
earthengine authenticate
export PHYCO_GEE_PROJECT=<your Earth Engine cloud project>
export PHYCO_START_DATE=2019-01-01

python 01_gee_extract.py --city islamabad      # matches MODIS, Sentinel-2, Sentinel-1, Landsat, ECOSTRESS and ERA5-Land dates, exports GeoTIFFs
python 02_build_arrays.py --city islamabad     # builds the 10 m / 100 m arrays per date
python 03_harmonise.py --city islamabad        # MODIS to Landsat harmonisation (Step 0)
python 06_cv_folds.py --city islamabad --n-folds 3 --block-m 8000 --buffer-m 2000
python 07_run_cv.py ...                        # see notebooks/kaggle/ for the exact options of each run
python 08_explain.py ...                       # Shapley attribution and cloud stress
python 09_transfer_eval.py --city lahore ...   # zero-shot transfer
```

The paper's runs were made on Kaggle with a single GPU. The notebooks in `notebooks/kaggle/` are the ones that produced `records/`, with every option spelled out:

| Notebook | Run | Records |
|---|---|---|
| `runA_spatial_folds.ipynb` | A: all methods, spatially blocked folds, cloud stress, attribution | `records/runA_spatial/` |
| `runB_ablations.ipynb` | B: component ablations, spatial fold 0 | `records/runB_ablations/` |
| `runC_temporal_folds.ipynb` | C: all methods, temporally blocked folds | `records/runC_temporal/` |
| `runD_transfer_lahore.ipynb` | D: zero-shot transfer to Lahore | `records/runD_transfer_lahore/` |
| `figures_variogram_study_area.ipynb` | Figure 1 imagery and Figure 2a | none |

The notebooks read the arrays from a Kaggle dataset under `/kaggle/input/`. To rerun them, build the arrays with steps 01 to 03 and upload them as your own dataset.

## Repository layout

```
01_gee_extract.py ... 10_wald_test.py   pipeline steps, run in order
11_analysis.py                          cluster-bootstrap analysis (numpy only)
config.py                               study areas, dates, thresholds; city chosen with --city
phyco_*.py                              model, losses, data loading, baselines, evaluation metrics
tests/                                  synthetic tests for the model and evaluation code
notebooks/kaggle/                       the notebooks that produced the records
records/                                per-tile evaluation records from the paper's runs
analysis/                               bootstrap outputs used for every table and interval
figures/                                scripts for the paper's figures
```

## The records

Each row of `cv_tiles.csv` is one method scored on one 4 km tile on one date. Rather than metrics, a row stores sufficient statistics, so any aggregate can be recomputed exactly:

| Columns | Meaning |
|---|---|
| `mode`, `fold`, `variant`, `method` | cross-validation design (`spatial` or `temporal`), fold, ablation variant, method |
| `date`, `row`, `col` | acquisition date and tile origin on the 10 m grid (pixels) |
| `ls_n`, `ls_sd`, `ls_sdd`, `ls_sp`, `ls_spp`, `ls_sr`, `ls_srr`, `ls_spr` | against Landsat at 100 m: pixel count, and sums of the residual, squared residual, prediction, squared prediction, reference, squared reference and prediction times reference |
| `eco_*` | the same against ECOSTRESS at 70 m |
| `modis_rmse` | RMSE between the prediction aggregated to MODIS footprints and the harmonised MODIS field |
| `ls_gradcorr`, `ls_moran`, `ls_stdratio` | gradient correlation with Landsat, Moran's I, ratio of standard deviations |
| `pde_abs` | mean absolute residual of the physics equation (network only) |
| `clear_frac` | clear-sky fraction of the optical input on that tile |

From these, RMSE is `sqrt(sdd / n)` and bias is `sd / n`. `transfer_tiles.csv` uses the same statistics with `source` and `target` city columns. `records/meta/` holds the 10 m grid definition (UTM zone 43N), the fitted harmonisation coefficients and the predictor normalisation statistics. `records/runA_spatial/explain/` holds the Shapley attribution outputs.

## Data sources

All inputs are open: MODIS MOD11A1 C6.1, Sentinel-2 L2A with Cloud Score+, Sentinel-1 GRD, Landsat 8/9 Collection 2 Level-2 ST_B10, ECOSTRESS L2T LSTE, ERA5-Land, SRTM and ESA WorldCover v200, all accessed through Google Earth Engine. The map layers in Figure 1 come from Natural Earth and geoBoundaries. Model weights and the gridded arrays are not included, because they are large and can be regenerated from the steps above.

## Citation

If you use this code or the evaluation design, please cite the paper (see `CITATION.cff`). The citation will be updated with the journal reference on publication.

## Licence

MIT, see `LICENSE`.
