# Finding Exoplanets in Faint TESS Light Curves

A Python and TensorFlow pipeline for finding transiting planet candidates around faint TESS stars (`13.5 < Tmag <= 16.0`), where official pipelines leave most Full-Frame Image (FFI) stars unsearched.

## Background

NASA's 2-minute SPOC targets focus mostly on bright stars, and QLP's standard transit search drops off around `Tmag = 13.5`. Stars from `13.5` to `16.0` magnitude are noisy and heavily blended inside TESS's 21-arcsecond pixels, so running naive Box Least Squares (BLS) across millions of light curves mostly turns up nearby eclipsing binaries (NEBs) bleeding in from adjacent pixels.

This project handles that regime with four pieces:

1. **PSF-deblended light curves (`TGLC`)** using Gaia DR3 priors, either fetched in bulk from STScI's public S3 archive or extracted locally from FFI cutouts.
2. **Fast GPU pre-screening (`gpu_transit_search.py`)** using PyTorch CUDA to detrend and run phase-binned BLS across thousands of stars from the same CCD at once.
3. **Multi-branch CNN vetting (`cnn_model.py`)** trained on phase-folded global, local, and odd/even views plus astrophysical scalars, with splits grouped strictly by `TIC ID` so stars never leak between train and test.
4. **Multi-sector and pixel-level false-positive checks (`vetting.py`)** that compare in-transit vs. local out-of-transit difference images on `11x11` TESScut pixel stamps to throw out off-target blends before trusting a signal.

Triggers that fail physical or pixel checks (eclipsing binaries, stellar flares, rotational variables, single-sector orbit systematics, and NEBs) are saved to `archived_phenomena.csv` with a rough physical tag (`phenomenon_tag`) and note (`speculation`) instead of being thrown away, so they can be mined later for variable-star or flare catalogs.

## Requirements

Requires Python 3.11:

```powershell
tf_env\Scripts\activate
pip install tensorflow==2.18.0 numpy==1.26.4 pandas scikit-learn scipy matplotlib astropy lightkurve astroquery batman-package transitleastsquares wotan triceratops
pip install oauthlib importlib_resources
pip install --no-deps tglc
```

Optional, if you want CUDA pre-screening on an NVIDIA GPU (`gpu_transit_search.py`):

```powershell
pip install torch==2.6.0+cu124 --index-url https://download.pytorch.org/whl/cu124
```

## Usage

If you want to build the dataset and train the classifier from scratch:

```powershell
# 1. Build the grouped training dataset (vetting_dataset.npz)
tf_env\Scripts\python.exe build_vetting_dataset.py

# 2. Train and evaluate the multi-branch CNN (exoplanet_vetter.keras)
tf_env\Scripts\python.exe cnn_model.py

# 3. Run the blind recovery benchmark on unseen TGLC stars (recovery_completeness.png)
tf_env\Scripts\python.exe benchmark_recovery.py
```

To scan faint stars for new candidates (already skips known exoplanet hosts, TOIs, CTOIs, and Prsa et al. 2022 TESS eclipsing binaries):

```powershell
# Bulk S3 TGLC scan across Sector 21 Camera 4 CCDs with GPU pre-screening
tf_env\Scripts\python.exe find_undiscovered_candidates.py --s3-bulk --ccds 21:4:4 21:4:3 21:4:2 --max-stars 1500
```

Other targeted entry points in `find_undiscovered_candidates.py`:

```powershell
# Stack 3 Continuous Viewing Zone TGLC sectors across an off-plane sky patch
tf_env\Scripts\python.exe -c "from find_undiscovered_candidates import screen_cvz_tglc_patch; screen_cvz_tglc_patch(center_target='TIC 229738761', sectors=(20, 21, 22))"

# Query Gaia DR4 for clean nearby M/K-dwarfs (G = 15.0 to 17.2, |b| >= 18 deg) and vet them
tf_env\Scripts\python.exe -c "from find_undiscovered_candidates import screen_gaia_dr4_mk_dwarfs; screen_gaia_dr4_mk_dwarfs(ra_deg=270.0, dec_deg=66.5, max_targets=15)"

# Extract and vet all faint stars in a single TGLC patch (size=45)
tf_env\Scripts\python.exe -c "from find_undiscovered_candidates import screen_tglc_patch; screen_tglc_patch(center_target='TIC 137728956', sector=21, only_mk_dwarfs=True)"

# Screen a standard MAST sector target list (falls back to TGLC when SPOC/QLP are missing)
tf_env\Scripts\python.exe -c "from find_undiscovered_candidates import screen_candidates; screen_candidates(sector=21, max_candidates=50, min_tmag=13.5, max_tmag=16.0)"
```

## Project Layout

- `pipeline.py`: Downloads `SPOC`, `TESS-SPOC`, `QLP`, or `TGLC` light curves (`fetch_lightcurve()`, `fetch_tglc_patch()`), pulls bulk and multi-sector pre-extracted `TGLC` FITS from STScI S3 (`fetch_s3_tglc_sector()`, `fetch_s3_tglc_multisector()`), detrends with asymmetric outlier clipping plus `wotan` biweight (`window_length=0.75` days), and builds `global_view` (201 bins), `local_view` (61 bins), and `odd_view`/`even_view` arrays.
- `gpu_transit_search.py`: Runs batched CUDA biweight detrending (`detrend_batch_gpu()`) and phase-binned BLS (`screen_batch_gpu()`, `n_freqs=3072`, `n_bins=256`), plus SDE scoring, upward flare counts, and Lomb-Scargle rotation power for shared-grid CCD batches.
- `vetting.py`: Runs `BoxLeastSquares` (`run_bls_search()`), limb-darkened `transitleastsquares` (`run_tls_refinement()`), odd-even depth sigma, secondary eclipse scans (`|phase| >= 0.18`), rotation harmonic checks, implied companion radius limits, sky-subtracted pixel difference imaging (`check_centroid_shift()`), and `triceratops` validation (`run_triceratops_vetting()`).
- `build_vetting_dataset.py`: Builds `vetting_dataset.npz` from confirmed planets, clean TOIs, Prsa et al. (2022) eclipsing binaries, TOI false positives, background faint-star BLS triggers, and synthetic `batman` transits injected into quiet faint TESS light curves.
- `cnn_model.py`: Defines and trains the 4-input Keras vetter (`exoplanet_vetter.keras`) with `GroupShuffleSplit` (70/15/15) by `TIC ID`.
- `benchmark_recovery.py`: Keeps 15 confirmed faint planets (`faint_benchmark_holdout.json`) out of training and injects `0.4%` to `4.0%` `batman` transits into unseen `13.5 < Tmag <= 16.0` `TGLC` curves to measure completeness (`recovery_completeness.png`).
- `find_undiscovered_candidates.py`: Coordinates GPU pre-screening, multi-core CPU BLS and physics gating, CNN scoring, multi-sector S3 persistence checks, pixel NEB vetting, and CSV logging.

## Outputs & Notes

- **`vetted_candidates.csv` & `undiscovered_candidate_TIC_<tic>.png`**: Candidates that pass BLS, physical sanity gates, multi-sector checks, CNN scoring, pixel centroid vetting, TLS, and TRICERATOPS.
- **`archived_phenomena.csv`**: Every non-planet trigger (`eb_candidate`, `neb_offset`, `multisector_collapse`, `extreme_variability`, `flare_burst`, `strong_rotation`, `low_cnn_anomaly`) saved with metrics and a short `speculation` string.
- **Known pitfalls:** Single-sector faint light curves frequently trigger on TESS orbital (`13.7` day) and half-orbit (`6.9` day) systematics, so Continuous Viewing Zone targets are automatically checked across multiple S3 sectors before pixel vetting. Also keep `TGLC` local `size <= 45`, since `size >= 50` can stall inside `tglc`'s MAST catalog lookup in dense fields.
