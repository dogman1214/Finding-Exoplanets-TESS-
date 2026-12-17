# Finding Exoplanets Around Faint TESS Stars

> A Python and deep-learning pipeline that hunts for undiscovered exoplanets around dim stars (`13.5 < Tmag <= 16.0`) that standard automated NASA searches skip over.

## What This Project Does

When a planet passes in front of a star from our point of view, it blocks a tiny fraction of the star's light and creates a repeating dip in brightness. NASA's TESS space telescope watches millions of stars for those dips, and its automated pipelines (`SPOC` and `QLP`) already do a great job on bright stars.

Once stars get fainter than roughly magnitude `13.5`, though, automated searches largely stop looking. Dim stars are much noisier, and TESS's camera pixels are wide enough that light from nearby stars spills together into the same pixel. Running a basic dip finder on those stars mostly flags background double stars ("eclipsing binaries") leaking light into the target.

This project tackles that gap in four steps:

1. **Cleaner starlight data:** Pulls PSF-deblended light curves (`TGLC`) from STScI's public S3 archive or local cutouts, using Gaia star positions to separate overlapping stars.
2. **Fast GPU scanning:** Uses an NVIDIA GPU (`PyTorch CUDA`) to clean out slow star brightness trends and search thousands of stars at once for repeating dips.
3. **Neural network filtering:** Feeds candidate dips (folded across full orbit, zoomed transit shape, and odd vs. even dips) into a TensorFlow neural network trained to tell real planets apart from noise and binary stars.
4. **Pixel and multi-year double-checks:** Looks directly at telescope image stamps (`11x11` pixels) and checks multiple months of data to confirm the dip actually happens on the target star rather than a neighbor or a recurring telescope glitch.

Interesting non-planet signals found along the way (eclipsing binary pairs, stellar flares, spotted rotating stars) are saved to `archived_phenomena.csv` instead of being discarded, so they can be used later for separate astronomy catalogs.

## Requirements

- Python `3.11`
- Optional: NVIDIA GPU with CUDA support for fast bulk pre-screening (`gpu_transit_search.py`)

Install the Python dependencies inside your virtual environment (`tf_env`):

```powershell
tf_env\Scripts\activate
pip install tensorflow==2.18.0 numpy==1.26.4 pandas scikit-learn scipy matplotlib astropy lightkurve astroquery batman-package transitleastsquares wotan triceratops
pip install oauthlib importlib_resources
pip install --no-deps tglc
```

Optional GPU acceleration (PyTorch CUDA 12.4):

```powershell
pip install torch==2.6.0+cu124 --index-url https://download.pytorch.org/whl/cu124
```

## Quick Start

**1. Train the classifier from scratch (skip if you already have `exoplanet_vetter.keras`):**

```powershell
# Build the training dataset grouped strictly by star ID
tf_env\Scripts\python.exe build_vetting_dataset.py

# Train and evaluate the 4-input CNN
tf_env\Scripts\python.exe cnn_model.py

# Run the blind faint-star injection-recovery benchmark
tf_env\Scripts\python.exe benchmark_recovery.py
```

**2. Scan faint stars for new candidates:**

```powershell
# Bulk S3 + GPU scan across Sector 21 Camera 4 CCDs (already skips known planets, TOIs, CTOIs, and cataloged EBs)
tf_env\Scripts\python.exe find_undiscovered_candidates.py --s3-bulk --ccds 21:4:4 21:4:3 21:4:2 --max-stars 1500

# Targeted scan of clean nearby M/K-dwarfs from Gaia DR4 across multiple S3 sectors
tf_env\Scripts\python.exe find_undiscovered_candidates.py --gaia-mk --ra 270.0 --dec 66.5 --radius 18.0 --max-stars 300
```

Other screening modes available as Python imports from `find_undiscovered_candidates.py`:

```powershell
# Stack 3 Continuous Viewing Zone sectors around one sky patch
tf_env\Scripts\python.exe -c "from find_undiscovered_candidates import screen_cvz_tglc_patch; screen_cvz_tglc_patch(center_target='TIC 229738761', sectors=(20, 21, 22))"

# Extract and vet all faint stars in a single local TGLC patch (use --mk-only style filtering via only_mk_dwarfs=True)
tf_env\Scripts\python.exe -c "from find_undiscovered_candidates import screen_tglc_patch; screen_tglc_patch(center_target='TIC 137728956', sector=21, only_mk_dwarfs=True)"

# Screen a standard MAST sector list (falls back to TGLC when SPOC/QLP light curves are missing)
tf_env\Scripts\python.exe -c "from find_undiscovered_candidates import screen_candidates; screen_candidates(sector=21, max_candidates=50, min_tmag=13.5, max_tmag=16.0)"
```

## Outputs

- `vetted_candidates.csv` & `undiscovered_candidate_TIC_<tic>.png`: Surviving exoplanet candidates that pass every physical gate, CNN check, multi-sector check, pixel centroid check, and Bayesian validation, along with folded transit plots.
- `reports/RNAAS_TIC_<tic>.md`: Summary dossiers generated for surviving candidates.
- `discoveries.csv`: Uncataloged on-target eclipsing binaries that pass pixel centroid and AAVSO VSX checks.
- `archived_phenomena.csv`: Rejected triggers (`eb_candidate`, `neb_offset`, `multisector_collapse`, `extreme_variability`, `flare_burst`, `strong_rotation`, `low_cnn_anomaly`) stored with summary metrics and a short `speculation` note.
- `recovery_completeness.png`: Completeness curve comparing BLS, physical gates, and CNN recall across `0.4%` to `4.0%` transit depths on unseen faint `TGLC` light curves.

---

## Technical Details

This section covers how the codebase is organized and the design choices behind each module.

### Module Breakdown

- `pipeline.py`: Handles light curve retrieval (`fetch_lightcurve()`, `fetch_tglc_patch()`), direct STScI S3 FITS downloads (`fetch_s3_tglc_sector()`, `fetch_s3_tglc_multisector()`), outlier clipping (`sigma_upper=4`, `sigma_lower=10` so deep transits stay intact), `wotan` biweight detrending (`window_length=0.75` days), and phase-folded CNN input generation (`global_view` at 201 bins, `local_view` at 61 bins, `odd_view`, and `even_view`).
- `gpu_transit_search.py`: Runs batched CUDA Tukey biweight IRLS detrending (`detrend_batch_gpu()`) and uniform-frequency phase-binned Box Least Squares (`screen_batch_gpu()`, `n_freqs=3072`, `n_bins=256`, 12 physical widths), alongside SDE scoring, upward flare counts, and Lomb-Scargle rotation power for stars sharing one CCD time grid.
- `vetting.py`: Runs CPU `BoxLeastSquares` (`run_bls_search()`), limb-darkened `transitleastsquares` (`run_tls_refinement()`), odd-even transit depth comparisons (`odd_even_sigma`), out-of-transit secondary eclipse scans (`|phase| >= 0.18`), Lomb-Scargle rotation harmonic checks, implied companion radius estimates, sky-subtracted pixel difference imaging with target WCS projection (`check_centroid_shift()`), and `triceratops` (`run_triceratops_vetting()`).
- `build_vetting_dataset.py`: Builds `vetting_dataset.npz` using confirmed planets (`pscomppars`), clean TOIs, Prsa et al. (2022) eclipsing binaries, TOI false positives, background faint-star BLS triggers, and synthetic `batman` transits injected into quiet faint TESS light curves.
- `cnn_model.py`: Trains the 4-branch Keras model (`exoplanet_vetter.keras`) using `GroupShuffleSplit` (70/15/15) by `TIC ID` to prevent star leakage across splits.
- `benchmark_recovery.py`: Holds out 15 confirmed faint planets (`faint_benchmark_holdout.json`) and tests injection-recovery across unseen `13.5 < Tmag <= 16.0` `TGLC` light curves.
- `find_undiscovered_candidates.py`: Coordinates known-system exclusions (`pscomppars`, TOIs, ExoFOP CTOIs, Prsa+22 EBs), GPU pre-screening, `ProcessPoolExecutor` multi-core BLS and physics gating, batched CNN scoring, multi-sector S3 persistence checks, pixel NEB vetting, and CSV/dossier outputs.

### Implementation Notes & Caveats

- **Single-sector orbital systematics:** Faint single-sector TESS light curves frequently trigger false transit detections near the spacecraft orbital period (`~13.7` days) and half-orbit momentum-dump period (`~6.9` days). Camera 4 Continuous Viewing Zone hits are automatically re-checked across stitched `3` to `13` sector S3 light curves before running slower `TESScut` pixel checks.
- **Pixel difference imaging on faint stars:** Standard global out-of-transit minus in-transit frames often clip to zero on `Tmag > 15` stars due to FFI sky-background ramps. `check_centroid_shift()` subtracts per-cadence spatial sky, pairs in-transit frames with local out-of-transit frames (`+-0.90` days), and measures offsets against the star's projected WCS pixel coordinates.
- **Local `TGLC` cutout size:** Keep `size <= 45` when calling `fetch_tglc_patch()` or `tglc_lc()` directly; larger cutouts (`size >= 50`) can stall inside `tglc`'s internal MAST catalog query in crowded fields.
