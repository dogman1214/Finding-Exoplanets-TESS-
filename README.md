# Faint-Star TESS Exoplanet Vetting Pipeline

A Python + TensorFlow pipeline built to search for transiting exoplanet candidates around **faint TESS stars** ($13.5 < T_{\text{mag}} \le 16.0$)—a magnitude regime largely left unvetted by standard automated pipelines like SPOC and QLP due to photon noise, FFI pixel blending ($21''/\text{pixel}$), and high false-positive rates from nearby eclipsing binaries (NEBs).

---

## Why This Pipeline Exists

- **Magnitude gap:** Official SPOC 2-minute targets focus mostly on bright stars, and QLP's standard searches cut off around $T_{\text{mag}} = 13.5$. Fainter stars—especially cool K/M-dwarfs where Neptune-sized planets still produce 0.5%–2% transits—require deblended photometry and stricter false-positive vetting.
- **Deblended photometry (`TGLC`):** Integrates TESS-Gaia Light Curve (`tglc`) PSF forward modeling using Gaia DR3 priors alongside standard `SPOC` / `TESS-SPOC` / `QLP` products via `lightkurve`.
- **Dual-view CNN vetting instead of raw light curves:** Raw sector light curves bury short transits in stellar rotation and systematics. Following AstroNet-TESS / ExoMiner, candidate signals found by Box Least Squares (BLS) are phase-folded into **global**, **local**, and **odd/even** views plus physical diagnostic scalars before classification.
- **Non-planet phenomena archive:** Triggers rejected by physical or pixel-level checks (eclipsing binaries, rotational/spot variables, nearby EBs, or unusual transients) are logged to `archived_phenomena.csv` instead of being discarded, making it straightforward to revisit them for variable-star or flare catalogs later.

---

## Pipeline Architecture

1. **Light Curve Extraction & Detrending (`pipeline.py`)**
   - `fetch_lightcurve()`: Queries `SPOC`, `TESS-SPOC`, and `QLP` via `lightkurve`, or extracts Gaia-deblended PSF photometry (`cal_psf_flux`) via `tglc` for faint/crowded targets.
   - `fetch_s3_tglc_sector()` & `fetch_s3_tglc_multisector()`: Pulls pre-extracted `TGLC` light curves directly from STScI's public S3 bucket in parallel for fast multi-thousand-star CCD sweeps and 3–13 sector CVZ stitching.
   - `clean_and_detrend()`: Asymmetric sigma-clipping (`sigma_upper=4`, `sigma_lower=10` so deep transits aren't clipped) followed by `wotan` biweight detrending (`window_length=0.75` days) to strip slow starspot/rotation trends while keeping transit shapes intact.
   - `build_folded_views()`: Phase-folds on `(period, t0)` to produce:
     - `global_view` (201 bins across phase `[-0.5, +0.5]`) — catches secondary eclipses and out-of-transit waves.
     - `local_view` (61 bins zoomed on `[-2.5*dur, +2.5*dur]`) — resolves U-shaped planetary transits vs. V-shaped grazing binaries.
     - `odd_view` & `even_view` (2 × 61 bins) — exposes odd/even transit depth mismatches.

2. **Signal Search & Astrophysical Vetting (`vetting.py`)**
   - **BLS + TLS:** Fast `BoxLeastSquares` period search (`run_bls_search()`), followed by limb-darkened `transitleastsquares` refinement (`run_tls_refinement()`) on finalists.
   - **Odd-even depth test:** Computes depth difference in $\sigma$ between odd and even transits (`odd_even_sigma`).
   - **Secondary eclipse scan:** Checks out-of-transit phases (`|phase| >= 0.18`) for secondary dips (`secondary_snr`, `sec_to_prim_ratio`).
   - **Starspot / rotation harmonic check:** Runs `LombScargle` on the un-detrended light curve (`rot_match`, `oot_wave_ratio`) to catch rotational modulation masquerading as a transit.
   - **Implied companion radius:** Estimates $R_p \approx R_* \sqrt{\delta}$ from TIC stellar radius to flag stellar-sized eclipsing companions.
   - **Pixel-level difference imaging (`check_centroid_shift()`):** Uses SPOC TPFs or `11x11` `TESScut` FFI cutouts with per-cadence spatial sky subtraction, time-local out-of-transit pairing, and target WCS projection to catch Nearby Eclipsing Binaries (NEBs) offset from the target star.
   - **Bayesian validation (`run_triceratops_vetting()`):** Runs `triceratops` on finalists to estimate `FPP` and `NFPP`.

3. **Leak-Free Dataset Builder (`build_vetting_dataset.py`)**
   - Combines four real-TESS sources into `vetting_dataset.npz`:
     - Confirmed transiting planets (`pscomppars`) and clean TOI candidates (`CP`/`KP`/`PC`).
     - Real eclipsing binaries from Prša et al. (2022, VizieR `J/ApJS/258/16`) and TOI False Positives (`FP`) as hard negatives.
     - Background faint-star BLS false-alarm triggers (after excluding known `pscomppars`, `toi`, and Prša+22 TICs).
     - `batman` limb-darkened transits injected directly into real quiet faint TESS light curves (disjoint TIC pool) before `wotan` detrending.

4. **Multi-Branch 1D CNN (`cnn_model.py`)**
   - 4-input Keras model taking `global_view`, `local_view`, `odd_even_view` (2 channels), and 9 normalized diagnostic scalars.
   - Splits strictly by unique `TIC ID` (`GroupShuffleSplit`, 70/15/15 train/val/test) so no star ever leaks across splits.
   - Logs ROC-AUC, PR-AUC, confusion matrix, and per-source breakdown (`real_planet`, `real_toi_pc`, `injected_real_bg`, `real_eb`, `real_toi_fp`, `real_bg_bls`).

5. **Injection-Recovery & Blind Validation (`benchmark_recovery.py`, `faint_benchmark_holdout.json`)**
   - Keeps 15 confirmed faint TESS planets (`Tmag 13.5–14.0`) locked out of `vetting_dataset.npz` for blind recall testing.
   - Injects synthetic `batman` transits across `0.4%–4.0%` depths into unseen `13.5 < Tmag <= 16.0` `TGLC` light curves to plot BLS vs. physical-gate vs. CNN completeness (`recovery_completeness.png`).

6. **Candidate Screening & GPU/S3 Bulk Engine (`gpu_transit_search.py`, `find_undiscovered_candidates.py`)**
   - `screen_batch_gpu()` (`gpu_transit_search.py`): Runs vectorized CUDA time-domain Tukey biweight detrending, phase-binned Box Least Squares (`n_freqs=3072`, `n_bins=256`), SDE baseline estimation, flare burst flagging, and Lomb-Scargle rotation scoring across thousands of shared-grid FITS stars simultaneously.
   - `screen_s3_tglc_bulk()`: Streams unexcluded faint `13.5 < Tmag <= 16.0` S3 TGLC sectors, pre-screens on GPU, runs multi-core CPU BLS + physical gates + dual-view CNN, confirms surviving Camera-4 CVZ hits across `3–13` stitched S3 sectors before `TESScut` pixel NEB checks, and saves every rejected/non-transit anomaly with `speculation` notes to `archived_phenomena.csv`.
   - `screen_cvz_tglc_patch()`: Stacks multi-sector `TGLC` FFI patches (e.g. `sectors=(20, 21, 22)`) across Continuous Viewing Zones for `~81`-day light curves with 2-sector NEB verification.
   - `screen_gaia_dr4_mk_dwarfs()`: Queries ESA `gaiadr4.gaia_source` for clean (`ruwe < 1.25`), nearby (`< 200 pc`), off-galactic-plane (`|b| >= 18 deg`) faint M/K-dwarfs (`G = 15.0–17.2`, `bp_rp >= 1.80`) inside TESS Continuous Viewing Zones and vets their `TGLC` light curves.
   - `screen_tglc_patch()`: Extracts all faint stars (`13.5 < Tmag <= 16.0`) in a sky patch directly from TESS Full-Frame Images using Gaia-deblended `tglc` + TIC radius/Teff metadata (with optional `only_mk_dwarfs=True` filtering), reaching stars with no pre-made MAST light curves.
   - `screen_candidates()`: Screens MAST target lists and skips known hosts, TOIs, CTOIs, and Prša+22 EBs.
   - All routes run BLS -> physical gates -> Dual-View CNN -> pixel difference-image NEB check (by TIC ID or `(RA, Dec)`) -> TLS -> TRICERATOPS, saving passing candidates to `vetted_candidates.csv` + diagnostic folded plots (`undiscovered_candidate_TIC_<tic>.png`) and appending all rejected triggers/anomalies (with physical `speculation` notes) to `archived_phenomena.csv`.

---

## Setup & Usage

Requires Python 3.11:

```powershell
tf_env\Scripts\activate
pip install tensorflow==2.18.0 numpy==1.26.4 pandas scikit-learn scipy matplotlib astropy lightkurve astroquery batman-package transitleastsquares wotan triceratops
pip install oauthlib importlib_resources
pip install --no-deps tglc
# Optional (for RTX GPU pre-screening via gpu_transit_search.py):
pip install torch==2.6.0+cu124 --index-url https://download.pytorch.org/whl/cu124
```

Run stages in order:

```powershell
# 1. Build leak-free multi-view dataset (vetting_dataset.npz)
tf_env\Scripts\python.exe build_vetting_dataset.py

# 2. Train & evaluate the multi-branch CNN (exoplanet_vetter.keras)
tf_env\Scripts\python.exe cnn_model.py

# 3. Check faint-star completeness vs. transit depth (recovery_completeness.png)
tf_env\Scripts\python.exe benchmark_recovery.py

# 4. Run high-throughput S3 TGLC + GPU pre-screened sweep across 4,500 faint CVZ stars
tf_env\Scripts\python.exe find_undiscovered_candidates.py --s3-bulk --ccds 21:4:4 21:4:3 21:4:2 --max-stars 1500

# 4a. Stack 3 Continuous Viewing Zone TGLC sectors across an off-plane patch
tf_env\Scripts\python.exe -c "from find_undiscovered_candidates import screen_cvz_tglc_patch; screen_cvz_tglc_patch(center_target='TIC 229738761', sectors=(20, 21, 22))"

# 4b. Scan clean, off-plane Gaia DR4 faint M/K-dwarfs (highest planet SNR)
tf_env\Scripts\python.exe -c "from find_undiscovered_candidates import screen_gaia_dr4_mk_dwarfs; screen_gaia_dr4_mk_dwarfs(ra_deg=270.0, dec_deg=66.5, max_targets=15)"

# 4b. Or scan all faint Gaia/TGLC stars in an FFI sky patch (reaches unsearched 13.5 < Tmag <= 16 stars)
tf_env\Scripts\python.exe -c "from find_undiscovered_candidates import screen_tglc_patch; screen_tglc_patch(center_target='TIC 137728956', sector=21, only_mk_dwarfs=True)"

# 4c. Or screen a pre-made MAST sector target list
tf_env\Scripts\python.exe -c "from find_undiscovered_candidates import screen_candidates; screen_candidates(sector=21, max_candidates=50, min_tmag=13.5, max_tmag=16.0)"
```
