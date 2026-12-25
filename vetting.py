import numpy as np
from astropy.timeseries import BoxLeastSquares, LombScargle
from scipy.stats import median_abs_deviation


def run_bls_search(time, flux, min_period=0.4, max_period=None, period_hint=None):
    """Fast Box Least Squares search to grab the strongest periodic transit candidate."""
    baseline = float(time.max() - time.min())
    if max_period is None:
        max_period = max(min_period + 0.5, min(20.0, baseline * 0.75))

    dy = np.full_like(flux, max(float(median_abs_deviation(flux, scale="normal")), 1e-5))
    bls = BoxLeastSquares(time, flux, dy=dy)
    # When GPU BLS already localized a period, refine tightly around P, P/2, and 2P instead of a 4,000-pt grid
    if period_hint is not None and period_hint > 0:
        grids = []
        for mult, count in ((0.5, 160), (1.0, 320), (2.0, 160)):
            c = float(period_hint) * mult
            lo = max(min_period, c * 0.93)
            hi = min(max_period, c * 1.07)
            if hi > lo + 1e-4:
                grids.append(np.linspace(lo, hi, count))
        periods = np.unique(np.concatenate(grids)) if grids else np.linspace(min_period, max_period, 1200)
    else:
        n_periods = min(5000, max(1200, int(baseline * 150)))
        periods = np.linspace(min_period, max_period, n_periods)
    durations = np.linspace(0.03, min(0.28, min_period * 0.4), 10)

    res = bls.power(periods, durations, objective="snr")
    power = np.nan_to_num(res.power, nan=0.0)

    best_idx = int(np.argmax(power))
    med_p = float(np.median(power))
    mad_p = float(median_abs_deviation(power, scale="normal"))
    sde = (float(power[best_idx]) - med_p) / max(mad_p, 1e-6)

    return {
        "period": float(res.period[best_idx]),
        "t0": float(res.transit_time[best_idx]),
        "duration": float(res.duration[best_idx]),
        "depth": float(res.depth[best_idx]),
        "snr": float(power[best_idx]),
        "sde": float(sde),
    }


def run_tls_refinement(time, flux, bls_period=None, star_radius=None, star_mass=None):
    """Run Transit Least Squares (limb-darkened template) around BLS period or full range."""
    from transitleastsquares import transitleastsquares

    kwargs = {}
    if star_radius is not None and 0.1 < star_radius < 20.0:
        kwargs["R_star"] = star_radius
    if star_mass is not None and 0.08 < star_mass < 5.0:
        kwargs["M_star"] = star_mass

    model = transitleastsquares(time, flux, verbose=False)
    if bls_period is not None:
        p_min = max(0.35, bls_period * 0.85)
        p_max = min((time.max() - time.min()) * 0.85, bls_period * 1.15)
        res = model.power(period_min=p_min, period_max=max(p_min + 0.1, p_max), show_progress_bar=False, **kwargs)
    else:
        res = model.power(period_min=0.4, period_max=(time.max() - time.min()) * 0.75, show_progress_bar=False, **kwargs)

    return {
        "period": float(res.period),
        "t0": float(res.T0),
        "duration": float(res.duration),
        "depth": float(1.0 - res.depth) if res.depth < 1.0 else float(res.depth),
        "sde": float(res.SDE),
        "snr": float(res.snr),
        "odd_even_mismatch": float(res.odd_even_mismatch) if np.isfinite(res.odd_even_mismatch) else 0.0,
        "distinct_transits": int(res.distinct_transit_count),
        "fap": float(res.FAP) if np.isfinite(res.FAP) else 1.0,
    }


def compute_vetting_metrics(
    time,
    raw_flux,
    detrended_flux,
    period,
    t0,
    duration,
    bls_snr=0.0,
    bls_sde=0.0,
    star_radius_rsun=None,
    tmag=None,
):
    """
    Compute false-positive diagnostics that separate real planets from:
      - Eclipsing binaries (odd-even depth mismatch, secondary eclipse, huge implied radius)
      - Starspots / stellar rotation (Lomb-Scargle period match, out-of-transit wave amplitude)
      - Single-point artifacts / gap glitches (in-transit coverage & transit count)
    """
    cycle = np.floor((time - t0) / period + 0.5)
    phase = ((time - t0) / period + 0.5) % 1.0 - 0.5
    half_dur_phase = np.clip(0.5 * duration / period, 0.003, 0.15)

    in_transit = np.abs(phase) <= half_dur_phase
    oot = (np.abs(phase) > max(2.0 * half_dur_phase, 0.06)) & (np.abs(phase) < 0.42)

    oot_flux = detrended_flux[oot] if np.sum(oot) >= 15 else detrended_flux
    oot_med = float(np.median(oot_flux))
    oot_mad = max(float(median_abs_deviation(oot_flux, scale="normal")), 1e-5)

    in_flux = detrended_flux[in_transit]
    n_in_transit = int(len(in_flux))
    depth = float(oot_med - np.median(in_flux)) if n_in_transit >= 3 else 0.0
    transit_snr = float((depth / oot_mad) * np.sqrt(max(n_in_transit, 1)))

    # How many distinct transits actually have >= 2 data points?
    transit_cycles, cycle_counts = np.unique(cycle[in_transit], return_counts=True)
    n_transits = int(np.sum(cycle_counts >= 2))

    # Per-cycle depth check catches P/2 or P/3 EB aliases where flat cycles pull down median depth
    n_deep_cycles = 0
    n_flat_cycles = 0
    if n_transits >= 4:
        cy_depths = []
        for cy_id, cy_cnt in zip(transit_cycles, cycle_counts):
            if cy_cnt >= 3:
                c_fl = detrended_flux[in_transit & (cycle == cy_id)]
                cy_depths.append(oot_med - float(np.median(c_fl)))
        if len(cy_depths) >= 4:
            cy_arr = np.asarray(cy_depths, dtype=np.float64)
            hi_ref = float(np.percentile(cy_arr, 85))
            if hi_ref > 0.015:
                n_deep_cycles = int(np.sum(cy_arr > max(0.012, 0.55 * hi_ref)))
                n_flat_cycles = int(np.sum(cy_arr < 0.20 * hi_ref))
    period_alias_flag = float(n_deep_cycles >= 2 and n_flat_cycles >= 2)

    # 1. Odd-even depth difference in sigma (catches 2x period eclipsing binaries)
    odd_pts = detrended_flux[in_transit & ((cycle % 2) == 1)]
    even_pts = detrended_flux[in_transit & ((cycle % 2) == 0)]
    if len(odd_pts) >= 2 and len(even_pts) >= 2:
        d_odd = oot_med - float(np.median(odd_pts))
        d_even = oot_med - float(np.median(even_pts))
        se = oot_mad * np.sqrt(1.0 / len(odd_pts) + 1.0 / len(even_pts))
        odd_even_sigma = float(abs(d_odd - d_even) / max(se, 1e-6))
    else:
        odd_even_sigma = 0.0

    # 1b. Odd-even mid-eclipse phase offset catches P/2-aliased eccentric equal-depth EBs
    odd_even_phase_sigma = 0.0
    if len(odd_pts) >= 4 and len(even_pts) >= 4 and depth > 0.005:
        wide_half = min(0.08, 1.8 * half_dur_phase)
        odd_w = (np.abs(phase) <= wide_half) & ((cycle % 2) == 1)
        even_w = (np.abs(phase) <= wide_half) & ((cycle % 2) == 0)
        if np.sum(odd_w) >= 6 and np.sum(even_w) >= 6:
            wo = np.clip(oot_med - detrended_flux[odd_w], 0.0, None)
            we = np.clip(oot_med - detrended_flux[even_w], 0.0, None)
            if float(np.sum(wo)) > 0 and float(np.sum(we)) > 0:
                po = float(np.sum(phase[odd_w] * wo) / np.sum(wo))
                pe = float(np.sum(phase[even_w] * we) / np.sum(we))
                # Use flux-weighted RMS phase spread as a conservative error scale
                dt_min = abs(po - pe) * period * 1440.0
                if dt_min > 25.0 and abs(po - pe) > 0.25 * (2.0 * half_dur_phase):
                    odd_even_phase_sigma = float(abs(po - pe) / max(half_dur_phase, 1e-5))

    # 2. Secondary eclipse scan outside primary (fine step so narrow eccentric eclipses are not missed)

    sec_step = max(0.002, half_dur_phase * 0.75)
    n_side = int(min(180, max(40, np.ceil(0.32 / sec_step))))
    sec_grid = np.concatenate([np.linspace(-0.5, -0.18, n_side), np.linspace(0.18, 0.5, n_side)])
    best_sec_snr = 0.0
    best_sec_depth = 0.0
    for c in sec_grid:
        sec_mask = np.abs(phase - c) <= half_dur_phase
        if np.sum(sec_mask) >= 3:
            s_depth = oot_med - float(np.median(detrended_flux[sec_mask]))
            s_snr = (s_depth / oot_mad) * np.sqrt(len(detrended_flux[sec_mask]))
            if s_snr > best_sec_snr:
                best_sec_snr = float(s_snr)
                best_sec_depth = float(s_depth)

    sec_to_prim_ratio = float(best_sec_depth / max(depth, 1e-5)) if depth > 0 else 0.0

    # 3. Stellar rotation / starspot check on raw (undetrended) flux
    ls = LombScargle(time, raw_flux)
    min_f = 1.0 / max(2.0, (time.max() - time.min()) * 0.9)
    max_f = 1.0 / 0.3
    freq, ls_power = ls.autopower(minimum_frequency=min_f, maximum_frequency=max_f, samples_per_peak=5)
    ls_best_idx = int(np.argmax(ls_power))
    rot_period = float(1.0 / freq[ls_best_idx])
    ls_max_power = float(ls_power[ls_best_idx])

    # Check if candidate period sits right on top of P_rot, 0.5*P_rot, or 2*P_rot
    harmonics = [rot_period, 0.5 * rot_period, 2.0 * rot_period]
    rot_match = float(any(abs(period - h) / h < 0.05 for h in harmonics) and ls_max_power > 0.35)

    # Also measure out-of-transit residual ripple relative to transit depth
    oot_std = float(np.std(oot_flux)) if len(oot_flux) > 10 else oot_mad
    oot_wave_ratio = float(oot_std / max(abs(depth), 1e-5))

    # 4. Implied companion radius in Jupiter radii (1 Rsun ~ 9.73 Rjup)
    if star_radius_rsun is not None and depth > 0:
        implied_rjup = float(9.731 * star_radius_rsun * np.sqrt(depth))
    else:
        implied_rjup = -1.0

    tmag_val = float(tmag) if tmag is not None else -1.0
    dur_over_per = float(duration / max(period, 1e-4))

    return {
        "depth": depth,
        "transit_snr": transit_snr,
        "bls_snr": float(bls_snr),
        "bls_sde": float(bls_sde),
        "n_transits": n_transits,
        "n_in_transit": n_in_transit,
        "period_alias_flag": period_alias_flag,
        "odd_even_sigma": odd_even_sigma,
        "odd_even_phase_sigma": odd_even_phase_sigma,
        "secondary_snr": best_sec_snr,
        "sec_to_prim_ratio": sec_to_prim_ratio,
        "rot_period": rot_period,
        "ls_power": ls_max_power,
        "rot_match": rot_match,
        "oot_wave_ratio": oot_wave_ratio,
        "implied_rjup": implied_rjup,
        "dur_over_per": dur_over_per,
        "tmag": tmag_val,
    }


def check_centroid_shift(tic_id, sector, period, t0, duration, ra=None, dec=None):
    """
    Pixel-level difference-image & centroid check against Nearby Eclipsing Binaries (NEBs).
    Uses SPOC TPF when available, otherwise falls back to an 11x11 TESScut FFI cutout
    (critical for faint Tmag > 13.5 stars, including Gaia-only targets by RA/Dec).
    """
    import lightkurve as lk
    from astropy.coordinates import SkyCoord
    from astroquery.mast import Tesscut
    import astropy.units as u

    try:
        tpf = None
        has_coords = (ra is not None and dec is not None
                      and np.isfinite(float(ra)) and np.isfinite(float(dec)))
        if has_coords:
            coord = SkyCoord(float(ra), float(dec), unit=u.deg)
            hduls = Tesscut.get_cutouts(coordinates=coord, size=11, sector=sector)
            if len(hduls) > 0:
                tpf = lk.TessTargetPixelFile(hduls[0])

        if tpf is None:
            is_numeric_tic = str(tic_id).strip().isdigit()
            if is_numeric_tic:
                tpf_search = lk.search_targetpixelfile(f"TIC {tic_id}", sector=sector, author=("SPOC", "TESS-SPOC"))
                if len(tpf_search) > 0:
                    tpf = tpf_search[0].download()

            if tpf is None:
                if is_numeric_tic:
                    cut_search = lk.search_tesscut(f"TIC {tic_id}", sector=sector)
                elif has_coords:
                    cut_search = lk.search_tesscut(SkyCoord(float(ra), float(dec), unit=u.deg), sector=sector)
                else:
                    cut_search = []
                if len(cut_search) > 0:
                    tpf = cut_search[0].download(cutout_size=11)

        if tpf is None:
            return None

        time = np.asarray(tpf.time.value, dtype=np.float64)
        flux_cube = np.asarray(tpf.flux.value, dtype=np.float64)
        valid_frames = np.isfinite(time) & np.all(np.isfinite(flux_cube), axis=(1, 2))
        time = time[valid_frames]
        flux_cube = flux_cube[valid_frames]

        # Per-cadence spatial sky subtraction avoids background ramps swamping faint Tmag>15 dips
        sky = np.percentile(flux_cube, 20, axis=(1, 2))[:, None, None]
        cube_sub = flux_cube - sky

        phase = ((time - t0) / period + 0.5) % 1.0 - 0.5
        dt_tr = np.abs(phase) * period
        half_dur = 0.5 * duration
        in_tr = dt_tr <= half_dur
        local_oot = (dt_tr > max(1.5 * half_dur, 0.08)) & (dt_tr < 0.75)

        diffs = []
        for idx_in in np.where(in_tr)[0]:
            near_oot = local_oot & (np.abs(time - time[idx_in]) < 0.90)
            if np.sum(near_oot) >= 4:
                diffs.append(np.median(cube_sub[near_oot], axis=0) - cube_sub[idx_in])

        # Fall back to global OOT if transits sit right next to sector gaps
        if len(diffs) < 3:
            oot = np.abs(phase) > max(2.0 * half_dur / period, 0.05)
            if np.sum(in_tr) < 3 or np.sum(oot) < 20:
                return None
            diff_img = np.clip(np.nanmedian(cube_sub[oot], axis=0) - np.nanmedian(cube_sub[in_tr], axis=0), 0.0, None)
            snr_img = diff_img
        else:
            stack = np.stack(diffs, axis=0)
            mean_diff = np.mean(stack, axis=0)
            err_diff = np.std(stack, axis=0) / np.sqrt(len(diffs))
            snr_img = np.where(err_diff > 0, np.clip(mean_diff, 0.0, None) / err_diff, 0.0)
            diff_img = np.clip(mean_diff, 0.0, None)

        ny, nx = diff_img.shape
        cx_target, cy_target = (nx - 1) / 2.0, (ny - 1) / 2.0
        if ra is not None and dec is not None and tpf.wcs is not None:
            try:
                tx_a, ty_a = tpf.wcs.world_to_pixel(SkyCoord(float(ra), float(dec), unit=u.deg))
                cx_target, cy_target = float(tx_a), float(ty_a)
            except Exception:
                pass

        diff_sum = float(np.sum(diff_img))
        if diff_sum <= 0 or float(np.max(snr_img)) < 2.0:
            # Difference image has no positive drop signal; do not mislabel corner (0,0) as an NEB
            peak_offset_px = 0.0
            diff_centroid_offset_px = 0.0
        else:
            peak_y, peak_x = np.unravel_index(np.argmax(snr_img), diff_img.shape)
            peak_offset_px = float(np.hypot(peak_x - cx_target, peak_y - cy_target))

            # Flux-weighted centroid inside 5x5 core around target pixel
            y0, y1 = max(0, int(round(cy_target)) - 2), min(ny, int(round(cy_target)) + 3)
            x0, x1 = max(0, int(round(cx_target)) - 2), min(nx, int(round(cx_target)) + 3)
            core = diff_img[y0:y1, x0:x1]
            core_sum = float(np.sum(core))
            if core_sum > 0:
                yy, xx = np.mgrid[y0:y1, x0:x1]
                diff_cx = float(np.sum(xx * core) / core_sum)
                diff_cy = float(np.sum(yy * core) / core_sum)
                diff_centroid_offset_px = float(np.hypot(diff_cx - cx_target, diff_cy - cy_target))
            else:
                diff_centroid_offset_px = 0.0

        # Standard aperture centroid shift
        oot = np.abs(phase) > max(2.0 * half_dur / period, 0.05)
        col_c, row_c = tpf.estimate_centroids(method="moments")
        cx = np.asarray(col_c.value, dtype=np.float64)[valid_frames]
        cy = np.asarray(row_c.value, dtype=np.float64)[valid_frames]
        c_ok = np.isfinite(cx) & np.isfinite(cy)
        if np.sum(in_tr & c_ok) >= 3 and np.sum(oot & c_ok) >= 20:
            dx = np.median(cx[in_tr & c_ok]) - np.median(cx[oot & c_ok])
            dy = np.median(cy[in_tr & c_ok]) - np.median(cy[oot & c_ok])
            shift_px = float(np.hypot(dx, dy))
            se_x = median_abs_deviation(cx[oot & c_ok], scale="normal") * np.sqrt(1.0 / np.sum(in_tr & c_ok) + 1.0 / np.sum(oot & c_ok))
            se_y = median_abs_deviation(cy[oot & c_ok], scale="normal") * np.sqrt(1.0 / np.sum(in_tr & c_ok) + 1.0 / np.sum(oot & c_ok))
            shift_sigma = float(np.hypot(dx / max(se_x, 1e-6), dy / max(se_y, 1e-6)))
        else:
            shift_px, shift_sigma = 0.0, 0.0

        is_neb = (peak_offset_px > 1.5) or (diff_centroid_offset_px > 1.25) or (shift_sigma > 3.5 and shift_px > 0.5)
        return {
            "shift_pixels": shift_px,
            "shift_sigma": shift_sigma,
            "diff_peak_offset_px": peak_offset_px,
            "diff_centroid_offset_px": diff_centroid_offset_px,
            "is_neb": bool(is_neb),
        }
    except Exception:
        return None


def run_triceratops_vetting(tic_id, sectors, time, flux, period, t0, transit_depth):
    """Run TRICERATOPS Bayesian validation to get FPP and NFPP for RNAAS-grade vetting."""
    import lightkurve as lk
    from astropy.coordinates import SkyCoord
    from astroquery.mast import Tesscut
    import astropy.units as u
    import triceratops.triceratops as tr

    phase = ((time - t0) / period + 0.5) % 1.0 - 0.5
    mask = np.abs(phase) < 0.25
    ph_m = phase[mask] * period
    fl_m = flux[mask]

    # Phase-bin long multi-sector curves down to <=160 points so MC sampling stays under ~2 minutes
    if len(ph_m) > 220:
        edges = np.linspace(-0.25 * period, 0.25 * period, 161)
        bx, by, be = [], [], []
        for idx in range(len(edges) - 1):
            in_b = (ph_m >= edges[idx]) & (ph_m < edges[idx + 1]) & np.isfinite(fl_m)
            if np.sum(in_b) >= 2:
                bx.append(0.5 * (edges[idx] + edges[idx + 1]))
                by.append(float(np.median(fl_m[in_b])))
                be.append(float(median_abs_deviation(fl_m[in_b], scale="normal") / np.sqrt(np.sum(in_b))))
        t_eval = np.asarray(bx, dtype=np.float64)
        f_eval = np.asarray(by, dtype=np.float64)
        pos_be = [e for e in be if np.isfinite(e) and e > 0]
        err_eval = float(np.median(pos_be)) if pos_be else float(median_abs_deviation(flux, scale="normal"))
    else:
        t_eval = ph_m
        f_eval = fl_m
        err_eval = float(median_abs_deviation(flux, scale="normal"))

    dt = float(np.median(np.diff(np.sort(time))))
    sec_list = [int(s) for s in sectors]
    orig_search = lk.search_tesscut
    try:
        lk.search_tesscut = lambda *a, **kw: []
        target = tr.target(ID=int(tic_id), sectors=sec_list)
    finally:
        lk.search_tesscut = orig_search

    # Populate pixel coords and 3x3 aperture depths directly via Tesscut (avoids MAST Portal hangs)
    if getattr(target, "stars", None) is not None and len(target.stars) > 0:
        coord0 = SkyCoord(float(target.stars["ra"].iloc[0]), float(target.stars["dec"].iloc[0]), unit=u.deg)
        star_coords = SkyCoord(target.stars["ra"].values, target.stars["dec"].values, unit=u.deg)
        pix_list, ap_list = [], []
        for sec in sec_list:
            hduls = Tesscut.get_cutouts(coordinates=coord0, size=11, sector=sec)
            if not hduls:
                continue
            tpf = lk.TessTargetPixelFile(hduls[0])
            sx, sy = tpf.wcs.world_to_pixel(star_coords)
            pix_list.append(np.column_stack([tpf.column + sx, tpf.row + sy]))
            tx, ty = tpf.wcs.world_to_pixel(coord0)
            iy, ix = int(round(float(ty))), int(round(float(tx)))
            ap_list.append(np.array([[tpf.column + ix + dx, tpf.row + iy + dy] for dx in (-1, 0, 1) for dy in (-1, 0, 1)]))
        if pix_list:
            target.pix_coords = pix_list
            target.calc_depths(tdepth=float(transit_depth), all_ap_pixels=ap_list)

    target.calc_probs(
        time=t_eval,
        flux_0=f_eval,
        flux_err_0=err_eval,
        P_orb=float(period),
        exptime=max(dt, 0.00139),
        N=250000,
        verbose=0,
    )
    return {
        "FPP": float(target.FPP),
        "NFPP": float(target.NFPP),
        "probs": target.probs,
    }


def passes_hard_vetting(m):
    """Basic physical sanity gates before trusting any CNN score."""
    if m["n_transits"] < 2 or m["n_in_transit"] < 5:
        return False, "too_few_transits"
    if m["depth"] <= 0.0002 or m["transit_snr"] < 5.0:
        return False, "low_snr"
    if m.get("period_alias_flag", 0.0) > 0.5:
        return False, "period_alias"
    if m["odd_even_sigma"] > 3.5:
        return False, "odd_even_mismatch"
    if m.get("odd_even_phase_sigma", 0.0) > 0.55:
        return False, "eccentric_half_period_eb"
    if (m["secondary_snr"] > 4.0 and m["sec_to_prim_ratio"] > 0.25) or (m["secondary_snr"] > 6.5 and m["sec_to_prim_ratio"] > 0.08):
        return False, "secondary_eclipse"
    if m["rot_match"] > 0.5 and m["oot_wave_ratio"] > 0.4:
        return False, "rotation_spot_harmonic"
    if m["implied_rjup"] > 2.5:
        return False, "companion_too_large"
    return True, "ok"


def check_tglc_psf_aper_conservation(fits_path, period, t0, duration):
    """
    Catch TGLC sub-pixel PSF/pointing dipoles and background spikes by checking that a
    PSF dip is also visible in cal_aper_flux and is not driven by a background excursion.
    Returns (is_ok, reason, stats_dict).
    """
    from pathlib import Path
    from astropy.io import fits
    from wotan import flatten

    if not fits_path or not Path(fits_path).exists():
        return True, "no_fits", {}

    try:
        with fits.open(fits_path, memmap=False) as hdul:
            d = hdul[1].data
            cols = d.columns.names
            if not all(c in cols for c in ("time", "cal_psf_flux", "cal_aper_flux")):
                return True, "missing_cols", {}
            q = (d["TESS_flags"] == 0) & (d["TGLC_flags"] == 0) if ("TESS_flags" in cols and "TGLC_flags" in cols) else np.ones(len(d["time"]), dtype=bool)
            tm = np.asarray(d["time"][q], dtype=np.float64)
            fp = np.asarray(d["cal_psf_flux"][q], dtype=np.float64)
            fa = np.asarray(d["cal_aper_flux"][q], dtype=np.float64)
            bg = np.asarray(d["background"][q], dtype=np.float64) if "background" in cols else None

        ok = np.isfinite(tm) & np.isfinite(fp) & np.isfinite(fa) & (fp > 0) & (fa > 0)
        if np.sum(ok) < 100:
            return True, "too_few_pts", {}
        tm, fp, fa = tm[ok], fp[ok], fa[ok]
        bg = bg[ok] if bg is not None else None

        ph = ((tm - t0) / period + 0.5) % 1.0 - 0.5
        mi = np.abs(ph) * period <= 0.5 * duration
        if np.sum(mi) < 4 or np.sum(~mi) < 30:
            return True, "too_few_in_transit", {}

        def _dip_snr(arr):
            med_all = float(np.nanmedian(arr))
            if not np.isfinite(med_all) or med_all <= 0:
                return 0.0, 0.0
            det = flatten(tm, arr / med_all, window_length=0.75, method="biweight", break_tolerance=0.5)
            good = np.isfinite(det)
            m_in = mi & good
            m_oot = (~mi) & good
            if np.sum(m_in) < 3 or np.sum(m_oot) < 20:
                return 0.0, 0.0
            dp = 1.0 - float(np.median(det[m_in]))
            mad = max(float(median_abs_deviation(det[m_oot], scale="normal")), 1e-5)
            return dp, (dp / mad) * float(np.sqrt(np.sum(m_in)))

        dp_psf, sn_psf = _dip_snr(fp)
        dp_ap, sn_ap = _dip_snr(fa)
        dp_bg, sn_bg = _dip_snr(bg) if (bg is not None and np.all(np.isfinite(bg))) else (0.0, 0.0)
        stats = {
            "dp_psf": dp_psf, "sn_psf": sn_psf,
            "dp_ap": dp_ap, "sn_ap": sn_ap,
            "dp_bg": dp_bg, "sn_bg": sn_bg,
            "ap_psf_ratio": dp_ap / max(dp_psf, 1e-6),
        }
        if abs(dp_bg) > 0.03 and abs(sn_bg) > 10.0:
            return False, "sky_scattered_light_artifact", stats
        if sn_psf >= 5.0 and dp_psf > 0.002 and (dp_ap / max(dp_psf, 1e-6)) < 0.18 and sn_ap < 2.0:
            return False, "psf_dipole_artifact", stats
        return True, "ok", stats
    except Exception:
        return True, "check_error", {}
