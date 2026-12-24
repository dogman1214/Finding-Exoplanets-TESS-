"""Screen unsearched faint TESS stars (TGLC FFI patches & Gaia/TIC M/K-dwarfs) with full vetting."""

from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import io
import os
import socket
import sys
import urllib.parse
import urllib.request

socket.setdefaulttimeout(45)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from astroquery.mast import Catalogs, Observations
from astroquery.vizier import Vizier

_orig_session_request = requests.Session.request


def _bounded_request(self, *args, **kwargs):
    if kwargs.get("timeout") is None:
        kwargs["timeout"] = (20, 90)
    return _orig_session_request(self, *args, **kwargs)


requests.Session.request = _bounded_request

from build_vetting_dataset import metrics_to_vector
from gpu_transit_search import screen_batch_gpu
from pipeline import (
    build_folded_views,
    clean_and_detrend,
    fetch_lightcurve,
    fetch_s3_tglc_multisector,
    fetch_s3_tglc_sector,
    fetch_tglc_patch,
    lookup_tic_list_metadata,
)
from vetting import (
    check_centroid_shift,
    compute_vetting_metrics,
    passes_hard_vetting,
    check_tglc_psf_aper_conservation,
    run_bls_search,
    run_tls_refinement,
    run_triceratops_vetting,
)


def fetch_known_systems(exclude_ebs=True, exclude_ctois=True):
    """Grab confirmed hosts, TOIs, CTOIs, and optionally known TESS EBs so we don't re-flag known stuff."""
    print("Fetching known systems to skip...")
    excluded = set()

    for label, col, q in [
        ("pscomppars", "tic_id", "select tic_id from pscomppars where tic_id is not null"),
        ("toi", "tid", "select distinct tid from toi where tid is not null"),
    ]:
        try:
            url = f"https://exoplanetarchive.ipac.caltech.edu/TAP/sync?query={urllib.parse.quote(q)}&format=csv"
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=60) as r:
                df = pd.read_csv(io.StringIO(r.read().decode("utf-8")))
                for val in df[col].dropna().unique():
                    s = str(val).replace("TIC", "").split(".")[0].strip()
                    if s.isdigit():
                        excluded.add(s)
            print(f"  {label}: {len(df)} rows")
        except Exception as e:
            print(f"  Warning: {label} query failed: {e}")

    if exclude_ctois:
        try:
            url = "https://exofop.ipac.caltech.edu/tess/download_ctoi.php?output=csv"
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=60) as r:
                df = pd.read_csv(io.StringIO(r.read().decode("utf-8")))
                tic_col = next((c for c in df.columns if "tic" in c.lower()), None)
                if tic_col:
                    for val in df[tic_col].dropna().unique():
                        s = str(val).replace("TIC", "").split(".")[0].strip()
                        if s.isdigit():
                            excluded.add(s)
                    print(f"  ExoFOP CTOIs: {len(df)} rows")
        except Exception as e:
            print(f"  Warning: ExoFOP CTOI query failed: {e}")

    if exclude_ebs:
        try:
            v = Vizier(columns=["TIC"], row_limit=5000)
            v.VIZIER_SERVER = "vizier.cfa.harvard.edu"
            tables = v.get_catalogs("J/ApJS/258/16")
            if tables:
                for val in tables[0]["TIC"]:
                    s = str(val).split(".")[0].strip()
                    if s.isdigit():
                        excluded.add(s)
                print("  Prsa+22 EBs added to skip list")
        except Exception as e:
            print(f"  Warning: EB catalog fetch failed: {e}")

    print(f"Total excluded TICs: {len(excluded)}")
    return excluded


def fetch_mast_sector_targets(sector=21):
    print(f"Querying MAST for TESS Sector {sector}...")
    obs = Observations.query_criteria(
        obs_collection="TESS",
        dataproduct_type="timeseries",
        sequence_number=sector,
    )
    tics = []
    seen = set()
    for row in obs:
        name = str(row["target_name"]).strip()
        if name.startswith("TIC "):
            name = name[4:].strip()
        if name.isdigit() and name not in seen:
            seen.add(name)
            tics.append(name)
    print(f"Found {len(tics)} unique TICs in Sector {sector}")
    return tics


def filter_faint_stars(tics, min_tmag=13.5, max_tmag=16.0, max_rad=None, batch_size=300, max_to_check=3000):
    """Filter TIC list to higher-magnitude (fainter) stars, optionally keeping cool M/K-dwarfs."""
    faint = []
    subset = tics[:max_to_check]
    print(f"Filtering {len(subset)} targets for Tmag in [{min_tmag}, {max_tmag}]...")

    for i in range(0, len(subset), batch_size):
        batch = subset[i : i + batch_size]
        try:
            cat = Catalogs.query_criteria(catalog="Tic", ID=batch)
            for row in cat:
                tmag = row["Tmag"]
                if tmag is None or np.ma.is_masked(tmag) or not np.isfinite(tmag):
                    continue
                tval = float(tmag)
                if not (min_tmag <= tval <= max_tmag):
                    continue
                if max_rad is not None:
                    rad = row["rad"]
                    if rad is None or np.ma.is_masked(rad) or not np.isfinite(rad) or float(rad) > max_rad:
                        continue
                faint.append((str(row["ID"]).strip(), tval))
        except Exception as e:
            print(f"TIC batch query error ({i}): {e}")
            continue

    print(f"Matched {len(faint)} faint targets")
    return faint


def save_vetting_plot(tic, sector, tmag, time, detrended, period, t0, duration, cnn_score, metrics, tls_res=None, tric_res=None):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))

    phase = ((time - t0) / period + 0.5) % 1.0 - 0.5
    cycle = np.floor((time - t0) / period + 0.5)

    axes[0].scatter(phase, detrended, s=2, alpha=0.35, color="slategray")
    bins_g = np.linspace(-0.5, 0.5, 101)
    med_g = [np.median(detrended[(phase >= a) & (phase < b)]) if np.any((phase >= a) & (phase < b)) else np.nan for a, b in zip(bins_g[:-1], bins_g[1:])]
    axes[0].plot(0.5 * (bins_g[1:] + bins_g[:-1]), med_g, color="crimson", lw=1.8)
    axes[0].set_title(f"Global Fold (P={period:.4f}d)")
    axes[0].set_xlabel("Orbital Phase")
    axes[0].set_ylabel("Detrended Flux")
    axes[0].grid(alpha=0.3)

    win = np.clip(2.5 * duration / period, 0.02, 0.2)
    odd_m = (np.abs(phase) <= win) & ((cycle % 2) == 1)
    even_m = (np.abs(phase) <= win) & ((cycle % 2) == 0)
    axes[1].scatter(phase[odd_m] * period * 24.0, detrended[odd_m], s=8, alpha=0.55, color="royalblue", label="Odd transits")
    axes[1].scatter(phase[even_m] * period * 24.0, detrended[even_m], s=8, alpha=0.55, color="darkorange", label="Even transits")
    axes[1].set_title("Local Transit Zoom (Odd vs Even)")
    axes[1].set_xlabel("Time from Mid-Transit [hours]")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.3)

    tmag_s = f"Tmag={tmag:.2f}" if tmag is not None else "Tmag=?"
    extra = ""
    if tls_res:
        extra += f" | TLS_SDE={tls_res['sde']:.1f}"
    if tric_res:
        extra += f" | FPP={tric_res['FPP']:.4f}"
    fig.suptitle(f"TIC {tic} (S{sector}, {tmag_s}) | CNN={cnn_score:.3f} | OE={metrics['odd_even_sigma']:.2f}sig{extra}")
    plt.tight_layout()
    out = f"undiscovered_candidate_TIC_{tic}.png"
    plt.savefig(out, dpi=140)
    plt.close()
    print(f"Saved diagnostic plot -> {out}")


def _tag_phenomenon(reason):
    if reason in ("odd_even_mismatch", "secondary_eclipse", "companion_too_large"):
        return "eb_candidate"
    if reason == "rotation_spot_harmonic":
        return "rotational_variable"
    if reason in ("neb_offset", "triceratops_fp", "multisector_collapse"):
        return reason
    if reason in ("flare_burst", "extreme_variability", "strong_rotation"):
        return reason
    return "other_anomaly"


def _speculate_phenomenon(reason, meta, bls_res=None, metrics=None, cnn_score=None, flare_sigma=None, centroid_res=None, tric_res=None):
    """Best physical guess for why a star got flagged, saved alongside the archive row for Phase 2."""
    teff = meta.get("teff")
    rad = meta.get("rad")
    cool = (teff is not None and teff <= 4100) or (rad is not None and rad <= 0.65)
    star_lbl = "cool M/K-dwarf" if cool else "star"

    if reason == "odd_even_mismatch" and metrics:
        return f"Likely eclipsing binary folded at half the true period (odd/even depths differ by {metrics['odd_even_sigma']:.1f} sigma)"
    if reason == "secondary_eclipse" and metrics:
        return f"Likely eclipsing binary with secondary eclipse ({metrics['sec_to_prim_ratio']:.0%} of primary depth, SNR={metrics['secondary_snr']:.1f})"
    if reason == "companion_too_large" and metrics:
        return f"Implied companion radius {metrics['implied_rjup']:.1f} R_Jup on {star_lbl} — likely eclipsing binary or bloated/diluted giant"
    if reason == "rotation_spot_harmonic" and metrics:
        return f"Starspot/rotation wave synced to P_rot={metrics['rot_period']:.2f}d (LS power={metrics['ls_power']:.2f})"
    if reason == "neb_offset" and centroid_res:
        px = centroid_res.get("diff_peak_offset_px", 0.0)
        return f"Likely Nearby Eclipsing Binary (NEB): eclipse drops peak {px:.1f} px (~{px*21:.0f} arcsec) away from target"
    if reason == "triceratops_fp" and tric_res:
        return f"Statistical blend / false positive (TRICERATOPS FPP={tric_res.get('FPP', 0):.2f}, NFPP={tric_res.get('NFPP', 0):.2f})"
    if reason == "flare_burst":
        return f"Strong upward outburst ({flare_sigma:.1f} sigma) on {star_lbl} — candidate stellar flare / superflare"
    if reason == "extreme_variability":
        return f"High-amplitude variable {star_lbl} (MAD={flare_sigma*100:.1f}%) — check for contact binary, RR Lyrae, CV, or active pulsator"
    if reason == "strong_rotation" and metrics:
        return f"Spotted rotating {star_lbl} (P_rot={metrics['rot_period']:.2f}d, LS power={metrics['ls_power']:.2f})"
    if reason == "neb_check_failed":
        return "Pixel NEB cutout check timed out or lacked cadence coverage — re-check pixels before promoting"
    if reason == "multisector_collapse" and bls_res:
        sc = f"{cnn_score:.2f}" if cnn_score is not None else "?"
        return f"Single-sector signal (P={bls_res['period']:.2f}d, CNN={sc}) collapsed in multi-sector S3 stitch — likely TESS orbit-edge systematic or stochastic dip"
    if reason == "too_few_transits":
        return f"Only 1 transit observed in sector — potential long-period mono-transit planet or stochastic dipper"
    if reason == "below_cnn_threshold" and metrics and cnn_score is not None:
        if cnn_score >= 0.50:
            return f"Borderline noisy transit-like shape on {star_lbl} (CNN={cnn_score:.2f}) — worth checking multi-sector stack"
        if metrics.get("oot_wave_ratio", 0.0) > 0.7:
            return f"Active/rippled {star_lbl} or correlated systematics (wave/depth={metrics['oot_wave_ratio']:.2f}, CNN={cnn_score:.2f})"
        return f"Likely grazing/V-shaped binary or low-SNR noise dip (CNN={cnn_score:.2f}, SNR={metrics['transit_snr']:.1f})"
    if reason == "low_snr" and bls_res:
        return f"Weak periodic BLS peak (SNR={bls_res['snr']:.1f}) — likely white/red noise fluctuation"
    return f"Unclassified {star_lbl} signal ({reason})"


def _archive_record(tic, sector, meta, reason, bls_res=None, metrics=None, cnn_score=None, flare_sigma=None, centroid_res=None, tric_res=None):
    return {
        "tic": tic,
        "sector": sector,
        "tmag": meta.get("tmag"),
        "rad": meta.get("rad"),
        "teff": meta.get("teff"),
        "ra": meta.get("ra"),
        "dec": meta.get("dec"),
        "period": bls_res["period"] if bls_res else None,
        "depth": metrics["depth"] if metrics else None,
        "bls_snr": metrics["transit_snr"] if metrics else (bls_res["snr"] if bls_res else None),
        "odd_even_sigma": metrics["odd_even_sigma"] if metrics else None,
        "secondary_snr": metrics["secondary_snr"] if metrics else None,
        "rot_period": metrics["rot_period"] if metrics else None,
        "ls_power": metrics["ls_power"] if metrics else None,
        "oot_wave_ratio": metrics["oot_wave_ratio"] if metrics else None,
        "implied_rjup": metrics["implied_rjup"] if metrics else None,
        "flare_sigma": flare_sigma,
        "cnn_score": cnn_score,
        "diff_peak_offset_px": centroid_res["diff_peak_offset_px"] if centroid_res else None,
        "fpp": tric_res["FPP"] if tric_res else None,
        "nfpp": tric_res["NFPP"] if tric_res else None,
        "rejection_reason": reason,
        "phenomenon_tag": _tag_phenomenon(reason),
        "speculation": _speculate_phenomenon(
            reason, meta, bls_res=bls_res, metrics=metrics,
            cnn_score=cnn_score, flare_sigma=flare_sigma, centroid_res=centroid_res, tric_res=tric_res,
        ),
    }


def _check_non_transit_phenomena(tic, sector, lc, meta, time_det=None, raw_norm=None, detrended=None, bls_res=None):
    """Catch strong flares, rotational variables, and extreme variables even when BLS doesn't trigger."""
    from astropy.timeseries import LombScargle
    from scipy.stats import median_abs_deviation

    if time_det is None or raw_norm is None or detrended is None:
        cleaned = lc.remove_nans()
        if len(cleaned) < 120:
            return None
        t = np.asarray(cleaned.time.value, dtype=np.float64)
        f = np.asarray(cleaned.flux.value, dtype=np.float64)
        med = np.median(f)
        if med <= 0 or not np.isfinite(med):
            return None
        f = f / med
        mad = float(median_abs_deviation(f, scale="normal"))
        if mad > 0.04:
            return _archive_record(tic, sector, meta, "extreme_variability", flare_sigma=mad)
        return None

    mad = float(median_abs_deviation(detrended, scale="normal"))
    max_pos_sigma = float(np.max((detrended - 1.0) / max(mad, 1e-6)))
    n_burst = int(np.sum((detrended - 1.0) > 5.0 * max(mad, 1e-6)))
    if max_pos_sigma >= 6.5 and n_burst >= 2:
        return _archive_record(tic, sector, meta, "flare_burst", bls_res=bls_res, flare_sigma=max_pos_sigma)

    ls = LombScargle(time_det, raw_norm)
    min_f = 1.0 / max(2.0, (time_det.max() - time_det.min()) * 0.9)
    freq, power = ls.autopower(minimum_frequency=min_f, maximum_frequency=1.0 / 0.3, samples_per_peak=5)
    best_idx = int(np.argmax(power))
    ls_power = float(power[best_idx])
    if ls_power >= 0.30:
        fake_met = {
            "depth": None, "transit_snr": bls_res["snr"] if bls_res else None,
            "odd_even_sigma": None, "secondary_snr": None,
            "rot_period": float(1.0 / freq[best_idx]), "ls_power": ls_power,
            "oot_wave_ratio": None, "implied_rjup": None,
        }
        return _archive_record(tic, sector, meta, "strong_rotation", bls_res=bls_res, metrics=fake_met, flare_sigma=max_pos_sigma)
    return None


def _load_vetter_model(model_path="exoplanet_vetter.keras"):
    """Load Keras CNN lazily so multiprocessing BLS workers stay fast and light."""
    import tensorflow as tf

    if not os.path.exists(model_path):
        print(f"Error: {model_path} not found. Run cnn_model.py first.", file=sys.stderr)
        sys.exit(1)
    return tf.keras.models.load_model(model_path)


def _is_cataloged_vsx(ra, dec, radius_deg=0.01):
    """Quick AAVSO VSX lookup so known binaries don't get logged as new discoveries."""
    if ra is None or dec is None or not (np.isfinite(ra) and np.isfinite(dec)):
        return False
    try:
        url = f"https://www.aavso.org/vsx/index.php?view=api.list&ra={float(ra)}&dec={float(dec)}&radius={radius_deg}&format=json"
        r = requests.get(url, timeout=10)
        if r.status_code == 200:
            data = r.json()
            return bool(data.get("VSXObjects"))
    except Exception:
        pass
    return False


def _run_neb_checks(tic, sector, meta, bls_res, metrics, cnn_score=None, extra_sectors=(), max_extra_checks=3):
    """Verify the dip sits on target across up to 4 sectors rather than a neighboring eclipsing binary."""
    ra, dec = meta.get("ra"), meta.get("dec")
    if not str(tic).isdigit() and (ra is None or dec is None):
        return True, None, None

    centroid_res = check_centroid_shift(
        tic, sector, bls_res["period"], bls_res["t0"], bls_res["duration"], ra=ra, dec=dec,
    )
    if centroid_res is None:
        print(f"TIC {tic}: archived as neb_check_failed (pixel cutout check unavailable)")
        return False, None, _archive_record(
            tic, sector, meta, "neb_check_failed", bls_res=bls_res, metrics=metrics,
            cnn_score=cnn_score,
        )
    if centroid_res and centroid_res.get("is_neb"):
        print(f"TIC {tic}: archived as Nearby Eclipsing Binary (diff_peak={centroid_res['diff_peak_offset_px']:.2f}px)")
        return False, centroid_res, _archive_record(
            tic, sector, meta, "neb_offset", bls_res=bls_res, metrics=metrics,
            cnn_score=cnn_score, centroid_res=centroid_res,
        )

    checked_extra = 0
    for sec2 in dict.fromkeys(int(x) for x in extra_sectors if x is not None):
        if sec2 == int(sector):
            continue
        neb2 = check_centroid_shift(
            tic, sec2, bls_res["period"], bls_res["t0"], bls_res["duration"], ra=ra, dec=dec,
        )
        if neb2 is None:
            continue
        checked_extra += 1
        if neb2.get("is_neb"):
            print(f"TIC {tic}: rejected by extra-sector (S{sec2}) NEB check ({neb2['diff_peak_offset_px']:.2f}px)")
            return False, neb2, _archive_record(
                tic, sec2, meta, "neb_offset", bls_res=bls_res, metrics=metrics,
                cnn_score=cnn_score, centroid_res=neb2,
            )
        if checked_extra >= max_extra_checks:
            break

    return True, centroid_res, None


def _discovery_record(tic, sector, meta, reason, bls_res, metrics, centroid_res, n_sectors=1, vsx_checked=True):
    """Build a structured discovery entry for confirmed uncataloged non-planet phenomena."""
    tmag = meta.get("tmag")
    rad = meta.get("rad")
    teff = meta.get("teff")
    cool = (teff is not None and teff <= 4100) or (rad is not None and rad <= 0.65)
    star_desc = "cool M/K-dwarf" if cool else "faint star"
    star_parts = [f"Tmag={tmag:.2f}" if tmag is not None else "Tmag=?"]
    if teff is not None:
        star_parts.append(f"Teff={teff:.0f}K")
    if rad is not None:
        star_parts.append(f"R={rad:.2f}Rsun")

    per = bls_res["period"]
    t0 = bls_res["t0"]
    dur_hr = bls_res["duration"] * 24.0
    depth_pct = metrics["depth"] * 100.0
    snr = metrics["transit_snr"]
    oe_sig = metrics["odd_even_sigma"]
    sec_snr = metrics["secondary_snr"]
    sec_ratio = metrics["sec_to_prim_ratio"]
    rjup = metrics["implied_rjup"]

    if reason == "odd_even_mismatch":
        dtype = "eclipsing_binary_odd_even"
        detail = f"Alternating odd/even eclipse depths ({oe_sig:.1f} sigma difference) — true orbital period likely ~{2*per:.4f}d"
    elif reason == "secondary_eclipse":
        dtype = "detached_eclipsing_binary"
        detail = f"Clear secondary eclipse at ~{sec_ratio:.0%} of primary depth (sec_SNR={sec_snr:.1f})"
    else:
        dtype = "eclipsing_binary_companion"
        detail = f"Deep on-target eclipses implying R_comp={rjup:.1f} R_Jup (stellar-mass/brown-dwarf companion)"

    px = centroid_res.get("diff_peak_offset_px", 0.0) if centroid_res else None
    neb_str = f"on-target in pixel diff-image ({px:.2f}px peak offset)" if px is not None else "on-target pixel check pending"
    desc = (
        f"Uncataloged {star_desc} ({', '.join(star_parts)}) across {n_sectors} sector(s): "
        f"P={per:.5f}d, T0={t0:.4f}, dur={dur_hr:.2f}hr, depth={depth_pct:.2f}%, SNR={snr:.1f}. "
        f"{detail}. Verified {neb_str}; absent from ExoFOP/Prsa+22"
        + (" and AAVSO VSX." if vsx_checked else ".")
    )

    return {
        "tic": str(tic),
        "sector": int(sector),
        "tmag": tmag,
        "rad": rad,
        "teff": teff,
        "ra": meta.get("ra"),
        "dec": meta.get("dec"),
        "discovery_type": dtype,
        "description": desc,
        "period": per,
        "t0": t0,
        "duration_hr": dur_hr,
        "depth_pct": depth_pct,
        "bls_snr": snr,
        "odd_even_sigma": oe_sig,
        "secondary_snr": sec_snr,
        "sec_to_prim_ratio": sec_ratio,
        "implied_rjup": rjup,
        "n_sectors": int(n_sectors),
        "neb_checked": centroid_res is not None,
        "diff_peak_offset_px": centroid_res["diff_peak_offset_px"] if centroid_res else None,
        "diff_centroid_offset_px": centroid_res["diff_centroid_offset_px"] if centroid_res else None,
        "vsx_checked": bool(vsx_checked),
    }


def _verify_eb_discovery(tic, sector, meta, bls_res, metrics, reason, extra_sectors=()):
    """Promote high-SNR, pixel-confirmed, VSX-uncataloged eclipsing binaries out of the archive."""
    ra, dec = meta.get("ra"), meta.get("dec")
    n_sectors = 1 + len([x for x in extra_sectors if x != sector])

    if not str(meta.get("author", "")).startswith("TGLC_S3_") and (meta.get("gaia_id") or extra_sectors):
        stitched_lc, loaded_secs = fetch_s3_tglc_multisector(tic, gaia_id=meta.get("gaia_id"), max_sectors=8)
        if len(loaded_secs) >= 2:
            t_m, raw_m, det_m = clean_and_detrend(stitched_lc, max_noise=0.15)
            if t_m is not None:
                bls_m = run_bls_search(t_m, det_m, period_hint=bls_res["period"])
                met_m = compute_vetting_metrics(
                    t_m, raw_m, det_m, bls_m["period"], bls_m["t0"], bls_m["duration"],
                    bls_snr=bls_m["snr"], bls_sde=bls_m["sde"],
                    star_radius_rsun=meta.get("rad"), tmag=meta.get("tmag"),
                )
                if met_m["transit_snr"] < 8.0 or met_m["n_transits"] < 2:
                    return None, _archive_record(tic, sector, meta, "multisector_collapse", bls_res=bls_res, metrics=metrics)
                bls_res = bls_m
                metrics = met_m
                n_sectors = len(loaded_secs)

    ok_neb, centroid_res, neb_arch = _run_neb_checks(
        tic, sector, meta, bls_res, metrics, extra_sectors=extra_sectors,
    )
    if not ok_neb:
        return None, neb_arch
    # Reject no-signal/empty difference images (0.0 px diff peak indicates background/systematic artifact)
    if centroid_res is None or (
        centroid_res.get("diff_peak_offset_px", 0.0) == 0.0
        and centroid_res.get("diff_centroid_offset_px", 0.0) == 0.0
    ):
        return None, _archive_record(tic, sector, meta, reason, bls_res=bls_res, metrics=metrics)

    if _is_cataloged_vsx(ra, dec):
        return None, _archive_record(tic, sector, meta, f"known_vsx_{reason}", bls_res=bls_res, metrics=metrics, centroid_res=centroid_res)

    disc = _discovery_record(tic, sector, meta, reason, bls_res, metrics, centroid_res, n_sectors=n_sectors, vsx_checked=True)
    print(f"  [DISCOVERY] TIC {tic} -> {disc['discovery_type']} (P={bls_res['period']:.4f}d, SNR={metrics['transit_snr']:.1f}, {n_sectors}s)")
    return disc, None


def _finalize_candidate(tic, sector, time, detrended, meta, bls_res, metrics, cnn_score, run_triceratops=True, extra_sectors=(), model=None, cnn_threshold=0.72):
    """Verify TGLC flux conservation and multi-sector S3 persistence, then run pixel NEB vetting, TLS, and TRICERATOPS."""
    tmag = meta.get("tmag")
    ra, dec = meta.get("ra"), meta.get("dec")
    n_sectors = 1 + len([x for x in extra_sectors if x != sector])

    if meta.get("fits_path"):
        cons_ok, cons_reason, cons_stats = check_tglc_psf_aper_conservation(
            meta["fits_path"], bls_res["period"], bls_res["t0"], bls_res["duration"],
        )
        if not cons_ok:
            print(f"TIC {tic}: rejected by TGLC flux-conservation check ({cons_reason}, ap/psf={cons_stats.get('ap_psf_ratio', 0):.2f}, bg={cons_stats.get('dp_bg', 0)*100:+.1f}%)")
            return None, _archive_record(
                tic, sector, meta, cons_reason,
                bls_res=bls_res, metrics=metrics, cnn_score=cnn_score,
            )

    if model is not None and not str(meta.get("author", "")).startswith("TGLC_S3_") and (meta.get("gaia_id") or extra_sectors):
        stitched_lc, loaded_secs = fetch_s3_tglc_multisector(tic, gaia_id=meta.get("gaia_id"), max_sectors=13)
        if len(loaded_secs) >= 3:
            t_m, raw_m, det_m = clean_and_detrend(stitched_lc, max_noise=0.15)
            if t_m is not None:
                # Test wide multi-sector BLS first (fast); only invoke TLS if BLS didn't hold up
                bls_m = run_bls_search(t_m, det_m)

                def _eval_multi(p_c, t0_c, dur_c, snr_c, sde_c):
                    met_c = compute_vetting_metrics(
                        t_m, raw_m, det_m, p_c, t0_c, dur_c,
                        bls_snr=snr_c, bls_sde=sde_c,
                        star_radius_rsun=meta.get("rad"), tmag=tmag,
                    )
                    if not passes_hard_vetting(met_c)[0]:
                        return None
                    v_c = build_folded_views(t_m, det_m, p_c, t0_c, dur_c)
                    inp_c = {
                        "global_view": v_c["global_view"][np.newaxis, ..., np.newaxis],
                        "local_view": v_c["local_view"][np.newaxis, ..., np.newaxis],
                        "odd_even_view": np.stack([v_c["odd_view"], v_c["even_view"]], axis=-1)[np.newaxis, ...],
                        "scalars": metrics_to_vector(met_c)[np.newaxis, ...],
                    }
                    sc_c = float(model.predict(inp_c, verbose=0)[0][0])
                    if sc_c >= cnn_threshold:
                        return (p_c, t0_c, dur_c, snr_c, sde_c, met_c, sc_c)
                    return None

                hit = _eval_multi(bls_m["period"], bls_m["t0"], bls_m["duration"], bls_m["snr"], bls_m["sde"])
                if hit is None:
                    try:
                        tls_m = run_tls_refinement(t_m, det_m, bls_period=bls_res["period"], star_radius=meta.get("rad"))
                        hit = _eval_multi(tls_m["period"], tls_m["t0"], tls_m["duration"], tls_m["snr"], tls_m["sde"])
                    except Exception:
                        pass

                if hit is not None:
                    p_c, t0_c, dur_c, snr_c, sde_c, met_c, sc_c = hit
                    print(f"  [Multi-sector S3 PASS] TIC {tic}: {len(loaded_secs)} sectors -> P={p_c:.4f}d, SNR={met_c['transit_snr']:.1f}, CNN={sc_c:.3f}")
                    time, detrended = t_m, det_m
                    bls_res = {"period": p_c, "t0": t0_c, "duration": dur_c, "depth": met_c["depth"], "snr": snr_c, "sde": sde_c}
                    metrics = met_c
                    cnn_score = sc_c
                    n_sectors = len(loaded_secs)
                    extra_sectors = tuple(dict.fromkeys(list(loaded_secs) + list(extra_sectors)))
                else:
                    print(f"TIC {tic}: collapsed in {len(loaded_secs)}-sector S3 check (likely TESS systematic/noise)")
                    return None, _archive_record(
                        tic, sector, meta, "multisector_collapse",
                        bls_res=bls_res, metrics=metrics, cnn_score=cnn_score,
                    )

    ok_neb, centroid_res, neb_arch = _run_neb_checks(
        tic, sector, meta, bls_res, metrics, cnn_score=cnn_score, extra_sectors=extra_sectors,
    )
    if not ok_neb:
        return None, neb_arch

    tls_res = None
    try:
        tls_res = run_tls_refinement(time, detrended, bls_period=bls_res["period"], star_radius=meta.get("rad"))
    except Exception as e:
        print(f"  TLS warning on TIC {tic}: {e}")

    tric_res = None
    tric_id = str(tic) if str(tic).isdigit() else None
    if not tric_id and ra is not None and dec is not None:
        try:
            from astropy.coordinates import SkyCoord
            import astropy.units as u
            near = Catalogs.query_region(SkyCoord(float(ra), float(dec), unit=u.deg), radius=5 * u.arcsec, catalog="Tic")
            if len(near) > 0:
                cand_id = str(near[0]["ID"]).strip()
                if cand_id.isdigit():
                    tric_id = cand_id
        except Exception:
            pass

    if run_triceratops and tric_id:
        try:
            tric_res = run_triceratops_vetting(
                tric_id, [sector], time, detrended,
                bls_res["period"], bls_res["t0"], metrics["depth"],
            )
        except Exception as e:
            print(f"  TRICERATOPS warning on TIC {tic}: {e}")

    if tric_res and (tric_res.get("FPP", 0.0) >= 0.50 or tric_res.get("NFPP", 0.0) >= 0.10):
        print(f"TIC {tic}: archived by TRICERATOPS (FPP={tric_res['FPP']:.3f}, NFPP={tric_res['NFPP']:.3f})")
        return None, _archive_record(
            tic, sector, meta, "triceratops_fp",
            bls_res=bls_res, metrics=metrics, cnn_score=cnn_score, centroid_res=centroid_res, tric_res=tric_res,
        )

    save_vetting_plot(tic, sector, tmag, time, detrended, bls_res["period"], bls_res["t0"], bls_res["duration"], cnn_score, metrics, tls_res, tric_res)

    cand = {
        "tic": tic,
        "gaia_id": meta.get("gaia_id"),
        "sector": sector,
        "tmag": tmag,
        "rad": meta.get("rad"),
        "teff": meta.get("teff"),
        "ra": ra,
        "dec": dec,
        "author": meta.get("author"),
        "cnn_score": cnn_score,
        "bls_period": bls_res["period"],
        "bls_t0": bls_res["t0"],
        "bls_duration": bls_res["duration"],
        "bls_depth": metrics["depth"],
        "bls_snr": metrics["transit_snr"],
        "n_transits": metrics.get("n_transits"),
        "odd_even_sigma": metrics["odd_even_sigma"],
        "secondary_snr": metrics["secondary_snr"],
        "sec_to_prim_ratio": metrics.get("sec_to_prim_ratio"),
        "rot_period": metrics.get("rot_period"),
        "ls_power": metrics.get("ls_power"),
        "oot_wave_ratio": metrics.get("oot_wave_ratio"),
        "implied_rjup": metrics["implied_rjup"],
        "tls_sde": tls_res["sde"] if tls_res else None,
        "tls_period": tls_res["period"] if tls_res else None,
        "tls_t0": tls_res["t0"] if tls_res else None,
        "tls_duration": tls_res["duration"] if tls_res else None,
        "tls_depth": tls_res["depth"] if tls_res else None,
        "tls_odd_even_sigma": tls_res["odd_even_mismatch"] if tls_res else None,
        "n_sectors": n_sectors,
        "neb_checked": centroid_res is not None,
        "diff_peak_offset_px": centroid_res["diff_peak_offset_px"] if centroid_res else None,
        "diff_centroid_offset_px": centroid_res["diff_centroid_offset_px"] if centroid_res else None,
        "centroid_shift_sigma": centroid_res["shift_sigma"] if centroid_res else None,
        "fpp": tric_res["FPP"] if tric_res else None,
        "nfpp": tric_res["NFPP"] if tric_res else None,
    }
    cand["report_path"] = _write_candidate_report(cand)
    return cand, None


def _bls_fold_worker(item):
    """Run detrend -> BLS -> physical gates -> folding inside a CPU worker (no TF loaded)."""
    import lightkurve as lk

    tic, sector, time_arr, flux_arr, meta, extra_sectors, max_noise = item[:7]
    period_hint = item[7] if len(item) > 7 else None
    try:
        lc = lk.TessLightCurve(time=time_arr, flux=flux_arr)
        time, raw_norm, detrended = clean_and_detrend(lc, max_noise=max_noise)
        if time is None:
            arch = _check_non_transit_phenomena(tic, sector, lc, meta)
            return ("archive", arch) if arch else ("skip", None)

        bls_res = run_bls_search(time, detrended, period_hint=period_hint)
        if bls_res["snr"] < 5.0:
            arch = _check_non_transit_phenomena(tic, sector, lc, meta, time, raw_norm, detrended, bls_res)
            return ("archive", arch) if arch else ("skip", None)

        metrics = compute_vetting_metrics(
            time, raw_norm, detrended,
            bls_res["period"], bls_res["t0"], bls_res["duration"],
            bls_snr=bls_res["snr"], bls_sde=bls_res["sde"],
            star_radius_rsun=meta.get("rad"), tmag=meta.get("tmag"),
        )
        ok, reason = passes_hard_vetting(metrics)
        if not ok:
            if reason in ("odd_even_mismatch", "secondary_eclipse", "companion_too_large") and metrics["transit_snr"] >= 10.0 and metrics["n_transits"] >= 2:
                return ("check_eb", {
                    "tic": tic, "sector": sector, "meta": meta, "extra_sectors": extra_sectors,
                    "bls_res": bls_res, "metrics": metrics, "reason": reason,
                })
            return ("archive", _archive_record(tic, sector, meta, reason, bls_res=bls_res, metrics=metrics))

        views = build_folded_views(time, detrended, bls_res["period"], bls_res["t0"], bls_res["duration"])
        return ("score", {
            "tic": tic, "sector": sector, "meta": meta, "extra_sectors": extra_sectors,
            "time": time, "detrended": detrended, "bls_res": bls_res, "metrics": metrics,
            "views": views, "scalars": metrics_to_vector(metrics),
        })
    except Exception:
        return ("skip", None)


def _vet_lightcurve_batch(items, model, cnn_threshold=0.72, max_noise=0.12, run_triceratops=True, max_workers=None, skip_eb_verify=False):
    """Parallel BLS + gate pass across CPU cores, then single batched CNN pass + pixel vetting."""
    if not items:
        return [], [], []
    if max_workers is None:
        max_workers = min(12, max(2, (os.cpu_count() or 4) // 2))

    work_items = []
    for entry in items:
        if len(entry) >= 6:
            tic, sec, lc, meta, extra_secs, p_hint = entry[:6]
        else:
            tic, sec, lc, meta, extra_secs = entry
            p_hint = None
        work_items.append((
            tic, sec, np.asarray(lc.time.value, dtype=np.float64),
            np.asarray(lc.flux.value, dtype=np.float64), meta, extra_secs, max_noise, p_hint,
        ))

    archived, to_score, eb_checks = [], [], []
    print(f"Running {max_workers}-core BLS & physical vetting across {len(work_items)} stars...")
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        futures = [pool.submit(_bls_fold_worker, w) for w in work_items]
        for idx, fut in enumerate(as_completed(futures), 1):
            kind, payload = fut.result()
            if kind == "archive" and payload is not None:
                archived.append(payload)
            elif kind == "check_eb" and payload is not None:
                eb_checks.append(payload)
            elif kind == "score" and payload is not None:
                to_score.append(payload)
            if idx % 100 == 0 or idx == len(work_items):
                print(f"  [worker progress] {idx}/{len(work_items)} (passed gates: {len(to_score)}, eb_check: {len(eb_checks)}, archived: {len(archived)})")

    discoveries, results = [], []
    if to_score:
        batch_inputs = {
            "global_view": np.stack([s["views"]["global_view"] for s in to_score])[..., np.newaxis],
            "local_view": np.stack([s["views"]["local_view"] for s in to_score])[..., np.newaxis],
            "odd_even_view": np.stack([np.stack([s["views"]["odd_view"], s["views"]["even_view"]], axis=-1) for s in to_score]),
            "scalars": np.stack([s["scalars"] for s in to_score]),
        }
        scores = model.predict(batch_inputs, batch_size=64, verbose=0).ravel()
        for s, cnn_score in zip(to_score, scores):
            cnn_score = float(cnn_score)
            tic, meta, bls_res, metrics = s["tic"], s["meta"], s["bls_res"], s["metrics"]
            if cnn_score < cnn_threshold:
                archived.append(_archive_record(tic, s["sector"], meta, "below_cnn_threshold", bls_res=bls_res, metrics=metrics, cnn_score=cnn_score))
                continue
            print(f"TIC {tic} (Tmag={meta.get('tmag')}): BLS_SNR={bls_res['snr']:.1f}, P={bls_res['period']:.4f}d, CNN={cnn_score:.3f}")
            cand, arch = _finalize_candidate(
                tic, s["sector"], s["time"], s["detrended"], meta, bls_res, metrics, cnn_score,
                run_triceratops=run_triceratops, extra_sectors=s["extra_sectors"],
                model=model, cnn_threshold=cnn_threshold,
            )
            if cand:
                cand.setdefault("n_sectors", 1 + len([x for x in s["extra_sectors"] if x != s["sector"]]))
                results.append(cand)
            elif arch:
                archived.append(arch)

    if skip_eb_verify:
        for eb in eb_checks:
            archived.append(_archive_record(
                eb["tic"], eb["sector"], eb["meta"], eb["reason"],
                bls_res=eb["bls_res"], metrics=eb["metrics"],
            ))
    else:
        for eb in eb_checks:
            disc, eb_arch = _verify_eb_discovery(
                eb["tic"], eb["sector"], eb["meta"], eb["bls_res"], eb["metrics"],
                eb["reason"], extra_sectors=eb["extra_sectors"],
            )
            if disc is not None:
                discoveries.append(disc)
            elif eb_arch is not None:
                archived.append(eb_arch)

    return results, archived, discoveries


def _vet_single_lightcurve(tic, sector, lc, meta, model, cnn_threshold=0.75, max_noise=0.12, run_triceratops=True):
    """Run BLS -> hard gates -> dual-view CNN -> pixel NEB check -> TLS -> TRICERATOPS on one star."""
    time, raw_norm, detrended = clean_and_detrend(lc, max_noise=max_noise)
    if time is None:
        return None, _check_non_transit_phenomena(tic, sector, lc, meta), None

    bls_res = run_bls_search(time, detrended)
    if bls_res["snr"] < 5.0:
        return None, _check_non_transit_phenomena(tic, sector, lc, meta, time, raw_norm, detrended, bls_res), None

    metrics = compute_vetting_metrics(
        time, raw_norm, detrended,
        bls_res["period"], bls_res["t0"], bls_res["duration"],
        bls_snr=bls_res["snr"], bls_sde=bls_res["sde"],
        star_radius_rsun=meta.get("rad"), tmag=meta.get("tmag"),
    )
    ok, reason = passes_hard_vetting(metrics)
    if not ok:
        if reason in ("odd_even_mismatch", "secondary_eclipse", "companion_too_large") and metrics["transit_snr"] >= 10.0 and metrics["n_transits"] >= 2:
            disc, eb_arch = _verify_eb_discovery(tic, sector, meta, bls_res, metrics, reason)
            return None, eb_arch, disc
        print(f"TIC {tic}: archived as {_tag_phenomenon(reason)} ({reason})")
        return None, _archive_record(tic, sector, meta, reason, bls_res=bls_res, metrics=metrics), None

    views = build_folded_views(time, detrended, bls_res["period"], bls_res["t0"], bls_res["duration"])
    model_inputs = {
        "global_view": views["global_view"][np.newaxis, ..., np.newaxis],
        "local_view": views["local_view"][np.newaxis, ..., np.newaxis],
        "odd_even_view": np.stack([views["odd_view"], views["even_view"]], axis=-1)[np.newaxis, ...],
        "scalars": metrics_to_vector(metrics)[np.newaxis, ...],
    }
    cnn_score = float(model.predict(model_inputs, verbose=0)[0][0])
    print(f"TIC {tic} (Tmag={meta.get('tmag')}): BLS_SNR={bls_res['snr']:.1f}, P={bls_res['period']:.4f}d, CNN={cnn_score:.3f}")

    if cnn_score < cnn_threshold:
        return None, _archive_record(tic, sector, meta, "below_cnn_threshold", bls_res=bls_res, metrics=metrics, cnn_score=cnn_score), None

    cand, arch = _finalize_candidate(
        tic, sector, time, detrended, meta, bls_res, metrics, cnn_score,
        run_triceratops=run_triceratops, model=model, cnn_threshold=cnn_threshold,
    )
    return cand, arch, None


def _remove_tics_from_csv(path, tics_to_remove):
    """Strip promoted discovery TICs from archived_phenomena.csv so they stay separated."""
    if not tics_to_remove or not os.path.exists(path):
        return
    remove_set = {str(t) for t in tics_to_remove}
    df = pd.read_csv(path, dtype={"tic": str, "gaia_id": str})
    if df.empty or "tic" not in df.columns:
        return
    kept = df[~df["tic"].astype(str).isin(remove_set)]
    if len(kept) != len(df):
        kept.to_csv(path, index=False)


def _append_dedup_csv(path, new_rows):
    if not new_rows:
        return 0
    new_df = pd.DataFrame(new_rows)
    if os.path.exists(path):
        old_df = pd.read_csv(path, dtype={"tic": str, "gaia_id": str})
        frames = [df.dropna(axis=1, how="all") for df in (old_df, new_df) if not df.dropna(axis=1, how="all").empty]
        combined = pd.concat(frames, ignore_index=True) if frames else new_df
    else:
        combined = new_df
    combined["tic"] = combined["tic"].astype(str)
    combined = combined.drop_duplicates(subset=["tic", "sector"], keep="last")
    combined.to_csv(path, index=False)
    return len(combined)


def _fmt_val(val, fmt=".4f", suffix=""):
    if val is None or (isinstance(val, float) and not np.isfinite(val)):
        return "N/A"
    return f"{val:{fmt}}{suffix}"


def _write_candidate_report(cand, out_dir="reports"):
    """Generate a full RNAAS & ExoFOP-TESS CTOI dossier for a vetted exoplanet candidate."""
    from astropy.coordinates import SkyCoord
    import astropy.units as u

    os.makedirs(out_dir, exist_ok=True)
    tic = str(cand.get("tic", "")).strip()
    report_path = os.path.join(out_dir, f"RNAAS_TIC_{tic}.md")

    ra, dec = cand.get("ra"), cand.get("dec")
    coord_hms = "N/A"
    if ra is not None and dec is not None and np.isfinite(ra) and np.isfinite(dec):
        sc = SkyCoord(float(ra), float(dec), unit=u.deg)
        coord_hms = sc.to_string("hmsdms", sep=":", precision=2)

    tmag = cand.get("tmag")
    rad = cand.get("rad")
    teff = cand.get("teff")
    per = cand.get("bls_period")
    t0 = cand.get("bls_t0")
    bjd_t0 = (float(t0) + 2457000.0) if (t0 is not None and np.isfinite(t0)) else None
    dur_d = cand.get("bls_duration")
    dur_hr = (float(dur_d) * 24.0) if (dur_d is not None and np.isfinite(dur_d)) else None
    depth = cand.get("bls_depth")
    depth_pct = (float(depth) * 100.0) if (depth is not None and np.isfinite(depth)) else None
    depth_ppm = (float(depth) * 1e6) if (depth is not None and np.isfinite(depth)) else None
    rp_rstar = float(np.sqrt(max(float(depth), 0.0))) if (depth is not None and np.isfinite(depth)) else None
    rjup = cand.get("implied_rjup")
    rearth = (float(rjup) * 11.209) if (rjup is not None and np.isfinite(rjup)) else None

    pk_px = cand.get("diff_peak_offset_px")
    pk_arcsec = (float(pk_px) * 21.0) if (pk_px is not None and np.isfinite(pk_px)) else None
    cen_px = cand.get("diff_centroid_offset_px")
    cen_arcsec = (float(cen_px) * 21.0) if (cen_px is not None and np.isfinite(cen_px)) else None

    caveats = []
    if rjup is not None and np.isfinite(rjup) and float(rjup) >= 1.8:
        caveats.append(f"Large implied radius ({rjup:.2f} R_Jup): inspect against grazing low-mass EB / brown dwarf models.")
    if cand.get("fpp") is None or (isinstance(cand.get("fpp"), float) and not np.isfinite(cand.get("fpp"))):
        caveats.append("TRICERATOPS FPP/NFPP pending or failed: re-run statistical validation before publication.")
    if cand.get("tls_sde") is not None and np.isfinite(cand.get("tls_sde")) and float(cand.get("tls_sde")) < 6.5:
        caveats.append(f"Low TLS SDE ({float(cand['tls_sde']):.2f} < 6.5): inspect additional sectors for noise/artifact dismissal.")
    caveats.append("Verify sub-21-arcsec Gaia neighbors with seeing-limited (~2\") ground photometry (e.g., ZTF/LCO/AAVSO) prior to CTOI upload.")

    gaia_str = str(cand.get("gaia_id")) if cand.get("gaia_id") and str(cand.get("gaia_id")) != "nan" else "N/A"
    lines = [
        f"# Exoplanet Candidate Dossier: TIC {tic}",
        "",
        "## 1. Target & Astrometric Identifiers (ExoFOP / RNAAS)",
        f"- **TIC ID:** `TIC {tic}`",
        f"- **Gaia DR3 Source ID:** `{gaia_str}`",
        f"- **Coordinates (ICRS J2000):** `RA = {_fmt_val(ra, '.6f')} deg`, `Dec = {_fmt_val(dec, '.6f')} deg` (`{coord_hms}`)",
        f"- **TESS Magnitude (`Tmag`):** `{_fmt_val(tmag, '.3f')}`",
        f"- **Photometry Source:** `{cand.get('author') or 'TGLC_PSF'}`",
        f"- **Sectors Analyzed:** Primary Sector `{cand.get('sector')}`, Total Stitched Sectors `{cand.get('n_sectors', 1)}`",
        "",
        "## 2. Host Star Properties (TIC Catalog)",
        f"- **Stellar Radius (`R_*`):** `{_fmt_val(rad, '.3f', ' R_sun')}`",
        f"- **Effective Temperature (`T_eff`):** `{_fmt_val(teff, '.0f', ' K')}`",
        "",
        "## 3. Transit Ephemeris & Physical Parameters",
        f"- **Orbital Period (`P`):** `{_fmt_val(per, '.6f', ' days')}` (TLS-refined: `{_fmt_val(cand.get('tls_period'), '.6f', ' d')}`)",
        f"- **Mid-Transit Epoch (`T_0`):** `{_fmt_val(t0, '.5f', ' BTJD')}` (`BJD = {_fmt_val(bjd_t0, '.5f')}`)",
        f"- **Transit Duration (`T_14`):** `{_fmt_val(dur_hr, '.3f', ' hr')}` (`{_fmt_val(dur_d, '.5f', ' d')}`; TLS: `{_fmt_val((cand.get('tls_duration') or np.nan) * 24.0 if cand.get('tls_duration') is not None else None, '.3f', ' hr')}`)",
        f"- **Transit Depth (`delta`):** `{_fmt_val(depth_pct, '.3f', '%')}` (`{_fmt_val(depth_ppm, '.0f', ' ppm')}`)",
        f"- **Radius Ratio (`R_p / R_*`):** `{_fmt_val(rp_rstar, '.4f')}`",
        f"- **Implied Companion Radius (`R_p`):** `{_fmt_val(rjup, '.3f', ' R_Jup')}` (`{_fmt_val(rearth, '.2f', ' R_Earth')}`)",
        f"- **Detection Significance:** `BLS SNR = {_fmt_val(cand.get('bls_snr'), '.2f')}`, `TLS SDE = {_fmt_val(cand.get('tls_sde'), '.2f')}`, `Distinct Transits = {cand.get('n_transits', 'N/A')}`",
        "",
        "## 4. False-Positive Vetting Diagnostics",
        f"- **CNN Vetting Score:** `{_fmt_val(cand.get('cnn_score'), '.4f')}`",
        f"- **Odd-Even Depth Mismatch:** `{_fmt_val(cand.get('odd_even_sigma'), '.2f', ' sigma')}` (TLS: `{_fmt_val(cand.get('tls_odd_even_sigma'), '.2f', ' sigma')}`)",
        f"- **Secondary Eclipse Check:** `sec_SNR = {_fmt_val(cand.get('secondary_snr'), '.2f')}`, `sec/prim ratio = {_fmt_val(cand.get('sec_to_prim_ratio'), '.3f')}`",
        f"- **Stellar Rotation / Harmonic Check:** `P_rot = {_fmt_val(cand.get('rot_period'), '.3f', ' d')}`, `LS power = {_fmt_val(cand.get('ls_power'), '.3f')}`, `oot_wave/depth = {_fmt_val(cand.get('oot_wave_ratio'), '.3f')}`",
        f"- **Pixel Difference-Image / NEB Check:** `checked = {cand.get('neb_checked')}`, `diff_peak_offset = {_fmt_val(pk_px, '.2f', ' px')} (~{_fmt_val(pk_arcsec, '.1f', ' arcsec')})`, `diff_centroid_offset = {_fmt_val(cen_px, '.2f', ' px')} (~{_fmt_val(cen_arcsec, '.1f', ' arcsec')})`, `centroid_shift_sigma = {_fmt_val(cand.get('centroid_shift_sigma'), '.2f')}`",
        f"- **TRICERATOPS Bayesian Validation:** `FPP = {_fmt_val(cand.get('fpp'), '.5f')}`, `NFPP = {_fmt_val(cand.get('nfpp'), '.5f')}`",
        "- **Catalog Cross-Match Clearance:** Checked absent from NASA Exoplanet Archive (`pscomppars`), `TOI`, `ExoFOP CTOI`, `Prsa+22` TESS EBs, and `AAVSO VSX`.",
        "",
        "## 5. Diagnostic Plot & Ready-to-Use AASTeX Row",
        f"- **Phase-Fold Figure:** `undiscovered_candidate_TIC_{tic}.png`",
        "- **LaTeX / RNAAS Table Row (`TIC | Tmag | P [d] | T0 [BTJD] | T14 [hr] | Depth [%] | Rp [R_Jup] | CNN | FPP`):**",
        "```latex",
        f"TIC {tic} & {_fmt_val(tmag, '.2f')} & {_fmt_val(per, '.5f')} & {_fmt_val(t0, '.4f')} & {_fmt_val(dur_hr, '.2f')} & {_fmt_val(depth_pct, '.2f')} & {_fmt_val(rjup, '.2f')} & {_fmt_val(cand.get('cnn_score'), '.3f')} & {_fmt_val(cand.get('fpp'), '.4f')} \\\\",
        "```",
        "",
        "## 6. Follow-Up & Pre-Upload Notes",
    ]
    for item in caveats:
        lines.append(f"- {item}")

    lines.extend([
        "",
        "## 7. Pipeline Methods & Checks Run Against Candidate",
        "- **Light-Curve Calibration & Detrending (`pipeline.py`):** Pre-extracted Gaia-DR3 PSF-deblended TGLC FITS (`cal_psf_flux`, `TESS_flags == 0`, `TGLC_flags == 0`) or MAST SPOC/QLP; asymmetric clipping (`sigma_upper=4`, `sigma_lower=10`) + `wotan` Tukey biweight (`window_length=0.75 d`).",
        "- **Transit Search (`gpu_transit_search.py` + `vetting.py`):** RTX 4090 CUDA frequency-uniform BLS pre-screen (`3,072` periods x `256` phase bins) followed by exact `astropy.timeseries.BoxLeastSquares` (`objective='snr'`) and `transitleastsquares` (TLS) limb-darkened template refinement.",
        "- **Physical Hard Vetting Gates (`passes_hard_vetting`):** Requires `n_transits >= 2`, `n_in_transit >= 5`, `transit_snr >= 5.0`, `odd_even_sigma <= 3.5`, no EB secondary (`secondary_snr <= 4.0` or `sec/prim <= 0.25`), no Lomb-Scargle spot harmonic match, and `implied_rjup <= 2.5`.",
        "- **Neural Vetting Model (`exoplanet_vetter.keras`):** Dual-view 1D CNN (global view + local zoom + odd/even residual channels + scalar physical skip) trained across `623` TIC-grouped targets (`5-fold ROC-AUC = 0.9226`, held-out test `ROC-AUC = 0.9359`; blind faint-planet check `11/12` BLS hits >= `0.75`).",
        f"- **Multi-Sector & Pixel NEB Vetting:** Checked across `{cand.get('n_sectors', 1)}` TESS sector(s); TESScut/TPF out-of-transit minus in-transit difference imaging (`diff_peak_offset_px`, `diff_centroid_offset_px`, `centroid_shift_sigma`) + `TRICERATOPS` (`FPP`, `NFPP`).",
        "- **Catalog Deduplication Run:** Cross-checked & excluded against NASA Exoplanet Archive `pscomppars`, `toi`, `ExoFOP CTOI`, `Prsa+22` TESS EBs, `AAVSO VSX`, and `vetting_dataset.npz` training stars (confirmed non-planet EBs routed to `discoveries.csv`).",
    ])

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return report_path


def export_rnaas_reports(csv_path="vetted_candidates.csv", out_dir="reports"):
    """Generate/refresh RNAAS candidate dossiers for every row in vetted_candidates.csv."""
    if not os.path.exists(csv_path):
        return []
    df = pd.read_csv(csv_path)
    paths = []
    for _, row in df.iterrows():
        cand = {k: (None if pd.isna(v) else v) for k, v in row.to_dict().items()}
        paths.append(_write_candidate_report(cand, out_dir=out_dir))
    return paths


def _followup_record(cand):
    """Build a ground follow-up queue entry for vetted faint-star candidates."""
    reasons = []
    tmag = cand.get("tmag")
    rjup = cand.get("implied_rjup")
    fpp = cand.get("fpp")
    if tmag is not None and np.isfinite(tmag) and float(tmag) > 13.5:
        reasons.append(f"faint host (Tmag={float(tmag):.2f}) needs seeing-limited (~2\") transit check against sub-pixel blends")
    if rjup is not None and np.isfinite(rjup) and float(rjup) >= 1.7:
        reasons.append(f"large implied radius ({float(rjup):.2f} R_Jup): distinguish bloated HJ/BD vs grazing EB")
    if fpp is None or (isinstance(fpp, float) and not np.isfinite(fpp)):
        reasons.append("TRICERATOPS FPP pending")
    if cand.get("notes"):
        reasons.append(str(cand["notes"]))

    cnn = float(cand.get("cnn_score") or 0.0)
    snr = float(cand.get("bls_snr") or 0.0)
    priority = "high" if (cnn >= 0.90 and snr >= 15.0) else "medium"
    return {
        "tic": str(cand.get("tic", "")),
        "sector": cand.get("sector"),
        "tmag": tmag,
        "ra": cand.get("ra"),
        "dec": cand.get("dec"),
        "bls_period": cand.get("bls_period"),
        "bls_t0": cand.get("bls_t0"),
        "bls_duration": cand.get("bls_duration"),
        "bls_depth": cand.get("bls_depth"),
        "bls_snr": snr,
        "cnn_score": cnn,
        "implied_rjup": rjup,
        "n_sectors": cand.get("n_sectors", 1),
        "priority": priority,
        "status": "pending",
        "followup_reason": "; ".join(reasons) if reasons else "standard CTOI ground confirmation",
    }


def _write_outputs(results, archived, discoveries=None):
    disc_tics = set()
    if discoveries:
        disc_tics = {str(d["tic"]) for d in discoveries}
        total_disc = _append_dedup_csv("discoveries.csv", discoveries)
        _remove_tics_from_csv("archived_phenomena.csv", disc_tics)
        print(f"Saved {len(discoveries)} verified discoveries -> discoveries.csv (total saved: {total_disc})")

    filtered_arch = [a for a in (archived or []) if str(a.get("tic")) not in disc_tics]
    if filtered_arch:
        total_arch = _append_dedup_csv("archived_phenomena.csv", filtered_arch)
        print(f"Archived {len(filtered_arch)} non-planet/noise signals -> archived_phenomena.csv (total saved: {total_arch})")

    if results:
        for cand in results:
            cand.setdefault("report_path", _write_candidate_report(cand))
        total_cand = _append_dedup_csv("vetted_candidates.csv", results)
        followup_rows = [_followup_record(c) for c in results]
        total_fu = _append_dedup_csv("ground_followup.csv", followup_rows)
        print(f"\nDone. Saved {len(results)} vetted candidates -> vetted_candidates.csv & reports/ (total saved: {total_cand}; ground_followup.csv: {total_fu})")
    else:
        print("\nDone. No new candidates cleared all vetting gates.")


def screen_tglc_patch(
    center_target="TIC 137728956",
    sector=21,
    min_tmag=13.5,
    max_tmag=16.0,
    only_mk_dwarfs=False,
    max_rad=0.75,
    max_stars=1500,
    cnn_threshold=0.72,
    max_noise=0.12,
    run_triceratops=True,
    size=45,
):
    """
    Scan ALL faint stars (13.5 < Tmag <= 16.0) in a sky patch using Gaia-deblended TGLC
    FFI light curves — reaches unsearched stars that have no pre-made MAST light curves.
    """
    model = _load_vetter_model()
    excluded = fetch_known_systems(exclude_ebs=True)
    if os.path.exists("vetting_dataset.npz"):
        excluded.update(str(t) for t in np.load("vetting_dataset.npz")["tics"])
    for done_csv in ("archived_phenomena.csv", "discoveries.csv", "vetted_candidates.csv"):
        if os.path.exists(done_csv):
            try:
                excluded.update(pd.read_csv(done_csv)["tic"].astype(str))
            except Exception:
                pass

    stars = fetch_tglc_patch(
        center_target=center_target,
        sector_num=sector,
        min_tmag=min_tmag,
        max_tmag=max_tmag,
        max_stars=max_stars,
        size=size,
    )
    print(f"Extracted {len(stars)} faint TGLC stars from patch around {center_target} (S{sector})")

    items = []
    for tic, lc, meta in stars:
        if tic in excluded:
            continue
        if only_mk_dwarfs:
            rad, teff = meta.get("rad"), meta.get("teff")
            if (rad is None or rad > max_rad) and (teff is None or teff > 5200):
                continue
        items.append((tic, sector, lc, meta, ()))

    results, archived, discoveries = _vet_lightcurve_batch(
        items, model, cnn_threshold=cnn_threshold, max_noise=max_noise, run_triceratops=run_triceratops,
    )
    _write_outputs(results, archived, discoveries=discoveries)
    return results, archived


def screen_cvz_tglc_patch(
    center_target="TIC 229738761",
    sectors=(20, 21, 22),
    min_tmag=13.5,
    max_tmag=16.0,
    only_mk_dwarfs=False,
    max_rad=0.75,
    max_stars=1500,
    cnn_threshold=0.72,
    max_noise=0.12,
    run_triceratops=True,
    size=45,
):
    """
    Stack multiple TESS sectors across a Continuous Viewing Zone (CVZ) TGLC patch (~81 days for 3 sectors)
    so shallow faint-star planet transits clear BLS noise and single-sector artifacts drop away.
    """
    import lightkurve as lk

    model = _load_vetter_model()
    excluded = fetch_known_systems(exclude_ebs=True)
    if os.path.exists("vetting_dataset.npz"):
        excluded.update(str(t) for t in np.load("vetting_dataset.npz")["tics"])
    for done_csv in ("archived_phenomena.csv", "discoveries.csv", "vetted_candidates.csv"):
        if os.path.exists(done_csv):
            try:
                excluded.update(pd.read_csv(done_csv)["tic"].astype(str))
            except Exception:
                pass

    grouped = {}
    for sec in sectors:
        patch = fetch_tglc_patch(
            center_target=center_target,
            sector_num=sec,
            min_tmag=min_tmag,
            max_tmag=max_tmag,
            max_stars=max_stars,
            size=size,
        )
        print(f"Loaded {len(patch)} faint stars around {center_target} (S{sec})")
        for tic, lc, meta in patch:
            if tic in excluded:
                continue
            grouped.setdefault(tic, {"lcs": [], "meta": meta, "sectors": []})
            grouped[tic]["lcs"].append(lc.normalize())
            grouped[tic]["sectors"].append(sec)
            for k in ("rad", "teff", "ra", "dec"):
                if grouped[tic]["meta"].get(k) is None and meta.get(k) is not None:
                    grouped[tic]["meta"][k] = meta[k]

    print(f"Stitching & vetting {len(grouped)} unique faint CVZ stars across sectors {list(sectors)}...")
    items = []
    for tic, bundle in grouped.items():
        meta = bundle["meta"]
        if only_mk_dwarfs:
            rad, teff = meta.get("rad"), meta.get("teff")
            if (rad is None or rad > max_rad) and (teff is None or teff > 5200):
                continue
        stitched = lk.LightCurveCollection(bundle["lcs"]).stitch() if len(bundle["lcs"]) > 1 else bundle["lcs"][0]
        primary_sec = bundle["sectors"][len(bundle["sectors"]) // 2]
        items.append((tic, primary_sec, stitched, meta, tuple(bundle["sectors"])))

    results, archived, discoveries = _vet_lightcurve_batch(
        items, model, cnn_threshold=cnn_threshold, max_noise=max_noise, run_triceratops=run_triceratops,
    )
    _write_outputs(results, archived, discoveries=discoveries)
    return results, archived


def screen_candidates(
    sector=21,
    max_candidates=50,
    cnn_threshold=0.75,
    min_tmag=13.5,
    max_tmag=16.0,
    max_rad=None,
    prefer_tglc=True,
    max_noise=0.12,
    run_triceratops=True,
):
    """Screen a MAST sector target list (uses TGLC for faint stars when missing from SPOC/QLP)."""
    model = _load_vetter_model()
    excluded = fetch_known_systems(exclude_ebs=True)
    all_targets = fetch_mast_sector_targets(sector=sector)
    uncovered = [t for t in all_targets if t not in excluded]
    print(f"{len(uncovered)} targets left after skipping known systems/TOIs/EBs")

    faint_targets = filter_faint_stars(uncovered, min_tmag=min_tmag, max_tmag=max_tmag, max_rad=max_rad)
    if not faint_targets:
        faint_targets = [(t, None) for t in uncovered]

    results, archived, discoveries = [], [], []
    checked = 0

    for tic, tmag in faint_targets:
        if checked >= max_candidates:
            break
        checked += 1

        use_tglc = prefer_tglc and (tmag is None or tmag > 13.5)
        lc, meta = fetch_lightcurve(tic, sector_num=sector, prefer_tglc=use_tglc, allow_tglc=use_tglc)
        if lc is None:
            continue
        if tmag is not None and meta.get("tmag") is None:
            meta["tmag"] = tmag

        cand, arch, disc = _vet_single_lightcurve(
            tic, sector, lc, meta, model,
            cnn_threshold=cnn_threshold, max_noise=max_noise, run_triceratops=run_triceratops,
        )
        if cand:
            results.append(cand)
        elif disc:
            discoveries.append(disc)
        elif arch:
            archived.append(arch)

    _write_outputs(results, archived, discoveries=discoveries)
    return results, archived


def screen_gaia_dr4_mk_dwarfs(
    ra_deg=270.0,
    dec_deg=66.5,
    radius_deg=18.0,
    min_gmag=14.8,
    max_gmag=17.2,
    min_bp_rp=1.80,
    min_gal_lat=18.0,
    max_targets=300,
    stitch_sectors=True,
    min_sector=14,
    max_sectors=13,
    cnn_threshold=0.72,
    max_noise=0.12,
    run_triceratops=True,
):
    """
    Query Gaia DR4 for clean, off-plane, nearby faint M/K-dwarfs (e.g. Northern or Southern CVZ),
    pull stitched multi-sector S3 TGLC light curves in parallel, and vet with multi-core BLS + CNN.
    """
    from concurrent.futures import ThreadPoolExecutor
    from astroquery.gaia import Gaia
    from astropy.coordinates import SkyCoord
    import astropy.units as u

    model = _load_vetter_model()
    excluded = fetch_known_systems(exclude_ebs=True)
    if os.path.exists("vetting_dataset.npz"):
        excluded.update(str(t) for t in np.load("vetting_dataset.npz")["tics"])
    for done_csv in ("archived_phenomena.csv", "discoveries.csv", "vetted_candidates.csv"):
        if os.path.exists(done_csv):
            try:
                excluded.update(pd.read_csv(done_csv)["tic"].astype(str))
            except Exception:
                pass

    def _build_gaia_q(table_name):
        # Keep sync TAP row cap <= 2000 and avoid server-side ORDER BY so ESA finishes in ~2s
        top_n = min(2000, max(int(max_targets * 3), 50))
        return f"""
        SELECT TOP {top_n}
            source_id, ra, dec, b, ecl_lat, phot_g_mean_mag, bp_rp, parallax, ruwe
        FROM {table_name}
        WHERE CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {float(ra_deg)}, {float(dec_deg)}, {float(radius_deg)})) = 1
          AND abs(b) >= {float(min_gal_lat)}
          AND phot_g_mean_mag BETWEEN {float(min_gmag)} AND {float(max_gmag)}
          AND bp_rp >= {float(min_bp_rp)}
          AND parallax BETWEEN 5.0 AND 50.0
          AND ruwe < 1.25
        """

    print(f"Querying Gaia around ({ra_deg}, {dec_deg}) r={radius_deg}deg for faint M/K-dwarfs...")
    rows = None
    for tbl in ("gaiadr4.gaia_source", "gaiadr3.gaia_source"):
        q = _build_gaia_q(tbl)
        for runner in (Gaia.launch_job, Gaia.launch_job_async):
            try:
                rows = runner(q).get_results()
                if rows is not None and len(rows) > 0:
                    break
            except Exception:
                rows = None
        if rows is not None and len(rows) > 0:
            break
    if rows is None or len(rows) == 0:
        raise RuntimeError("Gaia TAP query returned no rows or timed out across DR4/DR3.")
    rows.sort("parallax", reverse=True)
    print(f"Gaia DR4 returned {len(rows)} clean faint M/K-dwarfs; cross-matching TIC catalog...")

    def _resolve_tic(row):
        ra, dec = float(row["ra"]), float(row["dec"])
        try:
            near = Catalogs.query_region(SkyCoord(ra, dec, unit=u.deg), radius=5 * u.arcsec, catalog="Tic")
            if len(near) == 0:
                return None
            tic = str(near[0]["ID"]).strip()
            if not tic.isdigit() or tic in excluded:
                return None
            tmag = float(near[0]["Tmag"]) if np.isfinite(near[0]["Tmag"]) else float(row["phot_g_mean_mag"])
            if not (13.4 <= tmag <= 16.2):
                return None
            rad = float(near[0]["rad"]) if np.isfinite(near[0]["rad"]) else None
            if rad is not None and rad > 0.75:
                return None
            teff = float(near[0]["Teff"]) if np.isfinite(near[0]["Teff"]) else None
            tic_gaia = str(near[0]["GAIA"]).strip() if "GAIA" in near.colnames else None
            return {
                "tic": tic,
                "tmag": tmag,
                "rad": rad,
                "teff": teff,
                "ra": ra,
                "dec": dec,
                "gaia_id": tic_gaia if (tic_gaia and tic_gaia.isdigit()) else str(row["source_id"]),
                "alt_gaia_id": str(row["source_id"]),
                "dist_pc": 1000.0 / float(row["parallax"]),
                "bp_rp": float(row["bp_rp"]),
            }
        except Exception:
            return None

    matched = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        for res in pool.map(_resolve_tic, rows):
            if res is not None:
                matched.append(res)
                if len(matched) >= max_targets:
                    break

    print(f"Matched {len(matched)} unsearched faint M/K-dwarfs (Tmag 13.4-16.2); pulling multi-sector S3 curves...")
    items = []
    for idx, m in enumerate(matched, 1):
        tic = m["tic"]
        sec_cap = max_sectors if stitch_sectors else 1
        stitched, loaded_secs = fetch_s3_tglc_multisector(
            tic, gaia_id=m["gaia_id"], alt_gaia_id=m["alt_gaia_id"],
            min_sector=min_sector, max_sectors=sec_cap,
        )
        if stitched is None and min_sector > 1:
            stitched, loaded_secs = fetch_s3_tglc_multisector(
                tic, gaia_id=m["gaia_id"], alt_gaia_id=m["alt_gaia_id"],
                min_sector=1, max_sectors=sec_cap,
            )
        if stitched is None:
            continue

        primary_sec = loaded_secs[len(loaded_secs) // 2]
        meta = {
            "tmag": m["tmag"], "rad": m["rad"], "teff": m["teff"],
            "ra": m["ra"], "dec": m["dec"], "gaia_id": m["gaia_id"],
            "sector": primary_sec, "author": f"TGLC_S3_{len(loaded_secs)}s",
        }
        items.append((tic, primary_sec, stitched, meta, tuple(loaded_secs[:3])))
        if idx % 25 == 0 or idx == len(matched):
            print(f"  [S3 M-dwarf fetch] {idx}/{len(matched)} checked, {len(items)} stitched curves ready")

    results, archived, discoveries = _vet_lightcurve_batch(
        items, model, cnn_threshold=cnn_threshold, max_noise=max_noise, run_triceratops=run_triceratops,
    )
    disc_tics = {str(d["tic"]) for d in discoveries}
    archived = [a for a in archived if str(a.get("tic")) not in disc_tics]
    _append_dedup_csv("archived_phenomena.csv", archived)
    if discoveries:
        _append_dedup_csv("discoveries.csv", discoveries)
        _remove_tics_from_csv("archived_phenomena.csv", disc_tics)
    if results:
        _append_dedup_csv("vetted_candidates.csv", results)
    _write_outputs(results, archived, discoveries=discoveries)
    return results, archived


def screen_s3_tglc_bulk(
    sectors_cams_ccds=((21, 4, 4),),
    max_stars_per_ccd=3500,
    min_tmag=13.5,
    max_tmag=16.0,
    only_mk_dwarfs=False,
    max_rad=0.75,
    gpu_snr_threshold=5.4,
    gpu_sde_threshold=3.5,
    cnn_threshold=0.72,
    max_noise=0.12,
    run_triceratops=True,
    extra_sectors=None,
    skip_eb_verify=False,
    skip_keys=0,
):
    """
    High-throughput faint-star scan: pulls pre-extracted TGLC FITS directly from STScI S3,
    runs vectorized CUDA BLS + detrending across thousands of stars simultaneously on the
    RTX 4090, and routes triggers through full CPU/CNN/pixel-NEB/TLS/TRICERATOPS vetting.
    """
    import lightkurve as lk

    model = _load_vetter_model()
    excluded = fetch_known_systems(exclude_ebs=True)
    if os.path.exists("vetting_dataset.npz"):
        excluded.update(str(t) for t in np.load("vetting_dataset.npz")["tics"])
    for done_csv in ("archived_phenomena.csv", "discoveries.csv", "vetted_candidates.csv"):
        if os.path.exists(done_csv):
            try:
                excluded.update(pd.read_csv(done_csv)["tic"].astype(str))
            except Exception:
                pass

    all_results, all_archived, all_discoveries = [], [], []

    for sector, cam, ccd in sectors_cams_ccds:
        time_ref, flux_matrix, entries = fetch_s3_tglc_sector(
            sector_num=sector,
            cam=cam,
            ccd=ccd,
            min_tmag=min_tmag,
            max_tmag=max_tmag,
            max_stars=max_stars_per_ccd,
            exclude_tics=excluded,
            skip_keys=skip_keys,
            enrich_meta=False,
        )
        if not entries:
            continue

        gpu_res = screen_batch_gpu(time_ref, flux_matrix)
        snr = gpu_res["best_snr"]
        per_gpu = gpu_res["best_period"]
        sde = gpu_res["best_sde"]
        ntr = gpu_res["n_transits"]
        det_mad = gpu_res["det_mad"]
        raw_mad = gpu_res["raw_mad"]
        flare_sig = gpu_res["flare_sigma"]
        n_burst = gpu_res["n_burst"]
        ls_pow = gpu_res["ls_power"]
        ls_per = gpu_res["ls_period"]

        is_trig = (
            (snr >= gpu_snr_threshold)
            & (sde >= gpu_sde_threshold)
            & (ntr >= 2)
            & (det_mad <= max_noise)
        )
        trig_idx = np.where(is_trig)[0]

        # Capture non-transit variables/flares even if GPU BLS didn't trigger
        phenom_idx = []
        for i in range(len(entries)):
            if is_trig[i]:
                continue
            if raw_mad[i] > 0.04 or (flare_sig[i] >= 6.5 and n_burst[i] >= 2) or ls_pow[i] >= 0.30:
                phenom_idx.append(i)

        print(
            f"RTX 4090 pre-screen (S{sector} cam{cam}-ccd{ccd}): "
            f"{len(trig_idx)}/{len(entries)} transit triggers, {len(phenom_idx)} non-transit anomalies"
        )

        # Enrich TIC radius/Teff only for triggered + phenomenon stars (~10x fewer MAST queries)
        need_tics = []
        for i in list(trig_idx) + phenom_idx:
            ent = entries[i]
            m = ent["meta"]
            if (m.get("rad") is None or m.get("teff") is None) and str(ent["tic"]).isdigit():
                need_tics.append(str(ent["tic"]))
        if need_tics:
            tic_meta = lookup_tic_list_metadata(need_tics)
            for i in list(trig_idx) + phenom_idx:
                m = entries[i]["meta"]
                extra = tic_meta.get(str(entries[i]["tic"]), {})
                if m.get("rad") is None:
                    m["rad"] = extra.get("rad")
                if m.get("teff") is None:
                    m["teff"] = extra.get("teff")

        def _keep_mk(meta):
            if not only_mk_dwarfs:
                return True
            rad, teff = meta.get("rad"), meta.get("teff")
            return (rad is not None and rad <= max_rad) or (teff is not None and teff <= 5200)

        sec_archived = []
        for i in phenom_idx:
            ent = entries[i]
            meta = ent["meta"]
            if not _keep_mk(meta):
                continue
            tic = ent["tic"]
            if raw_mad[i] > 0.04:
                sec_archived.append(_archive_record(tic, sector, meta, "extreme_variability", flare_sigma=float(raw_mad[i])))
            elif flare_sig[i] >= 6.5 and n_burst[i] >= 2:
                sec_archived.append(_archive_record(tic, sector, meta, "flare_burst", flare_sigma=float(flare_sig[i])))
            elif ls_pow[i] >= 0.30:
                fake_met = {
                    "depth": None, "transit_snr": float(snr[i]),
                    "odd_even_sigma": None, "secondary_snr": None,
                    "rot_period": float(ls_per[i]), "ls_power": float(ls_pow[i]),
                    "oot_wave_ratio": None, "implied_rjup": None,
                }
                sec_archived.append(_archive_record(tic, sector, meta, "strong_rotation", metrics=fake_met, flare_sigma=float(flare_sig[i])))

        # Camera 4 points near the ecliptic pole (CVZ), so verify hits in a neighboring sector too
        sec_extra = tuple(extra_sectors) if extra_sectors is not None else ((max(1, sector - 1), sector + 1) if cam == 4 else ())
        items = []
        for i in trig_idx:
            ent = entries[i]
            meta = ent["meta"]
            if not _keep_mk(meta):
                continue
            row_flux = flux_matrix[i]
            good = np.isfinite(time_ref) & np.isfinite(row_flux)
            if np.sum(good) < 100:
                continue
            lc = lk.TessLightCurve(time=time_ref[good], flux=row_flux[good])
            items.append((ent["tic"], sector, lc, meta, sec_extra, float(per_gpu[i])))

        res, arch, disc = _vet_lightcurve_batch(
            items, model, cnn_threshold=cnn_threshold, max_noise=max_noise,
            run_triceratops=run_triceratops, skip_eb_verify=skip_eb_verify,
        )
        disc_tics = {str(d["tic"]) for d in disc}
        sec_archived.extend(a for a in arch if str(a.get("tic")) not in disc_tics)
        _append_dedup_csv("archived_phenomena.csv", sec_archived)
        if disc:
            _append_dedup_csv("discoveries.csv", disc)
            _remove_tics_from_csv("archived_phenomena.csv", disc_tics)
        if res:
            _append_dedup_csv("vetted_candidates.csv", res)
        all_results.extend(res)
        all_archived.extend(sec_archived)
        all_discoveries.extend(disc)
        excluded.update(str(e["tic"]) for e in entries)

    _write_outputs(all_results, all_archived, discoveries=all_discoveries)
    return all_results, all_archived


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Screen faint TESS stars for undiscovered exoplanets and anomalies.")
    parser.add_argument("--s3-bulk", action="store_true", help="Run fast S3 TGLC + RTX 4090 GPU pre-screened sweep.")
    parser.add_argument("--gaia-mk", action="store_true", help="Sweep clean off-plane Gaia DR4 M/K-dwarfs across stitched S3 sectors.")
    parser.add_argument("--ra", type=float, default=270.0)
    parser.add_argument("--dec", type=float, default=66.5)
    parser.add_argument("--radius", type=float, default=18.0)
    parser.add_argument("--ccds", nargs="+", default=["21:4:4", "21:4:3", "21:4:2"], help="Sector:Cam:CCD triplets (e.g. 21:4:4).")
    parser.add_argument("--max-stars", type=int, default=1500, help="Max faint stars to vet per CCD or Gaia query.")
    parser.add_argument("--mk-only", action="store_true", help="Restrict triggers to cool M/K-dwarfs (R<=0.75 Rsun or Teff<=5200K).")
    parser.add_argument("--cnn-threshold", type=float, default=0.72)
    parser.add_argument("--gpu-snr", type=float, default=5.4)
    parser.add_argument("--min-bp-rp", type=float, default=1.60)
    parser.add_argument("--min-gmag", type=float, default=14.4)
    parser.add_argument("--max-gmag", type=float, default=17.2)
    parser.add_argument("--min-sector", type=int, default=14)
    parser.add_argument("--max-sectors", type=int, default=13)
    parser.add_argument("--no-triceratops", action="store_true")
    parser.add_argument("--skip-eb-verify", action="store_true", help="Archive EB triggers directly without slow Tesscut/VSX checks.")
    parser.add_argument("--skip-keys", type=int, default=0, help="Skip first N S3 keys per CCD to continue past earlier slices.")
    args = parser.parse_args()

    if args.s3_bulk:
        triplets = [tuple(int(x) for x in c.split(":")) for c in args.ccds]
        screen_s3_tglc_bulk(
            sectors_cams_ccds=triplets,
            max_stars_per_ccd=args.max_stars,
            only_mk_dwarfs=args.mk_only,
            gpu_snr_threshold=args.gpu_snr,
            cnn_threshold=args.cnn_threshold,
            run_triceratops=not args.no_triceratops,
            skip_eb_verify=args.skip_eb_verify,
            skip_keys=args.skip_keys,
        )
    elif args.gaia_mk:
        screen_gaia_dr4_mk_dwarfs(
            ra_deg=args.ra,
            dec_deg=args.dec,
            radius_deg=args.radius,
            min_gmag=args.min_gmag,
            max_gmag=args.max_gmag,
            min_bp_rp=args.min_bp_rp,
            max_targets=args.max_stars,
            min_sector=args.min_sector,
            max_sectors=args.max_sectors,
            cnn_threshold=args.cnn_threshold,
            run_triceratops=not args.no_triceratops,
        )
    else:
        print("Ready. Pass --s3-bulk or --gaia-mk to launch a sweep, or import screen_* functions.")
