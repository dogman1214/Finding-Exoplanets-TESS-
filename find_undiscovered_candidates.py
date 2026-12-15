"""Screen unsearched faint TESS stars (TGLC FFI patches & Gaia/TIC M/K-dwarfs) with full vetting."""

import csv
import io
import os
import sys
import urllib.parse
import urllib.request

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from astroquery.mast import Catalogs, Observations
from astroquery.vizier import Vizier

from build_vetting_dataset import metrics_to_vector
from pipeline import build_folded_views, clean_and_detrend, fetch_lightcurve, fetch_tglc_patch
from vetting import (
    check_centroid_shift,
    compute_vetting_metrics,
    passes_hard_vetting,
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
    if reason in ("neb_offset", "triceratops_fp"):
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


def _vet_single_lightcurve(tic, sector, lc, meta, model, cnn_threshold=0.75, max_noise=0.12, run_triceratops=True):
    """Run BLS -> hard gates -> dual-view CNN -> pixel NEB check -> TLS -> TRICERATOPS on one star."""
    tmag = meta.get("tmag")
    time, raw_norm, detrended = clean_and_detrend(lc, max_noise=max_noise)
    if time is None:
        return None, _check_non_transit_phenomena(tic, sector, lc, meta)

    bls_res = run_bls_search(time, detrended)
    if bls_res["snr"] < 5.0:
        return None, _check_non_transit_phenomena(tic, sector, lc, meta, time, raw_norm, detrended, bls_res)

    metrics = compute_vetting_metrics(
        time, raw_norm, detrended,
        bls_res["period"], bls_res["t0"], bls_res["duration"],
        bls_snr=bls_res["snr"], bls_sde=bls_res["sde"],
        star_radius_rsun=meta.get("rad"), tmag=tmag,
    )
    ok, reason = passes_hard_vetting(metrics)
    if not ok:
        print(f"TIC {tic}: archived as {_tag_phenomenon(reason)} ({reason})")
        return None, _archive_record(tic, sector, meta, reason, bls_res=bls_res, metrics=metrics)

    views = build_folded_views(time, detrended, bls_res["period"], bls_res["t0"], bls_res["duration"])
    model_inputs = {
        "global_view": views["global_view"][np.newaxis, ..., np.newaxis],
        "local_view": views["local_view"][np.newaxis, ..., np.newaxis],
        "odd_even_view": np.stack([views["odd_view"], views["even_view"]], axis=-1)[np.newaxis, ...],
        "scalars": metrics_to_vector(metrics)[np.newaxis, ...],
    }
    cnn_score = float(model.predict(model_inputs, verbose=0)[0][0])
    print(f"TIC {tic} (Tmag={tmag}): BLS_SNR={bls_res['snr']:.1f}, P={bls_res['period']:.4f}d, CNN={cnn_score:.3f}")

    if cnn_score < cnn_threshold:
        return None, _archive_record(tic, sector, meta, "below_cnn_threshold", bls_res=bls_res, metrics=metrics, cnn_score=cnn_score)

    centroid_res = None
    ra, dec = meta.get("ra"), meta.get("dec")
    if str(tic).isdigit() or (ra is not None and dec is not None):
        centroid_res = check_centroid_shift(tic, sector, bls_res["period"], bls_res["t0"], bls_res["duration"], ra=ra, dec=dec)
        if centroid_res and centroid_res.get("is_neb"):
            print(f"TIC {tic}: archived as Nearby Eclipsing Binary (diff_peak={centroid_res['diff_peak_offset_px']:.2f}px)")
            return None, _archive_record(tic, sector, meta, "neb_offset", bls_res=bls_res, metrics=metrics, cnn_score=cnn_score, centroid_res=centroid_res)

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

    return {
        "tic": tic,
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
        "odd_even_sigma": metrics["odd_even_sigma"],
        "secondary_snr": metrics["secondary_snr"],
        "implied_rjup": metrics["implied_rjup"],
        "tls_sde": tls_res["sde"] if tls_res else None,
        "neb_checked": centroid_res is not None,
        "diff_peak_offset_px": centroid_res["diff_peak_offset_px"] if centroid_res else None,
        "diff_centroid_offset_px": centroid_res["diff_centroid_offset_px"] if centroid_res else None,
        "centroid_shift_sigma": centroid_res["shift_sigma"] if centroid_res else None,
        "fpp": tric_res["FPP"] if tric_res else None,
        "nfpp": tric_res["NFPP"] if tric_res else None,
    }, None


def _append_dedup_csv(path, new_rows):
    if not new_rows:
        return 0
    new_df = pd.DataFrame(new_rows)
    if os.path.exists(path):
        old_df = pd.read_csv(path)
        frames = [df.dropna(axis=1, how="all") for df in (old_df, new_df) if not df.dropna(axis=1, how="all").empty]
        combined = pd.concat(frames, ignore_index=True) if frames else new_df
    else:
        combined = new_df
    combined["tic"] = combined["tic"].astype(str)
    combined = combined.drop_duplicates(subset=["tic", "sector"], keep="last")
    combined.to_csv(path, index=False)
    return len(combined)


def _write_outputs(results, archived):
    if archived:
        total_arch = _append_dedup_csv("archived_phenomena.csv", archived)
        print(f"Archived {len(archived)} new non-planet signals -> archived_phenomena.csv (total saved: {total_arch})")

    if results:
        total_cand = _append_dedup_csv("vetted_candidates.csv", results)
        print(f"\nDone. Saved {len(results)} vetted candidates -> vetted_candidates.csv (total saved: {total_cand})")
    else:
        print("\nDone. No new candidates cleared all vetting gates.")


def screen_tglc_patch(
    center_target="TIC 137728956",
    sector=21,
    min_tmag=13.5,
    max_tmag=16.0,
    only_mk_dwarfs=False,
    max_rad=0.75,
    max_stars=300,
    cnn_threshold=0.75,
    max_noise=0.12,
    run_triceratops=True,
):
    """
    Scan ALL faint stars (13.5 < Tmag <= 16.0) in a sky patch using Gaia-deblended TGLC
    FFI light curves — reaches unsearched stars that have no pre-made MAST light curves.
    """
    model_path = "exoplanet_vetter.keras"
    if not os.path.exists(model_path):
        print(f"Error: {model_path} not found. Run cnn_model.py first.", file=sys.stderr)
        sys.exit(1)

    model = tf.keras.models.load_model(model_path)
    excluded = fetch_known_systems(exclude_ebs=True)
    if os.path.exists("vetting_dataset.npz"):
        excluded.update(str(t) for t in np.load("vetting_dataset.npz")["tics"])

    stars = fetch_tglc_patch(
        center_target=center_target,
        sector_num=sector,
        min_tmag=min_tmag,
        max_tmag=max_tmag,
        max_stars=max_stars,
        size=45,
    )
    print(f"Extracted {len(stars)} faint TGLC stars from patch around {center_target} (S{sector})")

    results, archived = [], []
    for tic, lc, meta in stars:
        if tic in excluded:
            continue
        if only_mk_dwarfs:
            rad = meta.get("rad")
            teff = meta.get("teff")
            if (rad is None or rad > max_rad) and (teff is None or teff > 5200):
                continue

        cand, arch = _vet_single_lightcurve(
            tic, sector, lc, meta, model,
            cnn_threshold=cnn_threshold, max_noise=max_noise, run_triceratops=run_triceratops,
        )
        if cand:
            results.append(cand)
        elif arch:
            archived.append(arch)

    _write_outputs(results, archived)
    return results, archived


def screen_cvz_tglc_patch(
    center_target="TIC 229738761",
    sectors=(20, 21, 22),
    min_tmag=13.5,
    max_tmag=16.0,
    only_mk_dwarfs=False,
    max_rad=0.75,
    max_stars=400,
    cnn_threshold=0.72,
    max_noise=0.12,
    run_triceratops=True,
):
    """
    Stack multiple TESS sectors across a Continuous Viewing Zone (CVZ) TGLC patch (~81 days for 3 sectors)
    so shallow faint-star planet transits clear BLS noise and single-sector artifacts drop away.
    """
    import lightkurve as lk

    model_path = "exoplanet_vetter.keras"
    if not os.path.exists(model_path):
        print(f"Error: {model_path} not found. Run cnn_model.py first.", file=sys.stderr)
        sys.exit(1)

    model = tf.keras.models.load_model(model_path)
    excluded = fetch_known_systems(exclude_ebs=True)
    if os.path.exists("vetting_dataset.npz"):
        excluded.update(str(t) for t in np.load("vetting_dataset.npz")["tics"])

    grouped = {}
    for sec in sectors:
        patch = fetch_tglc_patch(
            center_target=center_target,
            sector_num=sec,
            min_tmag=min_tmag,
            max_tmag=max_tmag,
            max_stars=max_stars,
            size=45,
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
    results, archived = [], []
    for tic, bundle in grouped.items():
        meta = bundle["meta"]
        if only_mk_dwarfs:
            rad, teff = meta.get("rad"), meta.get("teff")
            if (rad is None or rad > max_rad) and (teff is None or teff > 5200):
                continue
        stitched = lk.LightCurveCollection(bundle["lcs"]).stitch() if len(bundle["lcs"]) > 1 else bundle["lcs"][0]
        primary_sec = bundle["sectors"][len(bundle["sectors"]) // 2]
        cand, arch = _vet_single_lightcurve(
            tic, primary_sec, stitched, meta, model,
            cnn_threshold=cnn_threshold, max_noise=max_noise, run_triceratops=run_triceratops,
        )
        if cand:
            # Verify candidate on a 2nd sector pixel cutout too so single-sector glitches never pass
            if len(bundle["sectors"]) > 1 and (str(tic).isdigit() or (meta.get("ra") is not None and meta.get("dec") is not None)):
                sec2 = next(s for s in bundle["sectors"] if s != primary_sec)
                neb2 = check_centroid_shift(
                    tic, sec2, cand["bls_period"], cand["bls_t0"], cand["bls_duration"],
                    ra=meta.get("ra"), dec=meta.get("dec"),
                )
                if neb2 and neb2.get("is_neb"):
                    print(f"TIC {tic}: rejected by 2nd-sector (S{sec2}) NEB check ({neb2['diff_peak_offset_px']:.2f}px)")
                    arch_neb = _archive_record(
                        tic, sec2, meta, "neb_offset",
                        bls_res={"period": cand["bls_period"], "snr": cand["bls_snr"]},
                        cnn_score=cand["cnn_score"], centroid_res=neb2,
                    )
                    archived.append(arch_neb)
                    _append_dedup_csv("archived_phenomena.csv", [arch_neb])
                    continue
            cand["n_sectors"] = len(bundle["sectors"])
            results.append(cand)
            _append_dedup_csv("vetted_candidates.csv", [cand])
        elif arch:
            archived.append(arch)
            _append_dedup_csv("archived_phenomena.csv", [arch])

    _write_outputs(results, archived)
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
    model_path = "exoplanet_vetter.keras"
    if not os.path.exists(model_path):
        print(f"Error: {model_path} not found. Run cnn_model.py first.", file=sys.stderr)
        sys.exit(1)

    model = tf.keras.models.load_model(model_path)
    excluded = fetch_known_systems(exclude_ebs=True)
    all_targets = fetch_mast_sector_targets(sector=sector)
    uncovered = [t for t in all_targets if t not in excluded]
    print(f"{len(uncovered)} targets left after skipping known systems/TOIs/EBs")

    faint_targets = filter_faint_stars(uncovered, min_tmag=min_tmag, max_tmag=max_tmag, max_rad=max_rad)
    if not faint_targets:
        faint_targets = [(t, None) for t in uncovered]

    results, archived = [], []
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

        cand, arch = _vet_single_lightcurve(
            tic, sector, lc, meta, model,
            cnn_threshold=cnn_threshold, max_noise=max_noise, run_triceratops=run_triceratops,
        )
        if cand:
            results.append(cand)
        elif arch:
            archived.append(arch)

    _write_outputs(results, archived)
    return results, archived


def screen_cvz_tglc_patch(
    center_target="TIC 229738761",
    sectors=(20, 21, 22),
    min_tmag=13.5,
    max_tmag=16.0,
    only_mk_dwarfs=False,
    max_rad=0.75,
    max_stars=400,
    cnn_threshold=0.72,
    max_noise=0.12,
    run_triceratops=True,
):
    """
    Stack multiple TESS sectors across a Continuous Viewing Zone (CVZ) TGLC patch (~81 days for 3 sectors)
    so shallow faint-star planet transits clear BLS noise and single-sector artifacts drop away.
    """
    import lightkurve as lk

    model_path = "exoplanet_vetter.keras"
    if not os.path.exists(model_path):
        print(f"Error: {model_path} not found. Run cnn_model.py first.", file=sys.stderr)
        sys.exit(1)

    model = tf.keras.models.load_model(model_path)
    excluded = fetch_known_systems(exclude_ebs=True)
    if os.path.exists("vetting_dataset.npz"):
        excluded.update(str(t) for t in np.load("vetting_dataset.npz")["tics"])

    grouped = {}
    for sec in sectors:
        patch = fetch_tglc_patch(
            center_target=center_target,
            sector_num=sec,
            min_tmag=min_tmag,
            max_tmag=max_tmag,
            max_stars=max_stars,
            size=45,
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
    results, archived = [], []
    for tic, bundle in grouped.items():
        meta = bundle["meta"]
        if only_mk_dwarfs:
            rad, teff = meta.get("rad"), meta.get("teff")
            if (rad is None or rad > max_rad) and (teff is None or teff > 5200):
                continue
        stitched = lk.LightCurveCollection(bundle["lcs"]).stitch() if len(bundle["lcs"]) > 1 else bundle["lcs"][0]
        primary_sec = bundle["sectors"][len(bundle["sectors"]) // 2]
        cand, arch = _vet_single_lightcurve(
            tic, primary_sec, stitched, meta, model,
            cnn_threshold=cnn_threshold, max_noise=max_noise, run_triceratops=run_triceratops,
        )
        if cand:
            # Verify candidate on a 2nd sector pixel cutout too so single-sector glitches never pass
            if len(bundle["sectors"]) > 1 and (str(tic).isdigit() or (meta.get("ra") is not None and meta.get("dec") is not None)):
                sec2 = next(s for s in bundle["sectors"] if s != primary_sec)
                neb2 = check_centroid_shift(
                    tic, sec2, cand["bls_period"], cand["bls_t0"], cand["bls_duration"],
                    ra=meta.get("ra"), dec=meta.get("dec"),
                )
                if neb2 and neb2.get("is_neb"):
                    print(f"TIC {tic}: rejected by 2nd-sector (S{sec2}) NEB check ({neb2['diff_peak_offset_px']:.2f}px)")
                    arch_neb = _archive_record(
                        tic, sec2, meta, "neb_offset",
                        bls_res={"period": cand["bls_period"], "snr": cand["bls_snr"]},
                        cnn_score=cand["cnn_score"], centroid_res=neb2,
                    )
                    archived.append(arch_neb)
                    _append_dedup_csv("archived_phenomena.csv", [arch_neb])
                    continue
            cand["n_sectors"] = len(bundle["sectors"])
            results.append(cand)
            _append_dedup_csv("vetted_candidates.csv", [cand])
        elif arch:
            archived.append(arch)
            _append_dedup_csv("archived_phenomena.csv", [arch])

    _write_outputs(results, archived)
    return results, archived


def screen_gaia_dr4_mk_dwarfs(
    ra_deg=270.0,
    dec_deg=66.5,
    radius_deg=5.0,
    min_gmag=15.0,
    max_gmag=17.2,
    min_bp_rp=1.80,
    min_gal_lat=18.0,
    max_targets=25,
    stitch_sectors=False,
    cnn_threshold=0.70,
    max_noise=0.12,
    run_triceratops=True,
):
    """
    Query Gaia DR4 for clean, off-plane, nearby faint M/K-dwarfs (e.g. in the Northern or Southern CVZ)
    and vet stitched multi-sector TGLC light curves for undiscovered transits and anomalies.
    """
    from astroquery.gaia import Gaia
    from astropy.coordinates import SkyCoord
    import astropy.units as u

    model_path = "exoplanet_vetter.keras"
    if not os.path.exists(model_path):
        print(f"Error: {model_path} not found. Run cnn_model.py first.", file=sys.stderr)
        sys.exit(1)

    model = tf.keras.models.load_model(model_path)
    excluded = fetch_known_systems(exclude_ebs=True)
    if os.path.exists("vetting_dataset.npz"):
        excluded.update(str(t) for t in np.load("vetting_dataset.npz")["tics"])

    q = f"""
        SELECT TOP {int(max_targets * 3)}
            source_id, ra, dec, b, ecl_lat, phot_g_mean_mag, bp_rp, parallax, ruwe
        FROM gaiadr4.gaia_source
        WHERE CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {float(ra_deg)}, {float(dec_deg)}, {float(radius_deg)})) = 1
          AND abs(b) >= {float(min_gal_lat)}
          AND phot_g_mean_mag BETWEEN {float(min_gmag)} AND {float(max_gmag)}
          AND bp_rp >= {float(min_bp_rp)}
          AND parallax BETWEEN 5.0 AND 50.0
          AND ruwe < 1.25
    """
    print(f"Querying Gaia DR4 around ({ra_deg}, {dec_deg}) r={radius_deg}deg for faint M/K-dwarfs...")
    rows = Gaia.launch_job_async(q).get_results()
    print(f"Gaia DR4 returned {len(rows)} clean faint M/K-dwarfs")

    results, archived = [], []
    checked = 0
    for row in rows:
        if checked >= max_targets:
            break
        ra, dec = float(row["ra"]), float(row["dec"])
        try:
            near = Catalogs.query_region(SkyCoord(ra, dec, unit=u.deg), radius=5 * u.arcsec, catalog="Tic")
            if len(near) == 0:
                continue
            tic = str(near[0]["ID"]).strip()
            tmag = float(near[0]["Tmag"]) if np.isfinite(near[0]["Tmag"]) else float(row["phot_g_mean_mag"])
            rad = float(near[0]["rad"]) if np.isfinite(near[0]["rad"]) else None
            teff = float(near[0]["Teff"]) if np.isfinite(near[0]["Teff"]) else None
        except Exception:
            continue

        if not tic.isdigit() or tic in excluded:
            continue
        if not (13.4 <= tmag <= 16.2):
            continue
        if rad is not None and rad > 0.75:
            continue

        checked += 1
        dist_pc = 1000.0 / float(row["parallax"])
        print(f"[{checked}/{max_targets}] TIC {tic} (G={float(row['phot_g_mean_mag']):.2f}, Tmag={tmag:.2f}, d={dist_pc:.0f}pc, bp_rp={float(row['bp_rp']):.2f})...")
        lc, meta = fetch_lightcurve(tic, stitch_sectors=stitch_sectors, allow_tglc=True)
        if lc is None:
            continue
        meta.setdefault("tmag", tmag)
        if meta.get("rad") is None:
            meta["rad"] = rad
        if meta.get("teff") is None:
            meta["teff"] = teff
        meta["ra"], meta["dec"] = ra, dec
        sector = int(meta.get("sector") or 14)

        cand, arch = _vet_single_lightcurve(
            tic, sector, lc, meta, model,
            cnn_threshold=cnn_threshold, max_noise=max_noise, run_triceratops=run_triceratops,
        )
        if cand:
            results.append(cand)
            _append_dedup_csv("vetted_candidates.csv", [cand])
        elif arch:
            archived.append(arch)
            _append_dedup_csv("archived_phenomena.csv", [arch])

    _write_outputs(results, archived)
    return results, archived


def screen_cvz_tglc_patch(
    center_target="TIC 229738761",
    sectors=(20, 21, 22),
    min_tmag=13.5,
    max_tmag=16.0,
    only_mk_dwarfs=False,
    max_rad=0.75,
    max_stars=400,
    cnn_threshold=0.72,
    max_noise=0.12,
    run_triceratops=True,
):
    """
    Stack multiple TESS sectors across a Continuous Viewing Zone (CVZ) TGLC patch (~81 days for 3 sectors)
    so shallow faint-star planet transits clear BLS noise and single-sector artifacts drop away.
    """
    import lightkurve as lk

    model_path = "exoplanet_vetter.keras"
    if not os.path.exists(model_path):
        print(f"Error: {model_path} not found. Run cnn_model.py first.", file=sys.stderr)
        sys.exit(1)

    model = tf.keras.models.load_model(model_path)
    excluded = fetch_known_systems(exclude_ebs=True)
    if os.path.exists("vetting_dataset.npz"):
        excluded.update(str(t) for t in np.load("vetting_dataset.npz")["tics"])

    grouped = {}
    for sec in sectors:
        patch = fetch_tglc_patch(
            center_target=center_target,
            sector_num=sec,
            min_tmag=min_tmag,
            max_tmag=max_tmag,
            max_stars=max_stars,
            size=45,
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
    results, archived = [], []
    for tic, bundle in grouped.items():
        meta = bundle["meta"]
        if only_mk_dwarfs:
            rad, teff = meta.get("rad"), meta.get("teff")
            if (rad is None or rad > max_rad) and (teff is None or teff > 5200):
                continue
        stitched = lk.LightCurveCollection(bundle["lcs"]).stitch() if len(bundle["lcs"]) > 1 else bundle["lcs"][0]
        primary_sec = bundle["sectors"][len(bundle["sectors"]) // 2]
        cand, arch = _vet_single_lightcurve(
            tic, primary_sec, stitched, meta, model,
            cnn_threshold=cnn_threshold, max_noise=max_noise, run_triceratops=run_triceratops,
        )
        if cand:
            # Verify candidate on a 2nd sector pixel cutout too so single-sector glitches never pass
            if len(bundle["sectors"]) > 1 and (str(tic).isdigit() or (meta.get("ra") is not None and meta.get("dec") is not None)):
                sec2 = next(s for s in bundle["sectors"] if s != primary_sec)
                neb2 = check_centroid_shift(
                    tic, sec2, cand["bls_period"], cand["bls_t0"], cand["bls_duration"],
                    ra=meta.get("ra"), dec=meta.get("dec"),
                )
                if neb2 and neb2.get("is_neb"):
                    print(f"TIC {tic}: rejected by 2nd-sector (S{sec2}) NEB check ({neb2['diff_peak_offset_px']:.2f}px)")
                    arch_neb = _archive_record(
                        tic, sec2, meta, "neb_offset",
                        bls_res={"period": cand["bls_period"], "snr": cand["bls_snr"]},
                        cnn_score=cand["cnn_score"], centroid_res=neb2,
                    )
                    archived.append(arch_neb)
                    _append_dedup_csv("archived_phenomena.csv", [arch_neb])
                    continue
            cand["n_sectors"] = len(bundle["sectors"])
            results.append(cand)
            _append_dedup_csv("vetted_candidates.csv", [cand])
        elif arch:
            archived.append(arch)
            _append_dedup_csv("archived_phenomena.csv", [arch])

    _write_outputs(results, archived)
    return results, archived


if __name__ == "__main__":
    print("Ready. Use screen_gaia_dr4_mk_dwarfs(...) for off-plane Gaia DR4 M-dwarfs, screen_tglc_patch(...) for FFI patches, or screen_candidates(...) for MAST targets.")
