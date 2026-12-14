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


def fetch_known_systems(exclude_ebs=True):
    """Grab confirmed hosts, TOIs, and optionally known TESS EBs so we don't re-flag known stuff."""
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
    if reason == "neb_offset":
        return "neb_offset"
    return "other_anomaly"


def _vet_single_lightcurve(tic, sector, lc, meta, model, cnn_threshold=0.75, max_noise=0.12, run_triceratops=True):
    """Run BLS -> hard gates -> dual-view CNN -> pixel NEB check -> TLS -> TRICERATOPS on one star."""
    tmag = meta.get("tmag")
    time, raw_norm, detrended = clean_and_detrend(lc, max_noise=max_noise)
    if time is None:
        return None, None

    bls_res = run_bls_search(time, detrended)
    if bls_res["snr"] < 5.0:
        return None, None

    metrics = compute_vetting_metrics(
        time, raw_norm, detrended,
        bls_res["period"], bls_res["t0"], bls_res["duration"],
        bls_snr=bls_res["snr"], bls_sde=bls_res["sde"],
        star_radius_rsun=meta.get("rad"), tmag=tmag,
    )
    ok, reason = passes_hard_vetting(metrics)
    if not ok:
        print(f"TIC {tic}: archived as {_tag_phenomenon(reason)} ({reason})")
        return None, {
            "tic": tic, "sector": sector, "tmag": tmag,
            "period": bls_res["period"], "depth": metrics["depth"],
            "bls_snr": metrics["transit_snr"], "odd_even_sigma": metrics["odd_even_sigma"],
            "secondary_snr": metrics["secondary_snr"], "rot_period": metrics["rot_period"],
            "cnn_score": None, "rejection_reason": reason, "phenomenon_tag": _tag_phenomenon(reason),
        }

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
        return None, {
            "tic": tic, "sector": sector, "tmag": tmag,
            "period": bls_res["period"], "depth": metrics["depth"],
            "bls_snr": metrics["transit_snr"], "odd_even_sigma": metrics["odd_even_sigma"],
            "secondary_snr": metrics["secondary_snr"], "rot_period": metrics["rot_period"],
            "cnn_score": cnn_score, "rejection_reason": "below_cnn_threshold", "phenomenon_tag": "low_cnn_anomaly",
        }

    centroid_res = None
    if str(tic).isdigit():
        centroid_res = check_centroid_shift(tic, sector, bls_res["period"], bls_res["t0"], bls_res["duration"])
        if centroid_res and centroid_res.get("is_neb"):
            print(f"TIC {tic}: archived as Nearby Eclipsing Binary (diff_peak={centroid_res['diff_peak_offset_px']:.2f}px)")
            return None, {
                "tic": tic, "sector": sector, "tmag": tmag,
                "period": bls_res["period"], "depth": metrics["depth"],
                "bls_snr": metrics["transit_snr"], "odd_even_sigma": metrics["odd_even_sigma"],
                "secondary_snr": metrics["secondary_snr"], "rot_period": metrics["rot_period"],
                "cnn_score": cnn_score, "rejection_reason": "neb_offset", "phenomenon_tag": "neb_offset",
            }

    tls_res = None
    try:
        tls_res = run_tls_refinement(time, detrended, bls_period=bls_res["period"], star_radius=meta.get("rad"))
    except Exception as e:
        print(f"  TLS warning on TIC {tic}: {e}")

    tric_res = None
    if run_triceratops and str(tic).isdigit():
        try:
            tric_res = run_triceratops_vetting(
                tic, [sector], time, detrended,
                bls_res["period"], bls_res["t0"], metrics["depth"],
            )
        except Exception as e:
            print(f"  TRICERATOPS warning on TIC {tic}: {e}")

    save_vetting_plot(tic, sector, tmag, time, detrended, bls_res["period"], bls_res["t0"], bls_res["duration"], cnn_score, metrics, tls_res, tric_res)

    return {
        "tic": tic,
        "sector": sector,
        "tmag": tmag,
        "rad": meta.get("rad"),
        "author": meta.get("author"),
        "cnn_score": cnn_score,
        "bls_period": bls_res["period"],
        "bls_depth": metrics["depth"],
        "bls_snr": metrics["transit_snr"],
        "odd_even_sigma": metrics["odd_even_sigma"],
        "secondary_snr": metrics["secondary_snr"],
        "implied_rjup": metrics["implied_rjup"],
        "tls_sde": tls_res["sde"] if tls_res else None,
        "diff_peak_offset_px": centroid_res["diff_peak_offset_px"] if centroid_res else None,
        "diff_centroid_offset_px": centroid_res["diff_centroid_offset_px"] if centroid_res else None,
        "centroid_shift_sigma": centroid_res["shift_sigma"] if centroid_res else None,
        "fpp": tric_res["FPP"] if tric_res else None,
        "nfpp": tric_res["NFPP"] if tric_res else None,
    }, None


def _write_outputs(results, archived):
    if archived:
        with open("archived_phenomena.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(archived[0].keys()))
            writer.writeheader()
            writer.writerows(archived)
        print(f"Archived {len(archived)} non-planet signals -> archived_phenomena.csv")

    if results:
        with open("vetted_candidates.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
            writer.writeheader()
            writer.writerows(results)
        print(f"\nDone. Saved {len(results)} vetted candidates -> vetted_candidates.csv")
    else:
        print("\nDone. No candidates cleared all vetting gates.")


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

    stars = fetch_tglc_patch(
        center_target=center_target,
        sector_num=sector,
        min_tmag=min_tmag,
        max_tmag=max_tmag,
        max_stars=max_stars,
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


if __name__ == "__main__":
    print("Ready. Use screen_tglc_patch(...) for unsearched Gaia/TGLC faint stars, or screen_candidates(...) for MAST targets.")
