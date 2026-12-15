"""Injection-recovery completeness benchmark on unseen faint TGLC (13.5 < Tmag <= 16.0) light curves."""

import os
import batman
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from wotan import flatten as wotan_flatten

from build_vetting_dataset import metrics_to_vector
from pipeline import build_folded_views, clean_and_detrend, fetch_tglc_patch
from vetting import compute_vetting_metrics, passes_hard_vetting, run_bls_search


def run_completeness_benchmark(
    patch_target="TIC 158393923",
    sector=14,
    model_path="exoplanet_vetter.keras",
    dataset_path="vetting_dataset.npz",
    cnn_threshold=0.60,
    depths=(0.004, 0.008, 0.015, 0.025, 0.040),
    trials_per_depth=15,
):
    model = tf.keras.models.load_model(model_path)
    used_tics = set(np.load(dataset_path)["tics"]) if os.path.exists(dataset_path) else set()

    all_stars = fetch_tglc_patch(
        center_target=patch_target, sector_num=sector, min_tmag=13.5, max_tmag=16.0, max_stars=600
    )
    unseen_stars = [(tic, lc, meta) for tic, lc, meta in all_stars if tic not in used_tics]
    print(f"Benchmarking on {len(unseen_stars)} unseen faint (13.5-16.0) TGLC stars...")
    if len(unseen_stars) < trials_per_depth:
        raise RuntimeError(f"Need at least {trials_per_depth} unseen TGLC stars, got {len(unseen_stars)}")

    rng = np.random.default_rng(123)
    summary = []

    # First measure un-injected false-positive rate on unseen faint TGLC controls
    fp_trials = min(30, len(unseen_stars))
    fp_bls, fp_cnn = 0, 0
    for tic, lc, meta in unseen_stars[:fp_trials]:
        time, raw_norm, det = clean_and_detrend(lc, max_noise=0.12)
        if time is None:
            continue
        bls = run_bls_search(time, det)
        if bls["snr"] < 5.0:
            continue
        met = compute_vetting_metrics(
            time, raw_norm, det, bls["period"], bls["t0"], bls["duration"],
            bls["snr"], bls["sde"], meta.get("rad"), meta.get("tmag"),
        )
        ok, _ = passes_hard_vetting(met)
        if not ok:
            continue
        fp_bls += 1
        views = build_folded_views(time, det, bls["period"], bls["t0"], bls["duration"])
        score = float(model.predict({
            "global_view": views["global_view"][np.newaxis, ..., np.newaxis],
            "local_view": views["local_view"][np.newaxis, ..., np.newaxis],
            "odd_even_view": np.stack([views["odd_view"], views["even_view"]], axis=-1)[np.newaxis, ...],
            "scalars": metrics_to_vector(met)[np.newaxis, ...],
        }, verbose=0)[0][0])
        if score >= cnn_threshold:
            fp_cnn += 1
    print(f"Un-injected Faint TGLC Controls (n={fp_trials}): passed BLS+Gate={fp_bls}, passed CNN>={cnn_threshold}={fp_cnn}")

    # Now inject planets across depths into unseen faint TGLC stars
    pool = unseen_stars[fp_trials:] if len(unseen_stars) >= fp_trials + trials_per_depth else unseen_stars
    for depth in depths:
        n_bls_ok, n_gate_ok, n_cnn_ok, valid_trials = 0, 0, 0, 0
        for tic, lc, meta in pool[: trials_per_depth * 2]:
            if valid_trials >= trials_per_depth:
                break
            cleaned = lc.remove_nans().remove_outliers(sigma_upper=4, sigma_lower=10)
            if len(cleaned) < 150:
                continue
            time = np.asarray(cleaned.time.value, dtype=np.float64)
            raw = np.asarray(cleaned.flux.value, dtype=np.float64)
            order = np.argsort(time)
            time, raw = time[order], raw[order]
            med = np.median(raw)
            if med <= 0 or not np.isfinite(med):
                continue
            raw_norm = raw / med

            period = float(rng.uniform(1.0, min(8.0, (time.max() - time.min()) * 0.35)))
            t0 = float(time.min() + rng.uniform(0.1, period))
            params = batman.TransitParams()
            params.t0, params.per, params.rp = t0, period, float(np.sqrt(depth))
            params.a, params.inc, params.ecc, params.w = 11.0, 89.0, 0.0, 90.0
            params.limb_dark, params.u = "quadratic", [0.35, 0.25]

            inj_raw = raw_norm * batman.TransitModel(params, time).light_curve(params)
            det = wotan_flatten(time, inj_raw, method="biweight", window_length=0.75)
            m = np.isfinite(det)
            if np.sum(m) < 120:
                continue
            t_v, r_v, d_v = time[m], inj_raw[m], det[m]

            valid_trials += 1
            bls = run_bls_search(t_v, d_v)
            # Period match (allowing 1x or 2x/0.5x alias within 3%)
            p_hit = any(abs(bls["period"] - period * k) / (period * k) < 0.03 for k in (1.0, 0.5, 2.0))
            if not p_hit or bls["snr"] < 5.0:
                continue
            n_bls_ok += 1

            met = compute_vetting_metrics(
                t_v, r_v, d_v, bls["period"], bls["t0"], bls["duration"],
                bls["snr"], bls["sde"], meta.get("rad"), meta.get("tmag"),
            )
            ok, _ = passes_hard_vetting(met)
            if not ok:
                continue
            n_gate_ok += 1

            views = build_folded_views(t_v, d_v, bls["period"], bls["t0"], bls["duration"])
            score = float(model.predict({
                "global_view": views["global_view"][np.newaxis, ..., np.newaxis],
                "local_view": views["local_view"][np.newaxis, ..., np.newaxis],
                "odd_even_view": np.stack([views["odd_view"], views["even_view"]], axis=-1)[np.newaxis, ...],
                "scalars": metrics_to_vector(met)[np.newaxis, ...],
            }, verbose=0)[0][0])
            if score >= cnn_threshold:
                n_cnn_ok += 1

        row = {
            "depth_pct": depth * 100.0,
            "trials": valid_trials,
            "bls_rec": n_bls_ok / max(valid_trials, 1),
            "gate_rec": n_gate_ok / max(valid_trials, 1),
            "cnn_rec": n_cnn_ok / max(valid_trials, 1),
        }
        summary.append(row)
        print(
            f"Depth={row['depth_pct']:.2f}% | BLS={row['bls_rec']*100:.1f}% | "
            f"+Gates={row['gate_rec']*100:.1f}% | +CNN({cnn_threshold})={row['cnn_rec']*100:.1f}%"
        )

    plt.figure(figsize=(8, 4.5))
    xs = [r["depth_pct"] for r in summary]
    plt.plot(xs, [r["bls_rec"] * 100 for r in summary], "o--", label="BLS Period Match")
    plt.plot(xs, [r["gate_rec"] * 100 for r in summary], "s--", label="+ Physical Gates")
    plt.plot(xs, [r["cnn_rec"] * 100 for r in summary], "^-", lw=2, label=f"+ Dual-View CNN (>= {cnn_threshold})")
    plt.xlabel("Injected Transit Depth [%]")
    plt.ylabel("Recovery Rate [%]")
    plt.title("Faint-Star (13.5 < Tmag <= 16.0) TGLC Injection-Recovery Completeness")
    plt.ylim(-5, 105)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig("recovery_completeness.png", dpi=150)
    plt.close()
    print("Saved completeness plot -> recovery_completeness.png")
    return summary


if __name__ == "__main__":
    run_completeness_benchmark()
