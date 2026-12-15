"""Build the multi-view vetting dataset from real TESS planets, EBs, active stars, and injected transits."""

from concurrent.futures import ProcessPoolExecutor, as_completed
import io
import json
import os
import random
import urllib.parse
import urllib.request

import batman
import numpy as np
import pandas as pd
from astroquery.mast import Catalogs, Observations
from astroquery.vizier import Vizier

from pipeline import build_folded_views, clean_and_detrend, fetch_lightcurve, fetch_tglc_patch
from vetting import compute_vetting_metrics, run_bls_search


FEATURE_NAMES = [
    "depth",
    "transit_snr",
    "bls_sde",
    "odd_even_sigma",
    "secondary_snr",
    "sec_to_prim_ratio",
    "rot_match",
    "oot_wave_ratio",
    "dur_over_per",
]


def metrics_to_vector(m):
    """Pack vetting diagnostics into a fixed-order float32 array for the MLP branch."""
    return np.array(
        [
            np.clip(m["depth"], 0.0, 0.25),
            np.log1p(np.clip(m["transit_snr"], 0.0, 500.0)),
            np.log1p(np.clip(m["bls_sde"], 0.0, 100.0)),
            np.log1p(np.clip(m["odd_even_sigma"], 0.0, 100.0)),
            np.log1p(np.clip(m["secondary_snr"], 0.0, 100.0)),
            np.clip(m["sec_to_prim_ratio"], 0.0, 5.0),
            float(m["rot_match"]),
            np.log1p(np.clip(m["oot_wave_ratio"], 0.0, 25.0)),
            np.clip(m["dur_over_per"], 0.0, 0.5),
        ],
        dtype=np.float32,
    )


def _tap_query(sql):
    url = f"https://exoplanetarchive.ipac.caltech.edu/TAP/sync?query={urllib.parse.quote(sql)}&format=csv"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return pd.read_csv(io.StringIO(r.read().decode("utf-8")))


def fetch_planet_ephemerides():
    """Pull confirmed TESS transiting planets and clean TOI planet candidates with ephemerides."""
    rows = []

    # Confirmed transiting planets via pscomppars (1 row/planet, much faster than ps)
    q_ps = (
        "select tic_id, pl_orbper, pl_tranmid, pl_trandur, disc_facility "
        "from pscomppars where tic_id is not null and tran_flag = 1 "
        "and pl_orbper is not null and pl_tranmid is not null and pl_trandur is not null"
    )
    try:
        df_ps = _tap_query(q_ps)
        is_tess = df_ps["disc_facility"].astype(str).str.contains("TESS", case=False, na=False)
        df_ps = pd.concat([df_ps[is_tess], df_ps[~is_tess]], ignore_index=True)
        for _, r in df_ps.iterrows():
            tic = str(r["tic_id"]).replace("TIC", "").split(".")[0].strip()
            if tic.isdigit():
                rows.append({
                    "tic": tic,
                    "period": float(r["pl_orbper"]),
                    "t0": float(r["pl_tranmid"]),
                    "duration": float(np.clip(r["pl_trandur"] / 24.0, 0.02, 0.35)),
                    "source": "real_planet",
                })
    except Exception as e:
        print(f"Warning: ps query failed: {e}")

    # Clean TOIs (CP / KP / PC) - pull full table without IN(...) clause so TAP WAF doesn't 403, filter in pandas
    q_toi = (
        "select distinct tid, pl_orbper, pl_tranmid, pl_trandurh, tfopwg_disp "
        "from toi where tid is not null"
    )
    try:
        df_toi = _tap_query(q_toi)
        df_toi = df_toi[
            df_toi["tfopwg_disp"].isin(["CP", "KP", "PC"])
            & df_toi["pl_orbper"].notna()
            & df_toi["pl_tranmid"].notna()
            & df_toi["pl_trandurh"].notna()
        ]
        for _, r in df_toi.iterrows():
            tic = str(r["tid"]).split(".")[0].strip()
            if tic.isdigit():
                rows.append({
                    "tic": tic,
                    "period": float(r["pl_orbper"]),
                    "t0": float(r["pl_tranmid"]),
                    "duration": float(np.clip(r["pl_trandurh"] / 24.0, 0.02, 0.35)),
                    "source": "real_toi_pc",
                })
    except Exception as e:
        print(f"Warning: toi PC query failed: {e}")

    df = pd.DataFrame(rows).drop_duplicates(subset=["tic"])
    print(f"Collected {len(df)} unique positive planet/candidate TICs with ephemerides")
    return df


def fetch_eb_and_fp_ephemerides():
    """Pull real TESS Eclipsing Binaries (Prsa+22) and TOI False Positives as hard negatives."""
    rows = []

    # TOI confirmed False Positives (EBs, BEBs, etc. that fooled initial BLS)
    q_fp = (
        "select distinct tid, pl_orbper, pl_tranmid, pl_trandurh, tfopwg_disp "
        "from toi where tid is not null"
    )
    try:
        df_fp = _tap_query(q_fp)
        df_fp = df_fp[
            (df_fp["tfopwg_disp"] == "FP")
            & df_fp["pl_orbper"].notna()
            & df_fp["pl_tranmid"].notna()
            & df_fp["pl_trandurh"].notna()
        ]
        for _, r in df_fp.iterrows():
            tic = str(r["tid"]).split(".")[0].strip()
            if tic.isdigit():
                rows.append({
                    "tic": tic,
                    "period": float(r["pl_orbper"]),
                    "t0": float(r["pl_tranmid"]),
                    "duration": float(np.clip(r["pl_trandurh"] / 24.0, 0.03, 0.4)),
                    "source": "real_toi_fp",
                })
    except Exception as e:
        print(f"Warning: toi FP query failed: {e}")

    # Prsa et al. (2022) TESS Eclipsing Binary catalog on VizieR (CfA mirror avoids CDS 404s)
    try:
        v = Vizier(columns=["TIC", "Per", "BJD0"], row_limit=1500)
        v.VIZIER_SERVER = "vizier.cfa.harvard.edu"
        tables = v.get_catalogs("J/ApJS/258/16")
        if tables:
            eb_df = tables[0].to_pandas()
            for _, r in eb_df.iterrows():
                tic = str(r.get("TIC", "")).split(".")[0].strip()
                per = r.get("Per")
                bjd0 = r.get("BJD0")
                if tic.isdigit() and pd.notna(per) and pd.notna(bjd0) and 0.3 < float(per) < 20.0:
                    rows.append({
                        "tic": tic,
                        "period": float(per),
                        "t0": float(bjd0),
                        "duration": float(np.clip(0.08 * float(per), 0.04, 0.35)),
                        "source": "real_eb",
                    })
    except Exception as e:
        print(f"Warning: VizieR Prsa+22 EB query failed: {e}")

    # Balance TOI FPs and Prsa+22 TESS EBs in the DataFrame instead of letting one dominate head()
    fp_df = pd.DataFrame([r for r in rows if r["source"] == "real_toi_fp"]).drop_duplicates(subset=["tic"])
    eb_df = pd.DataFrame([r for r in rows if r["source"] == "real_eb"]).drop_duplicates(subset=["tic"])
    interleaved = []
    for i in range(max(len(fp_df), len(eb_df))):
        if i < len(eb_df):
            interleaved.append(eb_df.iloc[i])
        if i < len(fp_df):
            interleaved.append(fp_df.iloc[i])
    df = pd.DataFrame(interleaved).drop_duplicates(subset=["tic"]) if interleaved else pd.DataFrame(rows)
    print(f"Collected {len(df)} unique EB/FP TICs (Prsa+22={len(eb_df)}, TOI_FP={len(fp_df)})")
    return df


def fetch_excluded_tic_set():
    """All TICs in pscomppars, toi, or Prsa+22 EBs so background stars don't accidentally hide planets."""
    excluded = set()
    for sql, col in [
        ("select tic_id from pscomppars where tic_id is not null", "tic_id"),
        ("select distinct tid from toi where tid is not null", "tid"),
    ]:
        try:
            df = _tap_query(sql)
            for val in df[col].dropna():
                s = str(val).replace("TIC", "").split(".")[0].strip()
                if s.isdigit():
                    excluded.add(s)
        except Exception:
            pass
    try:
        v = Vizier(columns=["TIC"], row_limit=5000)
        v.VIZIER_SERVER = "vizier.cfa.harvard.edu"
        tables = v.get_catalogs("J/ApJS/258/16")
        if tables:
            for val in tables[0]["TIC"]:
                s = str(val).split(".")[0].strip()
                if s.isdigit():
                    excluded.add(s)
    except Exception:
        pass
    return excluded


def fetch_sector_background_tics(sector=21, excluded=None, min_tmag=11.0, max_count=400):
    """Grab real non-planet, non-EB stars from MAST (leaning toward fainter targets)."""
    excluded = excluded or set()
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
        if name.isdigit() and name not in excluded and name not in seen:
            seen.add(name)
            tics.append(name)

    random.shuffle(tics)
    faint = []
    for i in range(0, min(len(tics), 2500), 300):
        batch = tics[i : i + 300]
        try:
            cat = Catalogs.query_criteria(catalog="Tic", ID=batch)
            for row in cat:
                tmag = row["Tmag"]
                if tmag is not None and not np.ma.is_masked(tmag) and np.isfinite(tmag):
                    if float(tmag) >= min_tmag:
                        faint.append(str(row["ID"]).strip())
        except Exception:
            continue
        if len(faint) >= max_count:
            break

    return faint[:max_count]


def _align_t0_to_btjd(time, t0):
    if t0 > 2400000.0 and time.max() < 100000.0:
        return t0 - 2457000.0
    return t0


def _sample_from_lightcurve(tic, time, raw_norm, detrended, meta, period, t0, duration, label, source, snap_to_bls=False, min_pos_snr=5.0):
    t0 = _align_t0_to_btjd(time, t0)
    if not (0.35 <= period <= (time.max() - time.min()) * 0.85):
        return None

    bls_res = run_bls_search(time, detrended, min_period=max(0.35, period * 0.95), max_period=min(20.0, period * 1.05))
    metrics_cat = compute_vetting_metrics(
        time, raw_norm, detrended, period, t0, duration,
        bls_snr=bls_res["snr"], bls_sde=bls_res["sde"],
        star_radius_rsun=meta.get("rad"), tmag=meta.get("tmag"),
    )

    if snap_to_bls:
        # Handle catalog t0 drift across multi-year TESS baselines by snapping to the sector's BLS dip
        metrics_bls = compute_vetting_metrics(
            time, raw_norm, detrended, bls_res["period"], bls_res["t0"], bls_res["duration"],
            bls_snr=bls_res["snr"], bls_sde=bls_res["sde"],
            star_radius_rsun=meta.get("rad"), tmag=meta.get("tmag"),
        )
        if metrics_bls["transit_snr"] > metrics_cat["transit_snr"]:
            period, t0, duration = bls_res["period"], bls_res["t0"], bls_res["duration"]
            metrics = metrics_bls
        else:
            metrics = metrics_cat
    else:
        metrics = metrics_cat

    if metrics["n_transits"] < 2 or metrics["n_in_transit"] < 4:
        return None
    if label == 1 and metrics["transit_snr"] < min_pos_snr:
        return None

    views = build_folded_views(time, detrended, period, t0, duration)
    if label == 1:
        # Ensure the transit dip is actually visible at the center of local_view
        lv = views["local_view"]
        c_dip = float(np.mean(lv[25:36]) - np.mean(np.concatenate([lv[:10], lv[-10:]])))
        if c_dip > -0.20:
            return None

    return {
        "global_view": views["global_view"],
        "local_view": views["local_view"],
        "odd_even_view": np.stack([views["odd_view"], views["even_view"]], axis=-1),
        "scalars": metrics_to_vector(metrics),
        "label": int(label),
        "tic": str(tic),
        "source": source,
    }


def _inject_batman_into_real(tic, lc, meta, source_tag="injected_real_bg"):
    """Inject a realistic limb-darkened transit into a real quiet faint TESS light curve."""
    cleaned = lc.remove_nans().remove_outliers(sigma_upper=4, sigma_lower=10)
    if len(cleaned) < 150:
        return None

    time = np.asarray(cleaned.time.value, dtype=np.float64)
    raw = np.asarray(cleaned.flux.value, dtype=np.float64)
    order = np.argsort(time)
    time, raw = time[order], raw[order]

    med = np.median(raw)
    if med <= 0 or not np.isfinite(med):
        return None
    raw_norm = raw / med

    from scipy.stats import median_abs_deviation
    from wotan import flatten as wotan_flatten

    baseline = time.max() - time.min()
    dt = float(np.median(np.diff(time)))
    period = float(np.random.uniform(0.6, min(9.5, baseline * 0.40)))
    t0 = float(time.min() + np.random.uniform(0.1, period))

    a_rs = float(np.random.uniform(6.0, 20.0))
    dur = float(np.clip((period / np.pi) * np.arcsin(np.clip(1.0 / a_rs, 0.01, 0.99)), 0.03, 0.28))

    # Calibrate depth directly from a target SNR in [6.5, 35] so SNR 7-18 faint planets are well-covered
    pre_flat = wotan_flatten(time, raw_norm, method="biweight", window_length=0.75)
    mad = float(median_abs_deviation(pre_flat[np.isfinite(pre_flat)], scale="normal"))
    n_in_est = max((baseline / period) * (dur / max(dt, 0.001)), 6.0)
    target_snr = float(10 ** np.random.uniform(np.log10(6.5), np.log10(35.0)))
    depth = float(np.clip(target_snr * mad / np.sqrt(n_in_est), 0.0015, 0.06))
    rp = float(np.sqrt(depth))
    inc = float(np.random.uniform(86.5, 90.0))

    params = batman.TransitParams()
    params.t0 = t0
    params.per = period
    params.rp = rp
    params.a = a_rs
    params.inc = inc
    params.ecc = 0.0
    params.w = 90.0
    params.limb_dark = "quadratic"
    params.u = [np.random.uniform(0.2, 0.5), np.random.uniform(0.1, 0.4)]

    m = batman.TransitModel(params, time)
    model_flux = m.light_curve(params)

    injected_raw = raw_norm * model_flux
    detrended = wotan_flatten(time, injected_raw, method="biweight", window_length=0.75)
    valid = np.isfinite(detrended)
    if np.sum(valid) < 100:
        return None

    return _sample_from_lightcurve(
        tic=tic,
        time=time[valid],
        raw_norm=injected_raw[valid],
        detrended=detrended[valid],
        meta=meta,
        period=period,
        t0=t0,
        duration=dur,
        label=1,
        source=source_tag,
        snap_to_bls=False,
        min_pos_snr=5.5,
    )


def _process_worker(task):
    """Run fetch -> detrend -> BLS -> fold in an isolated process so astropy/lightkurve stdout stays safe."""
    mode = task["mode"]
    tic = task["tic"]
    sector = task.get("sector")
    try:
        lc, meta = fetch_lightcurve(tic, sector_num=sector)
        if lc is None:
            return None

        if mode == "ephem":
            max_n = 0.08 if task["label"] == 0 else 0.05
            time, raw_norm, detrended = clean_and_detrend(lc, max_noise=max_n)
            if time is None:
                return None
            return _sample_from_lightcurve(
                tic, time, raw_norm, detrended, meta,
                task["period"], task["t0"], task["duration"],
                label=task["label"], source=task["source"], snap_to_bls=True,
            )
        elif mode == "bg_bls":
            time, raw_norm, detrended = clean_and_detrend(lc, max_noise=0.05)
            if time is None:
                return None
            bls_res = run_bls_search(time, detrended)
            return _sample_from_lightcurve(
                tic, time, raw_norm, detrended, meta,
                bls_res["period"], bls_res["t0"], bls_res["duration"],
                label=0, source="real_bg_bls",
            )
        elif mode == "inject":
            return _inject_batman_into_real(tic, lc, meta)
    except Exception:
        return None


def _run_pool_until(tasks, target_count, seen_tics, label_tag, max_workers=8):
    collected = []
    # Submit in small waves so we don't queue hundreds of extra downloads once target_count is reached
    wave_size = max(target_count + 20, max_workers * 4)
    idx = 0
    while len(collected) < target_count and idx < len(tasks):
        wave = [t for t in tasks[idx : idx + wave_size] if t["tic"] not in seen_tics]
        idx += wave_size
        if not wave:
            continue
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            futures = [pool.submit(_process_worker, t) for t in wave]
            for fut in as_completed(futures):
                res = fut.result()
                if res is not None and res["tic"] not in seen_tics:
                    seen_tics.add(res["tic"])
                    collected.append(res)
                    if len(collected) % 20 == 0 or len(collected) == target_count:
                        print(f"[{label_tag}] {len(collected)}/{target_count}")
                    if len(collected) >= target_count:
                        for f in futures:
                            f.cancel()
                        break
    return collected


def _save_npz(samples, output_path):
    np.savez_compressed(
        output_path,
        global_view=np.stack([s["global_view"] for s in samples])[..., np.newaxis],
        local_view=np.stack([s["local_view"] for s in samples])[..., np.newaxis],
        odd_even_view=np.stack([s["odd_even_view"] for s in samples]),
        scalars=np.stack([s["scalars"] for s in samples]),
        labels=np.array([s["label"] for s in samples], dtype=np.float32),
        tics=np.array([s["tic"] for s in samples]),
        sources=np.array([s["source"] for s in samples]),
    )


def _load_existing_npz(output_path):
    d = np.load(output_path, allow_pickle=False)
    samples = []
    for i in range(len(d["labels"])):
        samples.append({
            "global_view": d["global_view"][i, :, 0],
            "local_view": d["local_view"][i, :, 0],
            "odd_even_view": d["odd_even_view"][i],
            "scalars": d["scalars"][i],
            "label": int(d["labels"][i]),
            "tic": str(d["tics"][i]),
            "source": str(d["sources"][i]),
        })
    return samples


def build_dataset(
    output_path="vetting_dataset.npz",
    n_real_pos=140,
    n_injected_pos=220,
    n_eb_neg=160,
    n_bg_neg=180,
    sector=21,
    resume=True,
):
    samples = []
    seen_tics = set()

    if resume and os.path.exists(output_path):
        samples = _load_existing_npz(output_path)
        seen_tics.update(s["tic"] for s in samples)
        print(f"Resumed {len(samples)} existing samples from {output_path}")

    # Never train on our locked blind faint-planet benchmark TICs
    if os.path.exists("faint_benchmark_holdout.json"):
        with open("faint_benchmark_holdout.json") as f:
            holdout_tics = {str(x["tic"]) for x in json.load(f)}
        seen_tics.update(holdout_tics)
        print(f"Locked {len(holdout_tics)} blind faint-planet benchmark TICs out of training")

    # 1. Real planets & PCs
    existing_pos = sum(1 for s in samples if s["source"] in ("real_planet", "real_toi_pc"))
    need_pos = max(0, n_real_pos - existing_pos)
    if need_pos > 0:
        pos_df = fetch_planet_ephemerides()
        pos_df = pos_df[~pos_df["tic"].isin(seen_tics)]
        pos_tasks = [
            {
                "mode": "ephem", "tic": r["tic"], "period": r["period"],
                "t0": r["t0"], "duration": r["duration"], "label": 1, "source": r["source"],
            }
            for _, r in pos_df.head(need_pos * 3).iterrows()
        ]
        print(f"Building real positive samples (need={need_pos})...")
        pos_samples = _run_pool_until(pos_tasks, need_pos, seen_tics, "real_pos")
        samples.extend(pos_samples)
        if samples:
            _save_npz(samples, output_path)
    else:
        print(f"Skipping real_pos (already have {existing_pos}/{n_real_pos})")

    # 2. Real Prsa+22 EBs & TOI False Positives
    existing_eb = sum(1 for s in samples if s["source"] in ("real_eb", "real_toi_fp"))
    need_eb = max(0, n_eb_neg - existing_eb)
    if need_eb > 0:
        eb_df = fetch_eb_and_fp_ephemerides()
        eb_df = eb_df[~eb_df["tic"].isin(seen_tics)]
        eb_tasks = [
            {
                "mode": "ephem", "tic": r["tic"], "period": r["period"],
                "t0": r["t0"], "duration": r["duration"], "label": 0, "source": r["source"],
            }
            for _, r in eb_df.head(need_eb * 3).iterrows()
        ]
        print(f"Building real EB/FP samples (need={need_eb})...")
        eb_samples = _run_pool_until(eb_tasks, need_eb, seen_tics, "real_eb_fp")
        samples.extend(eb_samples)
        if samples:
            _save_npz(samples, output_path)
    else:
        print(f"Skipping real_eb_fp (already have {existing_eb}/{n_eb_neg})")

    # 3. Real faint Tmag 13.5-16.0 light curves across TGLC patches (sparse + dense fields)
    excluded = fetch_excluded_tic_set() | seen_tics
    tglc_stars = []
    for target_name, sec, sz, cap in [
        ("TIC 137728956", 21, 50, 160),
        ("TIC 158393923", 14, 45, 260),
    ]:
        print(f"Extracting faint (13.5 < Tmag <= 16.0) TGLC stars around {target_name} (S{sec}, size={sz})...")
        try:
            patch = [
                (tic, lc, meta)
                for tic, lc, meta in fetch_tglc_patch(target_name, sector_num=sec, min_tmag=13.5, max_tmag=16.0, max_stars=cap, size=sz)
                if tic not in excluded
            ]
            print(f"  -> {len(patch)} clean faint TGLC stars")
            tglc_stars.extend(patch)
            excluded.update(t for t, _, _ in patch)
        except Exception as e:
            print(f"  Warning: TGLC patch {target_name} failed ({e}); continuing with remaining sources.")

    random.shuffle(tglc_stars)
    t_mid = len(tglc_stars) // 2
    got_bg = sum(1 for s in samples if s["source"] in ("real_tglc_bg_bls", "real_bg_bls"))
    for idx_bg, (tic, lc, meta) in enumerate(tglc_stars[:t_mid], 1):
        if got_bg >= n_bg_neg:
            break
        if tic in seen_tics:
            continue
        time, raw_norm, detrended = clean_and_detrend(lc, max_noise=0.12)
        if time is None:
            continue
        bls_res = run_bls_search(time, detrended)
        s = _sample_from_lightcurve(
            tic, time, raw_norm, detrended, meta,
            bls_res["period"], bls_res["t0"], bls_res["duration"], label=0, source="real_tglc_bg_bls",
        )
        if s is not None:
            seen_tics.add(tic)
            samples.append(s)
            got_bg += 1
            if got_bg % 20 == 0:
                print(f"  [tglc_bg] {got_bg}/{n_bg_neg} (checked {idx_bg}/{t_mid})")

    got_inj = sum(1 for s in samples if s["source"] in ("injected_tglc", "injected_real_bg"))
    for idx_inj, (tic, lc, meta) in enumerate(tglc_stars[t_mid:], 1):
        if got_inj >= n_injected_pos:
            break
        if tic in seen_tics:
            continue
        s = _inject_batman_into_real(tic, lc, meta, source_tag="injected_tglc")
        if s is not None:
            seen_tics.add(tic)
            samples.append(s)
            got_inj += 1
            if got_inj % 20 == 0:
                print(f"  [tglc_inj] {got_inj}/{n_injected_pos} (checked {idx_inj}/{len(tglc_stars) - t_mid})")
    print(f"After TGLC patches -> bg_neg={got_bg}/{n_bg_neg}, injected={got_inj}/{n_injected_pos}")
    if samples:
        _save_npz(samples, output_path)

    # 4. Top up remaining bg_neg / injected_pos from MAST Sector 21 faint stars (Tmag >= 12.5)
    rem_bg = max(0, n_bg_neg - got_bg)
    rem_inj = max(0, n_injected_pos - got_inj)
    if rem_bg > 0 or rem_inj > 0:
        bg_tics = fetch_sector_background_tics(
            sector=sector, excluded=excluded | seen_tics, min_tmag=12.5, max_count=(rem_bg + rem_inj) * 3
        )
        mid = len(bg_tics) // 2
        neg_tasks = [{"mode": "bg_bls", "tic": t, "sector": sector} for t in bg_tics[:mid]]
        inj_tasks = [{"mode": "inject", "tic": t, "sector": sector} for t in bg_tics[mid:]]

        if rem_bg > 0:
            print(f"Topping up background BLS negative samples (need={rem_bg})...")
            bg_samples = _run_pool_until(neg_tasks, rem_bg, seen_tics, "real_bg_neg")
            samples.extend(bg_samples)
            if samples:
                _save_npz(samples, output_path)

        if rem_inj > 0:
            print(f"Topping up transit-injected positive samples (need={rem_inj})...")
            inj_samples = _run_pool_until(inj_tasks, rem_inj, seen_tics, "injected_pos")
            samples.extend(inj_samples)

    if not samples:
        raise RuntimeError("No samples collected.")

    _save_npz(samples, output_path)
    print(f"Saved {len(samples)} total samples -> {output_path}")


if __name__ == "__main__":
    build_dataset()
