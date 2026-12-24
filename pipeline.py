from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote_plus
import xml.etree.ElementTree as ET
from astropy.io import fits
import lightkurve as lk
import numpy as np
import requests
from scipy.interpolate import interp1d
from scipy.stats import median_abs_deviation
from wotan import flatten as wotan_flatten


def _read_tglc_fits(fp, sector_num=None, min_tmag=None, max_tmag=None):
    """Parse one TGLC FITS file into (tic, full_time, flux_masked, good_mask, meta) or None."""
    with fits.open(fp, memmap=False) as hdul:
        hdr = hdul[0].header
        tmag = _safe_float(hdr.get("TESSMAG"))
        if min_tmag is not None and (tmag is None or tmag < min_tmag):
            return None
        if max_tmag is not None and (tmag is None or tmag > max_tmag):
            return None

        tic = str(hdr.get("TICID", "")).strip()
        if not tic.isdigit():
            tic = str(hdr.get("OBJECT", Path(fp).stem)).replace(" ", "_")

        data = hdul[1].data
        time = np.asarray(data["time"], dtype=np.float64)
        col = "cal_psf_flux" if "cal_psf_flux" in data.columns.names else "psf_flux"
        flux = np.asarray(data[col], dtype=np.float64)
        tflags = np.asarray(data["TESS_flags"], dtype=int) if "TESS_flags" in data.columns.names else np.zeros(len(time), dtype=int)
        gflags = np.asarray(data["TGLC_flags"], dtype=int) if "TGLC_flags" in data.columns.names else np.zeros(len(time), dtype=int)

    good = np.isfinite(time) & np.isfinite(flux) & (flux > 0) & (tflags == 0) & (gflags == 0)
    if np.sum(good) < 100:
        return None

    fname = Path(fp).name
    gaia_id = None
    if "gaiaid-" in fname:
        gaia_id = fname.split("gaiaid-", 1)[1].split("-s", 1)[0]
    elif str(hdr.get("OBJECT", "")).startswith("Gaia DR3 "):
        cand_g = str(hdr.get("OBJECT", "")).replace("Gaia DR3 ", "").strip()
        if cand_g.isdigit():
            gaia_id = cand_g

    flux_masked = np.where(good, flux, np.nan)
    meta = {
        "tmag": tmag,
        "rad": _safe_float(hdr.get("RADIUS")),
        "teff": _safe_float(hdr.get("TEFF")),
        "ra": _safe_float(hdr.get("RA_OBJ")),
        "dec": _safe_float(hdr.get("DEC_OBJ")),
        "gaia_id": gaia_id,
        "sector": hdr.get("SECTOR", sector_num),
        "author": "TGLC_PSF",
        "fits_path": str(fp),
    }
    return tic, time, flux_masked, good, meta


def fetch_tglc_lightcurve(tic_id, sector_num=21, cache_dir=".tglc_cache", size=35):
    """Extract a PSF-deblended light curve via TGLC (handles crowded faint stars down to Tmag=16)."""
    from tglc.quick_lc import tglc_lc

    out_dir = Path(cache_dir) / f"TIC_{tic_id}_s{sector_num}"
    out_dir.mkdir(parents=True, exist_ok=True)
    fits_files = list(out_dir.rglob("*.fits"))

    if not fits_files:
        tglc_lc(
            target=f"TIC {tic_id}",
            local_directory=str(out_dir),
            size=size,
            save_aper=False,
            get_all_lc=False,
            first_sector_only=True,
            sector=sector_num,
            prior=None,
        )
        fits_files = list(out_dir.rglob("*.fits"))

    if not fits_files:
        return None, {}

    parsed = _read_tglc_fits(fits_files[0], sector_num=sector_num)
    if parsed is None:
        return None, {}
    _, time, _, good, meta = parsed
    return lk.TessLightCurve(time=time[good], flux=parsed[2][good]), meta


def lookup_tic_list_metadata(tic_ids, batch_size=250):
    """Fetch TIC Tmag, radius, and Teff in safe ID batches (avoids dense galactic cone-search hangs)."""
    from astroquery.mast import Catalogs

    info = {}
    clean_ids = [str(t).strip() for t in tic_ids if str(t).strip().isdigit()]
    for i in range(0, len(clean_ids), batch_size):
        batch = clean_ids[i : i + batch_size]
        try:
            cat = Catalogs.query_criteria(catalog="Tic", ID=batch)
            for row in cat:
                tic = str(row["ID"]).strip()
                if tic.isdigit():
                    info[tic] = {
                        "tmag": _safe_float(row["Tmag"]),
                        "rad": _safe_float(row["rad"]),
                        "teff": _safe_float(row["Teff"]),
                    }
        except Exception:
            continue
    return info


def fetch_tglc_patch(center_target="TIC 137728956", sector_num=21, cache_dir=".tglc_cache", min_tmag=13.5, max_tmag=16.0, max_stars=300, size=50):
    """Run one TGLC patch (get_all_lc=True) to extract faint Tmag 13.5-16 stars directly from FFIs."""
    from tglc.quick_lc import tglc_lc

    out_dir = Path(cache_dir) / f"patch_{str(center_target).replace(' ', '_')}_s{sector_num}"
    out_dir.mkdir(parents=True, exist_ok=True)
    fits_files = list(out_dir.rglob("*.fits"))

    if not fits_files:
        tglc_lc(
            target=str(center_target),
            local_directory=str(out_dir),
            size=size,
            save_aper=False,
            get_all_lc=True,
            first_sector_only=True,
            sector=sector_num,
            prior=None,
        )
        fits_files = list(out_dir.rglob("*.fits"))

    print(f"Scanning {len(fits_files)} cached TGLC FITS files for Tmag in [{min_tmag}, {max_tmag}]...")
    raw_entries = []
    need_meta_tics = []
    for fp in fits_files:
        try:
            parsed = _read_tglc_fits(fp, sector_num=sector_num, min_tmag=min_tmag, max_tmag=max_tmag)
            if parsed is None:
                continue
            tic, time, flux_masked, good, meta = parsed
            if (meta["rad"] is None or meta["teff"] is None) and tic.isdigit():
                need_meta_tics.append(tic)
            raw_entries.append((tic, lk.TessLightCurve(time=time[good], flux=flux_masked[good]), meta))
            if len(raw_entries) >= max_stars:
                break
        except Exception:
            continue

    tic_meta = lookup_tic_list_metadata(need_meta_tics) if need_meta_tics else {}
    results = []
    for tic, lc, meta in raw_entries:
        extra = tic_meta.get(tic, {})
        if meta["rad"] is None:
            meta["rad"] = extra.get("rad")
        if meta["teff"] is None:
            meta["teff"] = extra.get("teff")
        results.append((tic, lc, meta))
    return results


def _list_s3_tglc_keys(sector_num, cam, ccd, max_keys=6000, skip_keys=0):
    """List pre-extracted TGLC FITS keys on STScI's public S3 bucket without credentials."""
    base = "https://stpubdata.s3.amazonaws.com/"
    prefix = f"mast/hlsp/tglc/s{int(sector_num):04d}/cam{int(cam)}-ccd{int(ccd)}/"
    ns = "{http://s3.amazonaws.com/doc/2006-03-01/}"
    keys = []
    seen_total = 0
    token = None
    sess = requests.Session()

    while len(keys) < max_keys:
        url = f"{base}?list-type=2&prefix={quote_plus(prefix)}&max-keys=1000"
        if token:
            url += f"&continuation-token={quote_plus(token)}"
        resp = sess.get(url, timeout=30)
        resp.raise_for_status()
        root = ET.fromstring(resp.text)
        for elem in root.findall(f".//{ns}Contents/{ns}Key"):
            k = elem.text or ""
            if k.endswith(".fits"):
                if seen_total >= skip_keys:
                    keys.append(k)
                    if len(keys) >= max_keys:
                        break
                seen_total += 1
        is_trunc = root.findtext(f".//{ns}IsTruncated", default="false").lower() == "true"
        token = root.findtext(f".//{ns}NextContinuationToken")
        if not is_trunc or not token:
            break
    return keys


def fetch_s3_tglc_sector(
    sector_num=21,
    cam=4,
    ccd=4,
    cache_dir=".tglc_cache",
    min_tmag=13.5,
    max_tmag=16.0,
    max_stars=3000,
    exclude_tics=None,
    skip_keys=0,
    max_workers=24,
    enrich_meta=False,
):
    """
    Download pre-extracted TGLC FITS directly from STScI S3 and return a shared-grid matrix
    (time_ref, flux_matrix, entries) ready for vectorized GPU BLS screening.
    """
    out_dir = Path(cache_dir) / "s3" / f"s{int(sector_num):04d}_cam{int(cam)}_ccd{int(ccd)}"
    out_dir.mkdir(parents=True, exist_ok=True)

    # TGLC FITS span ~T<=16 and roughly 55-75% fall in [13.5, 16.0]; fetch a small buffer of keys
    key_budget = max(int(max_stars * 1.9) + 300, max_stars)
    local_files = sorted(out_dir.glob("*.fits"))
    if len(local_files) < key_budget and skip_keys == 0:
        keys = _list_s3_tglc_keys(sector_num, cam, ccd, max_keys=key_budget, skip_keys=skip_keys)
    elif skip_keys > 0:
        keys = _list_s3_tglc_keys(sector_num, cam, ccd, max_keys=key_budget, skip_keys=skip_keys)
    else:
        keys = []

    if keys:
        to_get = []
        for k in keys:
            dst = out_dir / Path(k).name
            if not dst.exists() or dst.stat().st_size < 4096:
                to_get.append((k, dst))

        if to_get:
            print(f"Downloading {len(to_get)} pre-extracted S3 TGLC FITS (S{sector_num} cam{cam}-ccd{ccd})...")
            base = "https://stpubdata.s3.amazonaws.com/"
            sess = requests.Session()
            adapter = requests.adapters.HTTPAdapter(pool_connections=max_workers, pool_maxsize=max_workers)
            sess.mount("https://", adapter)

            def _dl(item):
                key, dst = item
                try:
                    r = sess.get(base + key, timeout=20)
                    if r.status_code == 200 and len(r.content) > 4096:
                        dst.write_bytes(r.content)
                        return True
                except Exception:
                    return False
                return False

            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                ok_cnt = sum(1 for ok in pool.map(_dl, to_get) if ok)
            print(f"  Fetched {ok_cnt}/{len(to_get)} FITS files to {out_dir}")

        local_files = [out_dir / Path(k).name for k in keys if (out_dir / Path(k).name).exists()]

    exclude_set = set(exclude_tics) if exclude_tics else set()
    time_ref = None
    flux_rows = []
    entries = []
    need_meta_tics = []

    for fp in local_files:
        try:
            parsed = _read_tglc_fits(fp, sector_num=sector_num, min_tmag=min_tmag, max_tmag=max_tmag)
            if parsed is None:
                continue
            tic, time, flux_masked, _, meta = parsed
            if tic in exclude_set:
                continue
            if time_ref is None:
                time_ref = time
            elif len(time) != len(time_ref) or not np.allclose(time, time_ref, atol=1e-3, equal_nan=True):
                continue

            flux_rows.append(flux_masked.astype(np.float32))
            entries.append({"tic": tic, "sector": int(meta.get("sector") or sector_num), "meta": meta})
            if (meta["rad"] is None or meta["teff"] is None) and tic.isdigit():
                need_meta_tics.append(tic)

            if len(entries) >= max_stars:
                break
        except Exception:
            continue

    if not entries:
        return None, np.empty((0, 0), dtype=np.float32), []

    if enrich_meta and need_meta_tics:
        tic_meta = lookup_tic_list_metadata(need_meta_tics)
        for ent in entries:
            extra = tic_meta.get(ent["tic"], {})
            if ent["meta"]["rad"] is None:
                ent["meta"]["rad"] = extra.get("rad")
            if ent["meta"]["teff"] is None:
                ent["meta"]["teff"] = extra.get("teff")

    flux_matrix = np.vstack(flux_rows)
    print(f"Loaded {len(entries)} unexcluded faint TGLC curves onto grid T={len(time_ref)} (S{sector_num} cam{cam}-ccd{ccd})")
    return time_ref, flux_matrix, entries


def fetch_s3_tglc_multisector(
    tic_id,
    gaia_id=None,
    alt_gaia_id=None,
    min_sector=1,
    max_sectors=13,
    cache_dir=".tglc_cache",
    max_workers=8,
):
    """
    Fetch and stitch pre-extracted S3 TGLC sectors (Cycle 1-4, Sectors 1-55) for one target in ~1-3s.
    Returns (stitched_lc, loaded_sectors) or (None, []).
    """
    from astroquery.mast import Catalogs, Tesscut

    if not gaia_id and str(tic_id).isdigit():
        try:
            cat = Catalogs.query_criteria(catalog="Tic", ID=str(tic_id))
            if len(cat) > 0:
                gval = str(cat[0]["GAIA"]).strip()
                if gval.isdigit():
                    gaia_id = gval
        except Exception:
            pass
    cand_gids = [str(g).strip() for g in (gaia_id, alt_gaia_id) if g and str(g).strip().isdigit()]
    if not cand_gids:
        return None, []

    # Fast-path: load directly from local S3 multi-sector disk cache when already populated
    downloaded = []
    for gid in dict.fromkeys(cand_gids):
        out_dir = Path(cache_dir) / "s3_multi" / gid
        if out_dir.exists():
            cached = []
            for fp in sorted(out_dir.glob("s*.fits")):
                if fp.stat().st_size < 4096:
                    continue
                try:
                    sec_num = int(fp.name[1:5])
                except ValueError:
                    continue
                if int(min_sector) <= sec_num <= 55:
                    cached.append((sec_num, fp))
            if len(cached) >= 2:
                downloaded = cached[:max_sectors]
                break

    if not downloaded:
        try:
            sec_tab = Tesscut.get_sectors(object_name=f"TIC {tic_id}") if str(tic_id).isdigit() else []
        except Exception:
            sec_tab = []
        if len(sec_tab) == 0:
            return None, []

        # STScI S3 HLSP covers TESS Sectors 1-55
        targets = [
            (int(r["sector"]), int(r["camera"]), int(r["ccd"]))
            for r in sec_tab
            if int(min_sector) <= int(r["sector"]) <= 55
        ][:max_sectors]
        if not targets:
            return None, []

        base = "https://stpubdata.s3.amazonaws.com/"
        sess = requests.Session()
        adapter = requests.adapters.HTTPAdapter(pool_connections=max_workers, pool_maxsize=max_workers)
        sess.mount("https://", adapter)

        for gid in dict.fromkeys(cand_gids):
            out_dir = Path(cache_dir) / "s3_multi" / gid
            out_dir.mkdir(parents=True, exist_ok=True)
            # TGLC S3 folders prepend "00" before splitting into 4-digit chunks, even for <19-digit Gaia IDs
            gpad_cands = list(dict.fromkeys([("00" + gid).ljust(16, "0"), gid.zfill(21)]))

            def _fetch_one(sec_cam_ccd):
                s, cam, ccd = sec_cam_ccd
                dst = out_dir / f"s{s:04d}_cam{cam}_ccd{ccd}.fits"
                if not dst.exists() or dst.stat().st_size < 4096:
                    fetched_bytes = None
                    for gpad in gpad_cands:
                        key = (
                            f"mast/hlsp/tglc/s{s:04d}/cam{cam}-ccd{ccd}/"
                            f"{gpad[0:4]}/{gpad[4:8]}/{gpad[8:12]}/{gpad[12:16]}/"
                            f"hlsp_tglc_tess_ffi_gaiaid-{gid}-s{s:04d}-cam{cam}-ccd{ccd}_tess_v1_llc.fits"
                        )
                        try:
                            r = sess.get(base + key, timeout=15)
                            if r.status_code == 200 and len(r.content) >= 4096:
                                fetched_bytes = r.content
                                break
                        except Exception:
                            continue
                    if fetched_bytes is None:
                        return None
                    dst.write_bytes(fetched_bytes)
                return (s, dst)

            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                downloaded = [res for res in pool.map(_fetch_one, targets) if res is not None]
            if downloaded:
                break

    lcs, loaded_secs = [], []
    for s, fp in downloaded:
        try:
            parsed = _read_tglc_fits(fp, sector_num=s)
            if parsed is None:
                continue
            _, time, flux_masked, good, _ = parsed
            lcs.append(lk.TessLightCurve(time=time[good], flux=flux_masked[good]).normalize())
            loaded_secs.append(s)
        except Exception:
            continue

    if not lcs:
        return None, []
    stitched = lk.LightCurveCollection(lcs).stitch() if len(lcs) > 1 else lcs[0]
    return stitched, loaded_secs


def fetch_lightcurve(tic_id, sector_num=None, prefer_tglc=False, allow_tglc=False, stitch_sectors=False):
    """Grab the best available TESS light curve (SPOC/TESS-SPOC/QLP, or TGLC PSF for faint stars)."""
    if prefer_tglc and sector_num is not None:
        try:
            lc, meta = fetch_tglc_lightcurve(tic_id, sector_num=sector_num)
            if lc is not None:
                return lc, meta
        except Exception:
            pass

    authors = ("SPOC", "TESS-SPOC", "QLP")
    if sector_num is not None:
        search_query = lk.search_lightcurve(f"TIC {tic_id}", sector=sector_num, author=authors)
    else:
        search_query = lk.search_lightcurve(f"TIC {tic_id}", author=authors)

    if search_query is None or len(search_query) == 0:
        if not allow_tglc:
            return None, {}
        try:
            if sector_num is not None:
                return fetch_tglc_lightcurve(tic_id, sector_num=sector_num)
            from astroquery.mast import Tesscut
            sec_tab = Tesscut.get_sectors(object_name=f"TIC {tic_id}")
            avail = [int(s) for s in sec_tab["sector"]] if len(sec_tab) > 0 else []
            if not avail:
                return None, {}
            target_secs = avail[:3] if stitch_sectors else avail[:1]
            lcs, last_meta = [], {}
            for s in target_secs:
                lc_s, meta_s = fetch_tglc_lightcurve(tic_id, sector_num=s)
                if lc_s is not None:
                    lcs.append(lc_s.normalize())
                    last_meta = meta_s
            if not lcs:
                return None, {}
            stitched = lk.LightCurveCollection(lcs).stitch() if len(lcs) > 1 else lcs[0]
            last_meta["sector"] = target_secs[0]
            return stitched, last_meta
        except Exception:
            return None, {}

    if stitch_sectors and sector_num is None and len(search_query) > 1:
        # Stitch multiple sectors for CVZ / multi-sector targets (boosts SNR by ~sqrt(N_sectors))
        best_author = search_query.table["author"][0]
        same_author = search_query[search_query.table["author"] == best_author]
        lc_col = same_author[:6].download_all()
        if lc_col is None or len(lc_col) == 0:
            return None, {}
        lc = lc_col.stitch()
    else:
        lc = search_query[0].download()

    if lc is None:
        return None, {}

    if "pdcsap_flux" in lc.columns:
        lc = lc.select_flux("pdcsap_flux")

    meta = {
        "tmag": _safe_float(lc.meta.get("TESSMAG")),
        "rad": _safe_float(lc.meta.get("RADIUS")),
        "teff": _safe_float(lc.meta.get("TEFF")),
        "sector": lc.meta.get("SECTOR", sector_num),
        "author": lc.meta.get("AUTHOR", ""),
    }
    return lc, meta


def _safe_float(val):
    try:
        if val is None or np.isnan(float(val)):
            return None
        return float(val)
    except (TypeError, ValueError):
        return None


def clean_and_detrend(lc, window_length=0.75, max_noise=0.05):
    """Clean quality flags/outliers and detrend stellar variability with biweight."""
    # Asymmetric clip: drop upward flares/cosmic rays, keep deep transits intact
    cleaned = lc.remove_nans().remove_outliers(sigma_upper=4, sigma_lower=10)
    if len(cleaned) < 100:
        return None, None, None

    time = np.asarray(cleaned.time.value, dtype=np.float64)
    raw_flux = np.asarray(cleaned.flux.value, dtype=np.float64)

    # Sort by time just in case
    order = np.argsort(time)
    time = time[order]
    raw_flux = raw_flux[order]

    med = np.median(raw_flux)
    if med == 0 or not np.isfinite(med):
        return None, None, None
    raw_norm = raw_flux / med

    # Biweight detrending leaves sharp transits alone while taking out rotation/spots
    detrended, trend = wotan_flatten(
        time,
        raw_norm,
        method="biweight",
        window_length=window_length,
        return_trend=True,
    )

    mask = np.isfinite(detrended) & np.isfinite(time)
    time = time[mask]
    raw_norm = raw_norm[mask]
    detrended = detrended[mask]

    if len(time) < 100:
        return None, None, None

    # Estimate high-frequency noise with MAD so outliers don't inflate scatter
    noise_mad = float(median_abs_deviation(detrended, scale="normal"))
    if noise_mad > max_noise or not np.isfinite(noise_mad):
        return None, None, None

    return time, raw_norm, detrended


def _bin_phase_view(phase, flux, phase_min, phase_max, n_bins):
    """Median-bin a phase-folded curve onto a uniform grid, filling empty bins."""
    edges = np.linspace(phase_min, phase_max, n_bins + 1)
    binned = np.full(n_bins, np.nan, dtype=np.float64)

    in_window = (phase >= phase_min) & (phase <= phase_max)
    if not np.any(in_window):
        return np.zeros(n_bins, dtype=np.float32)

    p_win = phase[in_window]
    f_win = flux[in_window]
    idx = np.clip(np.digitize(p_win, edges) - 1, 0, n_bins - 1)

    for b in range(n_bins):
        pts = f_win[idx == b]
        if len(pts) > 0:
            binned[b] = np.median(pts)

    # Interpolate across small gaps so the CNN doesn't see sudden zeros
    valid = np.isfinite(binned)
    if not np.any(valid):
        return np.zeros(n_bins, dtype=np.float32)
    if not np.all(valid):
        x = np.arange(n_bins)
        binned = np.interp(x, x[valid], binned[valid])

    return binned.astype(np.float32)


def build_folded_views(
    time,
    flux,
    period,
    t0,
    duration,
    global_bins=201,
    local_bins=61,
):
    """
    Build AstroNet-style phase-folded views centered at 0 baseline:
      - global_view: full orbit [-0.5, 0.5]
      - local_view: zoomed around transit [-2.5*dur, +2.5*dur]
      - odd_view / even_view: separate folds of odd & even transits (catches EBs)
    """
    # Wrap phases to [-0.5, 0.5] with transit center at 0.0
    cycle = np.floor((time - t0) / period + 0.5)
    phase = ((time - t0) / period + 0.5) % 1.0 - 0.5

    # Out-of-transit baseline (avoid primary & secondary regions)
    half_dur_phase = max(duration / period, 0.01)
    oot_mask = (np.abs(phase) > max(1.5 * half_dur_phase, 0.05)) & (np.abs(phase) < 0.42)
    baseline = np.median(flux[oot_mask]) if np.sum(oot_mask) >= 10 else np.median(flux)
    centered = flux - baseline

    # Local window covers ~2.5 transit durations on each side (clamped to sensible bounds)
    local_half_phase = float(np.clip(2.5 * (duration / period), 0.02, 0.25))

    global_raw = _bin_phase_view(phase, centered, -0.5, 0.5, global_bins)
    local_raw = _bin_phase_view(phase, centered, -local_half_phase, local_half_phase, local_bins)

    odd_mask = (cycle % 2) == 1
    even_mask = (cycle % 2) == 0
    odd_raw = (
        _bin_phase_view(phase[odd_mask], centered[odd_mask], -local_half_phase, local_half_phase, local_bins)
        if np.any(odd_mask)
        else local_raw.copy()
    )
    even_raw = (
        _bin_phase_view(phase[even_mask], centered[even_mask], -local_half_phase, local_half_phase, local_bins)
        if np.any(even_mask)
        else local_raw.copy()
    )

    # Scale all views by the same transit amplitude (or 3*MAD floor so pure noise stays small)
    mad = float(median_abs_deviation(centered[oot_mask], scale="normal")) if np.sum(oot_mask) >= 10 else float(median_abs_deviation(centered, scale="normal"))
    dip_scale = max(abs(float(np.min(local_raw))), 3.0 * mad, 1e-4)

    global_view = np.clip(global_raw / dip_scale, -2.5, 2.5).astype(np.float32)
    local_view = np.clip(local_raw / dip_scale, -2.5, 2.5).astype(np.float32)
    odd_view = np.clip(odd_raw / dip_scale, -2.5, 2.5).astype(np.float32)
    even_view = np.clip(even_raw / dip_scale, -2.5, 2.5).astype(np.float32)

    return {
        "global_view": global_view,
        "local_view": local_view,
        "odd_view": odd_view,
        "even_view": even_view,
        "dip_scale": float(dip_scale),
        "oot_mad": float(mad),
    }


def process_single_target(tic_id, sector_num=None, target_length=2000, max_noise=0.04, window_length=0.75, return_raw=False):
    """Legacy wrapper kept for older scripts; uses the new wotan detrending."""
    lc, _ = fetch_lightcurve(tic_id, sector_num=sector_num)
    if lc is None:
        return (None, None, None) if return_raw else None

    time, raw_norm, detrended = clean_and_detrend(lc, window_length=window_length, max_noise=max_noise)
    if time is None:
        return (None, None, None) if return_raw else None

    grid = np.linspace(time.min(), time.max(), target_length)
    interp_fn = interp1d(time, detrended, kind="linear", fill_value="extrapolate")
    vec = np.clip(interp_fn(grid), 0.85, 1.15)
    vec = (vec / np.median(vec)).astype(np.float32)

    if return_raw:
        return vec, time, detrended
    return vec
