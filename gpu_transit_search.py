import math
import numpy as np
import torch


def _nanmedian_rows(x, valid):
    """Exact row-wise median over masked entries (avoids torch.nanmedian quirks on all-NaN rows)."""
    # Replace invalid points with +inf/-inf or gather valid per row? Wait: sorting with inf shifts valid left/right,
    # simpler: map invalid to nan and use torch.nanmedian, then zero out rows with < 20 valid points.
    x_masked = torch.where(valid, x, torch.tensor(float("nan"), device=x.device, dtype=x.dtype))
    med = torch.nanmedian(x_masked, dim=1, keepdim=True).values
    return torch.nan_to_num(med, nan=1.0)


def detrend_batch_gpu(time_arr, flux_matrix, window_length=0.75, n_iter=3):
    """
    Vectorized time-domain Tukey biweight IRLS detrending on CUDA across N stars sharing one time grid.

    Returns:
      detrended: [N, T] float32 centered around 1.0 (invalid/flare points filled with 1.0)
      valid_bls: [N, T] bool mask of points safe for transit search (flares clipped, dips kept)
      stats: dict of numpy arrays (raw_mad, det_mad, flare_sigma, n_burst, valid_count)
    """
    device = flux_matrix.device
    time_t = torch.as_tensor(time_arr, device=device, dtype=torch.float32)
    N, T = flux_matrix.shape

    valid = torch.isfinite(flux_matrix) & (flux_matrix > 0)
    valid_count = valid.sum(dim=1)

    med = _nanmedian_rows(flux_matrix, valid)
    med = torch.where(med > 0, med, torch.ones_like(med))
    raw_norm = torch.where(valid, flux_matrix / med, torch.ones_like(flux_matrix))

    # Measure raw variability BEFORE clipping flares/transits (matches extreme_variability check)
    raw_dev = torch.abs(raw_norm - 1.0)
    raw_mad = 1.4826 * _nanmedian_rows(raw_dev, valid).squeeze(1)

    # Asymmetric sigma clip prior to continuum fitting: drop >4 sigma cosmic rays/flares, keep dips
    work_valid = valid & ((raw_norm - 1.0) < 4.0 * raw_mad.unsqueeze(1).clamp(min=1e-4))
    work_valid = work_valid & ((1.0 - raw_norm) < 12.0 * raw_mad.unsqueeze(1).clamp(min=1e-4))

    # Precompute symmetric quartic kernel in time [T, T] so TESS orbit gaps are handled naturally
    half_win = 0.5 * float(window_length)
    dt = torch.abs(time_t[:, None] - time_t[None, :])
    u = torch.clamp(dt / max(half_win, 1e-3), max=1.0)
    W = (1.0 - u * u) ** 2
    W = torch.where(dt <= half_win, W, torch.zeros_like(W))

    weights = work_valid.float()
    trend = torch.ones_like(raw_norm)
    for _ in range(n_iter):
        denom = (weights @ W).clamp(min=1e-6)
        trend = ((weights * raw_norm) @ W) / denom
        trend = torch.where(trend > 0.1, trend, torch.ones_like(trend))
        resid = raw_norm - trend
        scale = (1.4826 * _nanmedian_rows(torch.abs(resid), work_valid)).clamp(min=1e-4)
        z = resid / (4.685 * scale)
        biweight = torch.where(torch.abs(z) < 1.0, (1.0 - z * z) ** 2, torch.zeros_like(z))
        # Downweight deep dips during continuum estimation while keeping weights finite
        weights = torch.where(work_valid, torch.where(resid < -2.5 * scale, biweight * 0.1, biweight), torch.zeros_like(z))

    detrended = torch.where(valid, raw_norm / trend.clamp(min=0.1), torch.ones_like(raw_norm))
    det_mad = 1.4826 * _nanmedian_rows(torch.abs(detrended - 1.0), work_valid).squeeze(1)
    safe_mad = det_mad.clamp(min=1e-5).unsqueeze(1)

    # Check upward burst stats for M-dwarf superflare / outburst capture before clipping
    up_sigma = torch.where(valid, (detrended - 1.0) / safe_mad, torch.zeros_like(detrended))
    flare_sigma = up_sigma.max(dim=1).values
    n_burst = (up_sigma > 5.0).sum(dim=1)

    # Clip upward flare spikes before BLS while keeping deep transits and eclipses intact
    valid_bls = valid & ((detrended - 1.0) < 4.0 * safe_mad) & (detrended > 0.25)
    det_clean = torch.where(valid_bls, detrended, torch.ones_like(detrended))

    stats = {
        "raw_mad": raw_mad.detach().cpu().numpy(),
        "det_mad": det_mad.detach().cpu().numpy(),
        "flare_sigma": flare_sigma.detach().cpu().numpy(),
        "n_burst": n_burst.detach().cpu().numpy(),
        "valid_count": valid_count.detach().cpu().numpy(),
    }
    return det_clean, valid_bls, det_mad, stats


def _compute_ls_max_gpu(time_t, raw_norm, valid, min_period=0.3, max_period=20.0, n_freq=240):
    """Lightweight vectorized Lomb-Scargle peak power on GPU to flag rotational variables."""
    N, T = raw_norm.shape
    m = valid.float()
    count = m.sum(dim=1, keepdim=True).clamp(min=1.0)
    mean = (raw_norm * m).sum(dim=1, keepdim=True) / count
    y = (raw_norm - mean) * m
    yy = (y * y).sum(dim=1).clamp(min=1e-10)

    freqs = torch.linspace(1.0 / max_period, 1.0 / min_period, n_freq, device=time_t.device, dtype=torch.float32)
    omega = 2.0 * math.pi * freqs[None, :] * time_t[:, None]  # [T, F]
    c = torch.cos(omega)
    s = torch.sin(omega)

    # Approximate standard LS normalization (exact when weights are roughly centered)
    yc = y @ c
    ys = y @ s
    cc = (m @ (c * c)).clamp(min=1e-6)
    ss = (m @ (s * s)).clamp(min=1e-6)
    power = ((yc * yc) / cc + (ys * ys) / ss) / yy.unsqueeze(1)
    best_p, best_idx = power.max(dim=1)
    best_period = 1.0 / freqs[best_idx]
    return best_p.detach().cpu().numpy(), best_period.detach().cpu().numpy()


@torch.no_grad()
def screen_batch_gpu(
    time_arr,
    flux_matrix,
    min_period=0.4,
    max_period=None,
    n_freqs=3072,
    n_bins=256,
    period_chunk=96,
    star_chunk=1536,
    window_length=0.75,
):
    """
    Screen thousands of light curves sharing one time grid simultaneously on the RTX 4090.

    Uses uniform frequency sampling + phase-binned box convolution via CUDA GEMM so
    short-period transits don't smear out and thousands of stars run in a couple seconds.
    """
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU not available for screen_batch_gpu")

    device = torch.device("cuda")
    time_np = np.asarray(time_arr, dtype=np.float32)
    flux_np = np.asarray(flux_matrix, dtype=np.float32)
    finite_t = np.isfinite(time_np)
    if not np.all(finite_t):
        time_np = time_np[finite_t]
        flux_np = flux_np[:, finite_t]
    N, T = flux_np.shape
    if N == 0 or T < 100:
        return {}

    baseline = float(np.nanmax(time_np) - np.nanmin(time_np))
    if max_period is None:
        max_period = max(min_period + 0.5, min(16.0, baseline * 0.58))

    # Uniform spacing in frequency keeps phase smear constant across short and long periods
    freqs = np.linspace(1.0 / max_period, 1.0 / min_period, int(n_freqs), dtype=np.float32)
    periods_np = (1.0 / freqs).astype(np.float32)
    width_bins = [1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24]
    max_w = max(width_bins)

    time_t = torch.tensor(time_np, device=device, dtype=torch.float32)
    t0_ref = float(np.nanmin(time_np))
    t_rel = time_t - t0_ref

    best_snr = np.zeros(N, dtype=np.float32)
    best_sde = np.zeros(N, dtype=np.float32)
    best_period = np.zeros(N, dtype=np.float32)
    best_t0 = np.zeros(N, dtype=np.float32)
    best_dur = np.zeros(N, dtype=np.float32)
    best_depth = np.zeros(N, dtype=np.float32)
    n_transits_all = np.zeros(N, dtype=np.int32)
    raw_mad_all = np.zeros(N, dtype=np.float32)
    det_mad_all = np.zeros(N, dtype=np.float32)
    flare_sigma_all = np.zeros(N, dtype=np.float32)
    n_burst_all = np.zeros(N, dtype=np.int32)
    valid_count_all = np.zeros(N, dtype=np.int32)
    ls_power_all = np.zeros(N, dtype=np.float32)
    ls_period_all = np.zeros(N, dtype=np.float32)

    for s0 in range(0, N, star_chunk):
        s1 = min(N, s0 + star_chunk)
        M_stars = s1 - s0
        f_gpu = torch.tensor(flux_np[s0:s1], device=device, dtype=torch.float32)

        det_clean, valid_bls, det_mad, st = detrend_batch_gpu(time_t, f_gpu, window_length=window_length)
        raw_mad_all[s0:s1] = st["raw_mad"]
        det_mad_all[s0:s1] = st["det_mad"]
        flare_sigma_all[s0:s1] = st["flare_sigma"]
        n_burst_all[s0:s1] = st["n_burst"]
        valid_count_all[s0:s1] = st["valid_count"]

        # Quick rotation check on normalized raw flux
        v_raw = torch.isfinite(f_gpu) & (f_gpu > 0)
        med_raw = _nanmedian_rows(f_gpu, v_raw)
        raw_norm = torch.where(v_raw, f_gpu / med_raw.clamp(min=1e-6), torch.ones_like(f_gpu))
        ls_p, ls_per = _compute_ls_max_gpu(t_rel, raw_norm, v_raw, max_period=max(2.0, baseline * 0.9))
        ls_power_all[s0:s1] = ls_p
        ls_period_all[s0:s1] = ls_per

        # Zero-center detrended residuals per star over valid BLS mask so sum_out = -sum_in
        m_f = valid_bls.float()
        m_tot = m_f.sum(dim=1, keepdim=True).clamp(min=1.0)
        raw_y = (det_clean - 1.0) * m_f
        mean_y = raw_y.sum(dim=1, keepdim=True) / m_tot
        y = (raw_y - mean_y) * m_f
        sigma = det_mad.clamp(min=1e-5).view(M_stars, 1, 1)
        m_tot_3d = m_tot.view(M_stars, 1, 1)

        chunk_best_snr = torch.zeros(M_stars, device=device, dtype=torch.float32)
        chunk_best_per = torch.zeros(M_stars, device=device, dtype=torch.float32)
        chunk_best_t0 = torch.zeros(M_stars, device=device, dtype=torch.float32)
        chunk_best_dur = torch.zeros(M_stars, device=device, dtype=torch.float32)
        chunk_best_dep = torch.zeros(M_stars, device=device, dtype=torch.float32)
        pgram_chunks = []

        for p0 in range(0, len(periods_np), period_chunk):
            p1 = min(len(periods_np), p0 + period_chunk)
            G = p1 - p0
            p_sub = torch.tensor(periods_np[p0:p1], device=device, dtype=torch.float32)

            # Map [T, G] timestamps to [0, n_bins) phase bins and build one-hot gather matrix S [T, G*B]
            phase = torch.remainder(t_rel[:, None], p_sub[None, :]) / p_sub[None, :]
            b_idx = torch.clamp((phase * n_bins).long(), 0, n_bins - 1)
            cols = b_idx + (torch.arange(G, device=device, dtype=torch.long)[None, :] * n_bins)

            S = torch.zeros((T, G * n_bins), device=device, dtype=torch.float32)
            t_rows = torch.arange(T, device=device, dtype=torch.long)[:, None].expand(T, G)
            S[t_rows, cols] = 1.0

            # Matmul aggregates phase bins for all M_stars x G periods in one shot
            SY = (y @ S).view(M_stars, G, n_bins)
            SC = (m_f @ S).view(M_stars, G, n_bins)

            # Circular prefix sum lets us evaluate any transit duration w_bins in O(1)
            SY_wrap = torch.cat([SY, SY[:, :, :max_w]], dim=2)
            SC_wrap = torch.cat([SC, SC[:, :, :max_w]], dim=2)
            zeros = torch.zeros((M_stars, G, 1), device=device, dtype=torch.float32)
            PSY = torch.cat([zeros, torch.cumsum(SY_wrap, dim=2)], dim=2)
            PSC = torch.cat([zeros, torch.cumsum(SC_wrap, dim=2)], dim=2)

            grp_best_snr = torch.zeros((M_stars, G), device=device, dtype=torch.float32)
            grp_best_dur = torch.zeros((M_stars, G), device=device, dtype=torch.float32)
            grp_best_dep = torch.zeros((M_stars, G), device=device, dtype=torch.float32)
            grp_best_mid = torch.zeros((M_stars, G), device=device, dtype=torch.float32)

            for w in width_bins:
                dur_days = (w / float(n_bins)) * p_sub  # [G]
                valid_w = (dur_days >= 0.025) & (dur_days <= 0.30) & ((w / float(n_bins)) <= 0.18)
                if not torch.any(valid_w):
                    continue

                sum_in = PSY[:, :, w : n_bins + w] - PSY[:, :, :n_bins]
                n_in = PSC[:, :, w : n_bins + w] - PSC[:, :, :n_bins]
                n_out = m_tot_3d - n_in

                ok_box = (n_in >= 4.0) & (n_out >= 30.0) & (n_in <= 0.40 * m_tot_3d) & valid_w.view(1, G, 1)
                n_in_s = n_in.clamp(min=1.0)
                n_out_s = n_out.clamp(min=1.0)

                # Kovacs BLS SNR for downward dips (sum_in < 0)
                snr = (-sum_in) * torch.sqrt(m_tot_3d / (n_in_s * n_out_s)) / sigma
                snr = torch.where(ok_box & (snr > 0), snr, torch.zeros_like(snr))
                w_snr, w_bin = snr.max(dim=2)  # [M_stars, G]

                # Recover implied fractional transit depth & box midpoint phase
                win_sum = torch.gather(sum_in, 2, w_bin.unsqueeze(2)).squeeze(2)
                win_nin = torch.gather(n_in_s, 2, w_bin.unsqueeze(2)).squeeze(2)
                win_nout = torch.gather(n_out_s, 2, w_bin.unsqueeze(2)).squeeze(2)
                depth = (-win_sum) * m_tot_3d.squeeze(2) / (win_nin * win_nout)
                mid_phase = (w_bin.float() + 0.5 * w) / float(n_bins)

                better = w_snr > grp_best_snr
                grp_best_snr = torch.where(better, w_snr, grp_best_snr)
                grp_best_dur = torch.where(better, dur_days.view(1, G).expand_as(w_snr), grp_best_dur)
                grp_best_dep = torch.where(better, depth, grp_best_dep)
                grp_best_mid = torch.where(better, mid_phase, grp_best_mid)

            pgram_chunks.append(grp_best_snr[:, ::4])
            p_best_snr, p_best_idx = grp_best_snr.max(dim=1)
            better_p = p_best_snr > chunk_best_snr
            idx_col = p_best_idx.unsqueeze(1)
            p_win_per = p_sub[p_best_idx]
            p_win_dur = torch.gather(grp_best_dur, 1, idx_col).squeeze(1)
            p_win_dep = torch.gather(grp_best_dep, 1, idx_col).squeeze(1)
            p_win_t0 = t0_ref + torch.gather(grp_best_mid, 1, idx_col).squeeze(1) * p_win_per

            chunk_best_snr = torch.where(better_p, p_best_snr, chunk_best_snr)
            chunk_best_per = torch.where(better_p, p_win_per, chunk_best_per)
            chunk_best_t0 = torch.where(better_p, p_win_t0, chunk_best_t0)
            chunk_best_dur = torch.where(better_p, p_win_dur, chunk_best_dur)
            chunk_best_dep = torch.where(better_p, p_win_dep, chunk_best_dep)

        # Compute Signal Detection Efficiency (how high the peak stands above red-noise baseline)
        pgram = torch.cat(pgram_chunks, dim=1)
        med_pg = pgram.median(dim=1, keepdim=True).values
        mad_pg = (1.4826 * torch.abs(pgram - med_pg).median(dim=1, keepdim=True).values).clamp(min=1e-4)
        chunk_sde = (chunk_best_snr - med_pg.squeeze(1)) / mad_pg.squeeze(1)

        # Count distinct transit epochs with >= 2 valid cadences (matches passes_hard_vetting)
        per_safe = chunk_best_per.clamp(min=0.1).unsqueeze(1)
        t0_rel = (chunk_best_t0 - t0_ref).unsqueeze(1)
        win_phase = ((t_rel.unsqueeze(0) - t0_rel) / per_safe + 0.5).remainder(1.0) - 0.5
        half_dur_p = torch.clamp(0.5 * chunk_best_dur.unsqueeze(1) / per_safe, 0.003, 0.15)
        in_tr = valid_bls & (torch.abs(win_phase) <= half_dur_p)
        cyc = torch.floor((t_rel.unsqueeze(0) - t0_rel) / per_safe + 0.5).long()
        max_cyc = int(math.ceil(baseline / 0.35)) + 4
        cyc_shifted = torch.clamp(cyc + 2, 0, max_cyc - 1)
        cyc_counts = torch.zeros((M_stars, max_cyc), device=device, dtype=torch.int32)
        cyc_counts.scatter_add_(1, cyc_shifted, in_tr.int())
        chunk_ntrans = (cyc_counts >= 2).sum(dim=1)

        best_snr[s0:s1] = chunk_best_snr.detach().cpu().numpy()
        best_sde[s0:s1] = chunk_sde.detach().cpu().numpy()
        best_period[s0:s1] = chunk_best_per.detach().cpu().numpy()
        best_t0[s0:s1] = chunk_best_t0.detach().cpu().numpy()
        best_dur[s0:s1] = chunk_best_dur.detach().cpu().numpy()
        best_depth[s0:s1] = chunk_best_dep.detach().cpu().numpy()
        n_transits_all[s0:s1] = chunk_ntrans.detach().cpu().numpy()

    return {
        "best_snr": best_snr,
        "best_sde": best_sde,
        "best_period": best_period,
        "best_t0": best_t0,
        "best_duration": best_dur,
        "best_depth": best_depth,
        "n_transits": n_transits_all,
        "raw_mad": raw_mad_all,
        "det_mad": det_mad_all,
        "flare_sigma": flare_sigma_all,
        "n_burst": n_burst_all,
        "valid_count": valid_count_all,
        "ls_power": ls_power_all,
        "ls_period": ls_period_all,
    }


def select_gpu_triggers(res, snr_min=4.8, sde_min=3.2, strong_snr=9.0):
    """Split GPU scan into transit triggers vs non-transit stellar anomalies cleanly."""
    snr = res["best_snr"]
    sde = res["best_sde"]
    nt = res["n_transits"]
    transit = ((snr >= snr_min) & (sde >= sde_min) & (nt >= 2)) | ((snr >= strong_snr) & (sde >= 3.5))
    phenom = (
        (res["raw_mad"] > 0.04)
        | ((res["flare_sigma"] >= 6.5) & (res["n_burst"] >= 2))
        | (res["ls_power"] >= 0.30)
    )
    return transit, phenom
