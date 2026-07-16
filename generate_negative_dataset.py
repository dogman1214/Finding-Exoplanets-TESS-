"""Generate a dataset of negative (no known exoplanet) light curves.

Queries NASA Exoplanet Archive to identify known hosts and candidates to exclude,
queries MAST (with local CSV fallback) for observed TICs, filters out known sources,
and processes clean light curves using the pipeline.
"""

import urllib.request
import urllib.parse
import pandas as pd
import numpy as np
import io
import sys
import os
import json
import csv  # Added missing import
from pipeline import process_single_target

def fetch_excluded_tics():
    """Fetch all confirmed host TIC IDs and TOI candidate TIC IDs to exclude."""
    print("Fetching known planet hosts and TOI candidates from NASA Exoplanet Archive...")
    excluded = set()

    try:
        query_ps = "select distinct tic_id from ps where tic_id is not null"
        url_ps = f"https://exoplanetarchive.ipac.caltech.edu/TAP/sync?query={urllib.parse.quote(query_ps)}&format=csv"
        req = urllib.request.Request(url_ps, headers={'User-Agent': 'Mozilla/5.0'})
        with urllib.request.urlopen(req) as r:
            df_ps = pd.read_csv(io.StringIO(r.read().decode('utf-8')))
            for val in df_ps['tic_id'].dropna().unique():
                val_str = str(val).split('.')[0].strip()
                if val_str.isdigit():
                    excluded.add(val_str)
            print(f"Loaded {len(df_ps)} confirmed hosts to exclude.")
    except Exception as e:
        print(f"Warning: Could not fetch confirmed hosts: {e}. Proceeding with candidate fetch...")

    try:
        # Use the local TOI catalog as the source of TOI candidates to exclude
        toi_path = 'toi-catalog_2026-06-23.csv'
        if os.path.exists(toi_path):
            with open(toi_path, mode='r', encoding='utf-8') as f:
                reader = csv.DictReader(f)
                # Skip header if it contains metadata
                header = next(reader)
                if 'TIC' not in header:
                    # Look for TIC column in header
                    tic_col = None
                    for col in header:
                        if 'TIC' in col or 'tic' in col:
                            tic_col = col
                            break
                    if tic_col is None:
                        print("Warning: Could not find TIC column in TOI catalog")
                        return excluded
                    else:
                        tic_col = 'TIC'

                for row in reader:
                    val_str = str(row[tic_col]).strip()
                    if val_str.isdigit():
                        excluded.add(val_str)
                print(f"Loaded {len(excluded)} TOI candidates from local catalog to exclude.")
        else:
            # Fallback to remote TOI query if local file not available
            query_toi = "select distinct tid from toi where tid is not null"
            url_toi = f"https://exoplanetarchive.ipac.caltech.edu/TAP/sync?query={urllib.parse.quote(query_toi)}&format=csv"
            req = urllib.request.Request(url_toi, headers={'User-Agent': 'Mozilla/5.0'})
            with urllib.request.urlopen(req) as r:
                df_toi = pd.read_csv(io.StringIO(r.read().decode('utf-8')))
                for val in df_toi['tid'].dropna().unique():
                    val_str = str(val).split('.')[0].strip()
                    if val_str.isdigit():
                        excluded.add(val_str)
                print(f"Loaded {len(df_toi)} TOI candidates from NASA archive to exclude.")
    except Exception as e:
        print(f"Warning: Could not fetch TOI candidates from local catalog or remote: {e}.")

    print(f"Total unique TIC IDs to exclude: {len(excluded)}")
    return excluded

def fetch_mast_targets(sector=21):
    """Fetch TESS targets observed in a sector using astroquery.mast."""
    from astroquery.mast import Observations
    tics = []

    try:
        print(f"[1/3] Querying MAST for TESS Sector {sector} targets using astroquery...")
        observations = Observations.query_criteria(
            obs_collection="TESS",
            dataproduct_type="timeseries",
            sequence_number=sector
        )

        print(f" astroquery returned {len(observations)} rows")
        if len(observations) > 0:
            print(f" Available columns: {list(observations.columns)}")
            for i, row in enumerate(observations[:5]):
                target_name = row.get('target_name', '')
                print(f" Row {i}: target_name='{target_name}' (type: {type(target_name)})")

        if len(observations) > 0:
            for row in observations:
                target_name = row.get('target_name', '')
                if isinstance(target_name, str):
                    if target_name.startswith('TIC '):
                        tic_id = target_name[4:].strip()
                        if tic_id.isdigit():
                            tics.append(tic_id)
                    elif target_name.isdigit():
                        tics.append(target_name)

        print(f"[3/3] Done. Retrieved {len(tics)} numeric TIC targets from MAST for Sector {sector}.")
    except Exception as e:
        print(f"Warning: astroquery failed: {e}")

    if not tics:
        print(f"[1/3] Building MAST API request for Sector {sector}...")
        request = {
            "service": "Mast.Caom.Cone",
            "params": {
                "ra": 0.0,
                "dec": 0.0,
                "radius": 180.0,
                "obs_collection": "TESS",
                "dataproduct_type": "timeseries",
                "sequence_number": sector
            },
            "format": "json",
            "pagesize": 10000,
            "page": 1
        }

        request_json = json.dumps(request)
        request_encoded = urllib.parse.quote(request_json)
        url = "https://mast.stsci.edu/api/v0/invoke"

        print(f"[2/3] Sending HTTP request to MAST API...")
        try:
            headers = {
                "Content-type": "application/x-www-form-urlencoded",
                "Accept": "text/plain",
                "User-Agent": "Mozilla/5.0"
            }
            data = "request=" + request_encoded
            req = urllib.request.Request(url, data=data.encode('utf-8'), headers=headers)
            with urllib.request.urlopen(req, timeout=300) as r:
                response = r.read().decode('utf-8')
                data_json = json.loads(response)

                if data_json['status'] != 'COMPLETE':
                    raise Exception(f"MAST query status: {data_json['status']}")

                print(f"[3/3] Parsed {len(data_json['data'])} rows. Extracting TIC IDs...")
                if len(data_json['data']) > 0:
                    print(f" Available columns: {list(data_json['data'][0].keys())}")
                    for i, row in enumerate(data_json['data'][:3]):
                        print(f" Row {i}: target_name='{row.get('target_name', '')}'")
                    for row in data_json['data']:
                        target_name = row.get('target_name', '')
                        if isinstance(target_name, str):
                            if target_name.startswith('TIC '):
                                tic_id = target_name[4:].strip()
                                if tic_id.isdigit():
                                    tics.append(tic_id)
                            elif target_name.isdigit():
                                tics.append(target_name)
                    print(f"Done. Retrieved {len(tics)} numeric TIC targets from MAST for Sector {sector}.")
        except Exception as e:
            print(f"ERROR: MAST API query failed: {e}")

    return tics

def generate_synthetic_negative_light_curve(length=2000):
    """
    Generate a single synthetic negative light curve (noise-only).
    
    Parameters:
    - length: number of data points (default 2000 for TESS)
    
    Returns:
    - numpy array of shape (length, 1) with normalized flux values
    """
    
    # Base noise level similar to TESS measurements
    noise_level = np.random.uniform(0.005, 0.015)
    
    # Generate white noise
    noise = np.random.normal(0, noise_level, length)
    
    # Add realistic stellar variability (red noise)
    # Create a power-law red noise component
    dt = 0.02  # TESS cadence (2 minutes)
    timescale = np.random.uniform(0.5, 2.0)  # variability timescale in days
    timescale_samples = int(timescale / dt)
    
    if timescale_samples > 1:
        # Create red noise by convolving with a kernel
        kernel = np.ones(timescale_samples) / timescale_samples
        red_noise = np.convolve(noise, kernel, mode='same')
        noise = red_noise
    
    # Add a slight long-term trend to mimic stellar activity
    trend_strength = np.random.uniform(0.0001, 0.0005)
    trend = np.linspace(0, trend_strength, length)
    
    # Combine noise components
    flux = 1.0 + noise + trend
    
    # Clip to realistic range (0.9 to 1.1)
    flux = np.clip(flux, 0.9, 1.1)
    
    # Normalize to mean of 1.0
    flux = flux / np.mean(flux)
    
    # Ensure we have the right shape (2000, 1)
    flux = flux.reshape(-1, 1)
    
    return flux

def compile_negative_dataset(output_path='negative_vectors.npy', max_samples=20000, sector=21, save_interval=100):
    """
    generates negative dataset using rela and synthetic data
    supports resume if progress interrupted.
    """

    import random

    checkpoint_path = output_path + '.checkpoint.json'

    vectors = []
    downloaded_count = 0
    remaining_samples = max_samples
    processed_tics = set()


    #resume stuff
    if os.path.exists(checkpoint_path) and os.path.exists(output_path):
        print("Checkpoint found. Resuming from previous run...")
        with open(checkpoint_path, 'r') as f:
            ckpt = json.load(f)
        existing = np.load(output_path, allow_pickle = True)
        vectors = list(existing)
        downloaded_count = ckpt.get('n_completed', 0)
        processed_tics = set(ckpt.get('processed_tics', []))
        remaining_samples = max_samples - downloaded_count
        print(f"Loaded {downloaded_count} existing samples. need {remaining_samples} more.")
    else:
        print("No cehckpoint found. Starting fresh.")

    def save_checkpoint():
        np.save(output_path, np.array(vectors))
        with open(checkpoint_path, 'w') as f:
            json.dump({
                'n_samples_target' : max_samples,
                'n_completed': downloaded_count,
                'processed_tics': list(processed_tics),
                'output_path': output_path
            }, f)

    print("Fetching excluded TIC IDs ...")
    try:
        excluded = fetch_excluded_tics()
    except Exception as e:
        print(f"Warning: Couldn't fetch excluded TICs: {e}. Proceeding with empty exclusion list.")
        excluded = set()
    
    print("Fetching MAST targets...")
    try: 
        all_targets = fetch_mast_targets(sector=sector)
    except Exception as e:
        print(f"Warning: Could not fetch MAST targets: {e}. Attempting to continue with synthetic data.")
        all_targets = []

    if not all_targets:
        print("No targets retrieved from MAST. will generate synthetic negative dataset.")
        clean_targets = []
    else:
        clean_targets = [t for t in all_targets if t not in excluded]
        print(f"Filtered out {len(all_targets) - len(clean_targets)} targets as confirmed/TOI. {len(clean_targets)} remaining.")

    if len(clean_targets) > 0 and remaining_samples > 0:
        print(f"Processing up to {len(clean_targets)} real negative candidates for training dataset...")

        random.shuffle(clean_targets)

        sample_targets = [t for t in clean_targets if t not in processed_tics][:remaining_samples]

        for tic in sample_targets:
            if remaining_samples <= 0:
                break
            try:
                print(f"\nProcessing negative sample {downloaded_count+1}/{max_samples} (TIC {tic})...")
                vec = process_single_target(tic_id=tic, sector_num=sector, max_noise=0.02)
                processed_tics.add(tic)
                if vec is not None:
                    vectors.append(vec)
                    downloaded_count += 1
                    remaining_samples -= 1
                else:
                    print(f"Warning: Could not retrieve light curve for TIC {tic}")
            except Exception as e:
                print(f"Error processing TIC {tic}: {e}. Skipping this target")
                processed_tics.add(tic)
                continue
            if downloaded_count % save_interval == 0 and downloaded_count > 0:
                print(f"Saving checkpoint at {downloaded_count} samples...")
                save_checkpoint()

    if remaining_samples > 0:
        print(f"\nNeed {remaining_samples} more samples. Generating synthetic negative data...")

        synthetic_data = []
        for i in range(remaining_samples):
            try:
                flux = generate_synthetic_negative_light_curve()
                synthetic_data.append(flux)

                if (i+1) % 1000 == 0:
                    print(f"Generated {i+1}/{remaining_samples} synthetic negative samples...")
            except Exception as e:
                print(f"Error generating synthetic negative sample {i}: {e}")
                continue

        if synthetic_data:
            vectors.extend(synthetic_data)
            downloaded_count += len(synthetic_data)
            print(f"Added {len(synthetic_data)} synthetic negative samples to dataset")

    if vectors:
        dataset = np.array(vectors)
        np.save(output_path, dataset)
        print(f"Saved negative dataset to {output_path} with shape {dataset.shape}")
        if os.path.exists(checkpoint_path):
            os.remove(checkpoint_path)
            print("Checkpoint deleted (generation complete).")
        return True
    else:
        print("ERROR: No light curves were successfully retrieved or generated.")
        return False



if __name__ == "__main__":
    compile_negative_dataset()
