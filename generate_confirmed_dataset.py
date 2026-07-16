"""Generate a dataset of confirmed exoplanet host light curves.

This script reads 'confirmed_exoplanets.csv', extracts unique TIC IDs, and uses the
pipeline to download and standardize the TESS light curves. The resulting NumPy
array is saved as 'confirmed_positive_vectors.npy'.
"""

import csv
import numpy as np
from pipeline import process_single_target
import json
import os


def load_unique_tics(csv_path):
    """Return a list of unique TIC IDs from the CSV.
    The CSV is expected to have a column named 'TIC'.
    """
    tics = set()
    with open(csv_path, mode='r', encoding='utf-8') as f:
        reader = csv.reader(f)
        # Skip comment lines and find the header row
        header = None
        for row in reader:
            if row and not row[0].startswith('#'):
                header = row
                break
        if header is None:
            raise ValueError("No valid header found in CSV.")
        
        # Find TIC column by exact match
        tic_col_index = None
        for i, col in enumerate(header):
            if col.strip() == 'TIC':
                tic_col_index = i
                break
        if tic_col_index is None:
            raise KeyError("Column 'TIC' not found in CSV header.")
        
        # Collect TIC values from all data rows
        for row in reader:
            if len(row) > tic_col_index and row[tic_col_index].strip():
                tics.add(row[tic_col_index].strip())
    return list(tics)

def compile_confirmed_dataset(csv_path='toi-catalog_2026-06-23.csv', output_path='confirmed_positive_vectors.npy', max_samples=20000, save_interval=100):
    """
    Generate a confirmed positive dataset using the real data and synthetic as fallback.
    Supports the thing if generation is interrupted, re-running will pick up from the last "checkpoint."
    """
    import random

    checkpoint_path = output_path + '.checkpoint.json'
    
    vectors = []
    downloaded = 0
    remaining_samples = max_samples
    processed_tics = set()

    # resume logic
    if os.path.exists(checkpoint_path) and os.path.exists(output_path):
        print("Checkpoint found. Resuming from previous run...")
        with open(checkpoint_path, 'r') as f:
            ckpt = json.load(f)
        existing = np.load(output_path, allow_pickle=True)
        vectors = list(existing)
        downloaded = ckpt.get('n_completed', 0)
        processed_tics = set(ckpt.get('processed_tics', []))
        remaining_samples = max_samples - downloaded
        print(f"Loaded {downloaded} existing samples. Need {remaining_samples} more.")
    else:
        print("No checkpoint found. Starting fresh.")

    def save_checkpoint():
        np.save(output_path, np.array(vectors))
        with open(checkpoint_path, 'w') as f:
            json.dump({
                'n_samples_target': max_samples,
                'n_completed': downloaded,
                'processed_tics': list(processed_tics),
                'output_path': output_path
            }, f)
    
    tics = load_unique_tics(csv_path)
    print(f"Loaded {len(tics)} unique TOI candidates from {csv_path}")

    #now try get as many real lightcurves as possible
    if len(tics) > 0 and remaining_samples > 0:
        random.shuffle(tics)
        #only process TICS not alreaddy attempted

        sample_tics = [t for t in tics if t not in processed_tics] [:remaining_samples]
        print(f"Processing up to {len(sample_tics)} real TOI candidates for training dataset...")

        for tic in sample_tics:
            if remaining_samples <= 0:
                break
            try:
                print(f"Fetching light curve for TOi candidate TIC {tic} ({downloaded+1}/{max_samples})...")
                vec = process_single_target(tic_id = tic, sector_num=None, max_noise=0.02)
                processed_tics.add(tic)
                if vec is not None:
                    vectors.append(vec)
                    downloaded += 1
                    remaining_samples -= 1
                else:
                    print(f"Warning: couldn't retrieve light curve for TIC {tic}")
            except Exception as e:
                print(f"Error processing TIC {tic}: {e}. Skipping this target")
                processed_tics.add(tic)
                continue

            if downloaded % save_interval == 0 and downloaded > 0:
                print(f"Saving checkpoint at {downloaded} samples...")
                save_checkpoint()

    if remaining_samples > 0:
        print(f"\nNeed {remaining_samples} more samples. Generating synthetic transit data...")

        from generate_synthetic_dataset import generate_synthetic_dataset

        synthetic_data, _ = generate_synthetic_dataset(
            n_samples=remaining_samples,
            output_path='temp_synthetic_positive_vectors.npy',
            min_period=0.5,
            max_period=15.0,
            min_depth=0.0001,
            max_depth=0.05,
            min_duration=0.05,
            max_duration=0.3
        )

        vectors.extend(synthetic_data)
        downloaded += len(synthetic_data)
        print(f"Added {len(synthetic_data)} synthetic samples to dataset")

        if os.path.exists('temp_synthetic_positive_vectors.npy'):
            os.remove('temp_synthetic_positive_vectors.npy')

    if vectors:
        dataset = np.array(vectors)
        np.save(output_path, dataset)
        print(f"Saved confirmed dataset to {output_path} with shape {dataset.shape}")
        if os.path.exists(checkpoint_path):
            os.remove(checkpoint_path)
            print("Checkpoint deleted (generation complete).")
    else:
        print("No light curves were successfully retrieved.")
                




if __name__ == "__main__":
    compile_confirmed_dataset()
