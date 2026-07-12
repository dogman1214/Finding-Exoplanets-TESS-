"""Generate a dataset of confirmed exoplanet host light curves.

This script reads 'confirmed_exoplanets.csv', extracts unique TIC IDs, and uses the
pipeline to download and standardize the TESS light curves. The resulting NumPy
array is saved as 'confirmed_positive_vectors.npy'.
"""

import csv
import numpy as np
from pipeline import process_single_target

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

def compile_confirmed_dataset(csv_path='toi-catalog_2026-06-23.csv', output_path='confirmed_positive_vectors.npy', max_samples=20000):
    """
    Generate a confirmed positive dataset using real TOI data and synthetic data as fallback.
    Combines:
    - Real light curves from TOI candidates
    - Synthetic transit light curves using BATMAN when real data is insufficient
    """
    import numpy as np
    import sys
    import os
    import random
    
    tics = load_unique_tics(csv_path)
    print(f"Loaded {len(tics)} unique TOI candidates from {csv_path}")
    
    vectors = []
    downloaded = 0
    remaining_samples = max_samples
    
    # First, try to get as many real light curves as possible
    if len(tics) > 0:
        # Shuffle and sample up to max_samples
        random.shuffle(tics)
        sample_tics = tics[:remaining_samples]
        print(f"Processing up to {len(sample_tics)} real TOI candidates for training dataset...")
        
        for tic in sample_tics:
            try:
                print(f"Fetching light curve for TOI candidate TIC {tic} ({downloaded+1}/{max_samples})...")
                vec = process_single_target(tic_id=tic, sector_num=None, max_noise=0.02)
                if vec is not None:
                    vectors.append(vec)
                    downloaded += 1
                    remaining_samples -= 1
                else:
                    print(f"Warning: Could not retrieve light curve for TIC {tic}")
            except Exception as e:
                print(f"Error processing TIC {tic}: {e}. Skipping this target.")
                continue
    
    # If we still need more samples, generate synthetic ones
    if remaining_samples > 0:
        print(f"\nNeed {remaining_samples} more samples. Generating synthetic transit data...")
        
        # Import generate_synthetic_dataset here to avoid circular imports
        from generate_synthetic_dataset import generate_synthetic_dataset
        
        # Generate synthetic dataset with the remaining number of samples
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
        
        # Add synthetic data to our vectors
        vectors.extend(synthetic_data)
        print(f"Added {len(synthetic_data)} synthetic samples to dataset")
        
        # Clean up temporary file
        if os.path.exists('temp_synthetic_positive_vectors.npy'):
            os.remove('temp_synthetic_positive_vectors.npy')
    
    if vectors:
        dataset = np.array(vectors)
        np.save(output_path, dataset)
        print(f"Saved confirmed dataset to {output_path} with shape {dataset.shape}")
    else:
        print("No light curves were successfully retrieved.")

if __name__ == "__main__":
    compile_confirmed_dataset()
