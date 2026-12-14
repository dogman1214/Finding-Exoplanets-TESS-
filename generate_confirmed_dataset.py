"""Build the confirmed exoplanet host light curve dataset (confirmed_positive_vectors.npy)."""

import csv
import json
import os
import random
import numpy as np
from pipeline import process_single_target


def load_unique_tics(csv_path):
    """Pull unique TIC IDs from either confirmed_exoplanets.csv or a TOI catalog (preserving order)."""
    seen = set()
    tics = []
    with open(csv_path, mode="r", encoding="utf-8") as f:
        lines = (line for line in f if not line.lstrip().startswith("#"))
        reader = csv.DictReader(lines)
        if not reader.fieldnames:
            raise ValueError(f"No header found in {csv_path}")

        tic_col = None
        for candidate in ("tic_id", "TIC", "tid", "tic"):
            if candidate in reader.fieldnames:
                tic_col = candidate
                break
        if tic_col is None:
            raise KeyError(f"Couldn't find a TIC column in {csv_path}: {reader.fieldnames}")

        for row in reader:
            val = (row.get(tic_col) or "").strip()
            if val.upper().startswith("TIC"):
                val = val[3:].strip()
            if val.isdigit() and val not in seen:
                seen.add(val)
                tics.append(val)

    return tics


def compile_confirmed_dataset(
    csv_path="confirmed_exoplanets.csv",
    output_path="confirmed_positive_vectors.npy",
    max_samples=2000,
    save_interval=50,
    fallback_synthetic=True,
):
    checkpoint_path = output_path + ".checkpoint.json"
    vectors = []
    downloaded = 0
    processed_tics = set()

    if os.path.exists(checkpoint_path) and os.path.exists(output_path):
        print("Found checkpoint, resuming...")
        with open(checkpoint_path, "r") as f:
            ckpt = json.load(f)
        existing = np.load(output_path, allow_pickle=True)
        vectors = list(existing)
        downloaded = ckpt.get("n_completed", len(vectors))
        processed_tics = set(ckpt.get("processed_tics", []))
        print(f"Loaded {downloaded} existing samples.")

    remaining_samples = max_samples - downloaded

    def save_checkpoint():
        if vectors:
            np.save(output_path, np.array(vectors, dtype=np.float32))
            with open(checkpoint_path, "w") as f:
                json.dump(
                    {
                        "n_samples_target": max_samples,
                        "n_completed": downloaded,
                        "processed_tics": list(processed_tics),
                        "output_path": output_path,
                    },
                    f,
                )

    if not os.path.exists(csv_path):
        from download_confirmed_exoplanets import download_confirmed_exoplanets
        download_confirmed_exoplanets(csv_path)

    tics = load_unique_tics(csv_path)
    print(f"Loaded {len(tics)} unique TICs from {csv_path}")

    if tics and remaining_samples > 0:
        sample_tics = [t for t in tics if t not in processed_tics]

        for tic in sample_tics:
            if remaining_samples <= 0:
                break
            try:
                print(f"Fetching TIC {tic} ({downloaded + 1}/{max_samples})...")
                vec = process_single_target(tic_id=tic, sector_num=None, max_noise=0.03)
                processed_tics.add(tic)
                if vec is not None:
                    vectors.append(vec)
                    downloaded += 1
                    remaining_samples -= 1
            except Exception as e:
                print(f"Error on TIC {tic}: {e}")
                processed_tics.add(tic)
                continue

            if downloaded > 0 and downloaded % save_interval == 0:
                print(f"Checkpoint at {downloaded} samples...")
                save_checkpoint()

    if fallback_synthetic and remaining_samples > 0:
        print(f"Filling remaining {remaining_samples} samples with synthetic transits...")
        from generate_synthetic_dataset import generate_synthetic_dataset

        synthetic_data, _ = generate_synthetic_dataset(
            n_samples=remaining_samples,
            output_path="temp_synthetic_positive_vectors.npy",
            min_period=0.5,
            max_period=15.0,
            min_depth=0.0005,
            max_depth=0.05,
            min_duration=0.05,
            max_duration=0.3,
        )
        vectors.extend(synthetic_data.astype(np.float32))
        if os.path.exists("temp_synthetic_positive_vectors.npy"):
            os.remove("temp_synthetic_positive_vectors.npy")

    if vectors:
        dataset = np.array(vectors, dtype=np.float32)
        np.save(output_path, dataset)
        print(f"Saved {output_path} with shape {dataset.shape}")
        if os.path.exists(checkpoint_path):
            os.remove(checkpoint_path)
    else:
        print("No light curves collected.")


if __name__ == "__main__":
    compile_confirmed_dataset()
