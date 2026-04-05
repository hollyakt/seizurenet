"""
EEG Preprocessing for CHB-MIT Seizure Detection.

Pipeline:
1. Load .edf files using MNE
2. Bandpass filter: 0.5–40 Hz (retain seizure-relevant frequencies)
3. Notch filter: 60 Hz (powerline noise)
4. Re-reference to common average
5. Epoch into 30-second windows with 50% overlap
6. Label windows: seizure if ≥50% overlap with annotated seizure onset/offset
7. Save as .npz per patient

Usage:
    python src/preprocess.py \\
        --data_dir data/chbmit \\
        --output_dir data/processed \\
        --window_sec 30 \\
        --overlap 0.5
"""

import argparse
import os
import re
from pathlib import Path

import numpy as np
import mne


mne.set_log_level("WARNING")

SFREQ = 256         # CHB-MIT sampling frequency
N_CHANNELS = 23     # Standard CHB-MIT channel count


def parse_summary(summary_path: str) -> dict:
    """
    Parse CHB-MIT summary file to extract seizure onset/offset times per file.
    Returns: {filename: [(onset_sec, offset_sec), ...]}
    """
    seizures = {}
    current_file = None

    with open(summary_path, "r") as f:
        lines = f.readlines()

    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if line.startswith("File Name:"):
            current_file = line.split(":", 1)[1].strip()
            seizures.setdefault(current_file, [])
        elif line.startswith("Seizure") and "Start Time" in line:
            onset = int(re.search(r"(\d+)", line).group(1))
            offset_line = lines[i + 1].strip() if i + 1 < len(lines) else ""
            offset = int(re.search(r"(\d+)", offset_line).group(1)) if re.search(r"(\d+)", offset_line) else onset + 60
            if current_file:
                seizures[current_file].append((onset, offset))
        i += 1

    return seizures


def epoch_file(edf_path: str, seizure_intervals: list, window_sec: int, overlap: float):
    """
    Load an EDF, filter, and epoch into windows with binary labels.
    """
    raw = mne.io.read_raw_edf(edf_path, preload=True, verbose=False)
    sfreq = raw.info["sfreq"]

    # Select first N_CHANNELS or available
    picks = mne.pick_types(raw.info, eeg=True)[:N_CHANNELS]
    raw.pick(picks)

    # Filters
    raw.filter(0.5, 40.0, fir_design="firwin", verbose=False)
    raw.notch_filter(60.0, verbose=False)
    raw.set_eeg_reference("average", projection=False, verbose=False)

    data = raw.get_data()  # [C, T]
    n_channels, n_times = data.shape
    window_samples = int(window_sec * sfreq)
    step_samples = int(window_samples * (1 - overlap))

    windows, labels = [], []
    start = 0
    while start + window_samples <= n_times:
        end = start + window_samples
        window = data[:, start:end]

        # Pad/trim channels if needed
        if window.shape[0] < N_CHANNELS:
            pad = np.zeros((N_CHANNELS - window.shape[0], window_samples))
            window = np.vstack([window, pad])
        window = window[:N_CHANNELS, :]

        # Label: seizure if window has ≥50% overlap with any seizure interval
        start_sec = start / sfreq
        end_sec = end / sfreq
        label = 0
        for onset, offset in seizure_intervals:
            overlap_start = max(start_sec, onset)
            overlap_end = min(end_sec, offset)
            if overlap_end > overlap_start:
                overlap_frac = (overlap_end - overlap_start) / window_sec
                if overlap_frac >= 0.5:
                    label = 1
                    break

        windows.append(window.astype(np.float32))
        labels.append(label)
        start += step_samples

    return np.stack(windows), np.array(labels, dtype=np.int64)


def process_patient(patient_dir: Path, output_dir: Path, window_sec: int, overlap: float):
    """Process all EDF files for one patient."""
    patient_id = patient_dir.name
    summary_path = patient_dir / f"{patient_id}-summary.txt"
    if not summary_path.exists():
        print(f"  No summary for {patient_id}, skipping")
        return

    seizure_map = parse_summary(str(summary_path))
    all_windows, all_labels = [], []

    for edf_path in sorted(patient_dir.glob("*.edf")):
        fname = edf_path.name
        intervals = seizure_map.get(fname, [])
        try:
            windows, labels = epoch_file(str(edf_path), intervals, window_sec, overlap)
            all_windows.append(windows)
            all_labels.append(labels)
        except Exception as e:
            print(f"  Error processing {edf_path}: {e}")

    if not all_windows:
        return

    X = np.concatenate(all_windows, axis=0)
    y = np.concatenate(all_labels, axis=0)

    n_seizure = y.sum()
    print(f"  {patient_id}: {len(y)} windows, {n_seizure} seizure ({n_seizure/len(y)*100:.1f}%)")

    out_path = output_dir / f"{patient_id}.npz"
    np.savez_compressed(str(out_path), X=X, y=y)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--window_sec", type=int, default=30)
    parser.add_argument("--overlap", type=float, default=0.5)
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    patients = sorted([d for d in data_dir.iterdir() if d.is_dir() and d.name.startswith("chb")])
    print(f"Found {len(patients)} patients")

    for patient_dir in patients:
        print(f"Processing {patient_dir.name}...")
        process_patient(patient_dir, output_dir, args.window_sec, args.overlap)

    print("Preprocessing complete.")


if __name__ == "__main__":
    main()
