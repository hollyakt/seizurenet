"""
Download CHB-MIT EEG dataset from PhysioNet.

Requires a free PhysioNet account: https://physionet.org/register/

Usage:
    python src/download_data.py \\
        --output_dir data/chbmit \\
        --username YOUR_PHYSIONET_USERNAME
"""

import argparse
import os
import subprocess
from pathlib import Path


PHYSIONET_URL = "https://physionet.org/files/chbmit/1.0.0/"
PATIENTS = [f"chb{i:02d}" for i in range(1, 25)]


def download_with_wget(username: str, output_dir: Path):
    """Download using wget with PhysioNet credentials."""
    output_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        "wget", "-r", "-N", "-c", "-np",
        f"--user={username}",
        "--ask-password",
        "-P", str(output_dir),
        PHYSIONET_URL,
    ]
    print("Downloading CHB-MIT from PhysioNet...")
    print("You will be prompted for your PhysioNet password.")
    subprocess.run(cmd, check=True)


def download_patient(username: str, password: str, patient: str, output_dir: Path):
    """Download a single patient's data."""
    url = f"{PHYSIONET_URL}{patient}/"
    patient_dir = output_dir / patient
    patient_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        "wget", "-r", "-N", "-c", "-np", "--no-host-directories",
        "--cut-dirs=4",
        f"--user={username}", f"--password={password}",
        "-P", str(patient_dir),
        url,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"Warning: download may have failed for {patient}")
    else:
        print(f"Downloaded {patient}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", type=str, default="data/chbmit")
    parser.add_argument("--username", type=str, required=True,
                        help="PhysioNet username")
    parser.add_argument("--patients", nargs="+", default=None,
                        help="Specific patients to download (e.g. chb01 chb02). Default: all.")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    patients = args.patients or PATIENTS

    print(f"Will download {len(patients)} patients to {output_dir}")
    print(f"Dataset URL: {PHYSIONET_URL}")
    print("\nNote: You need a free PhysioNet account with data use agreement signed.")
    print("Register at: https://physionet.org/register/\n")

    password = input("PhysioNet password: ")
    for patient in patients:
        print(f"Downloading {patient}...")
        download_patient(args.username, password, patient, output_dir)

    print(f"\nDownload complete. Data saved to {output_dir}/")


if __name__ == "__main__":
    main()
