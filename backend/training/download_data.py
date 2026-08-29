import os
import sys
import zipfile
import requests
from pathlib import Path
from tqdm import tqdm

DIV2K_VALID_HR_URL = "https://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_valid_HR.zip"
# Fallback mirror or alternative sources if ETHZ is unreachable
DIV2K_FALLBACK_URL = "http://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_valid_HR.zip"

KADID10K_CSV_URL = "http://database.mmsp-kn.de/kadid10k.csv"

RAW_DATA_DIR = Path("data/raw")
DIV2K_DIR = RAW_DATA_DIR / "DIV2K_valid_HR"
KADID_DIR = RAW_DATA_DIR / "kadid10k"


def download_file(url: str, dest_path: Path, timeout: int = 60) -> bool:
    print(f"Downloading from {url} to {dest_path}...")
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        response = requests.get(url, stream=True, timeout=timeout)
        if response.status_code != 200:
            print(f"HTTP {response.status_code} error when requesting {url}")
            return False
        
        total_size = int(response.headers.get("content-length", 0))
        with open(dest_path, "wb") as f, tqdm(
            desc=dest_path.name,
            total=total_size,
            unit="iB",
            unit_scale=True,
            unit_divisor=1024,
        ) as bar:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    size = f.write(chunk)
                    bar.update(size)
        return True
    except Exception as e:
        print(f"Failed to download {url}: {e}")
        if dest_path.exists():
            dest_path.unlink()
        return False


def setup_div2k():
    DIV2K_DIR.mkdir(parents=True, exist_ok=True)
    existing_images = list(DIV2K_DIR.glob("*.png")) + list(DIV2K_DIR.glob("*.jpg"))
    if len(existing_images) >= 100:
        print(f"DIV2K already downloaded ({len(existing_images)} images in {DIV2K_DIR}).")
        return True

    zip_path = RAW_DATA_DIR / "DIV2K_valid_HR.zip"
    success = download_file(DIV2K_VALID_HR_URL, zip_path)
    if not success:
        print("Retrying with fallback URL...")
        success = download_file(DIV2K_FALLBACK_URL, zip_path)

    if not success:
        print("\n" + "=" * 60)
        print("ERROR: Automated download of DIV2K_valid_HR failed.")
        print("Manual action required:")
        print(f"1. Download DIV2K_valid_HR.zip from: {DIV2K_VALID_HR_URL}")
        print(f"2. Extract the 100 PNG files to: {DIV2K_DIR.resolve()}")
        print("=" * 60 + "\n")
        return False

    print(f"Extracting {zip_path}...")
    try:
        with zipfile.ZipFile(zip_path, "r") as z:
            z.extractall(RAW_DATA_DIR)
        print(f"Extracted to {RAW_DATA_DIR}")
        # Clean up zip
        if zip_path.exists():
            zip_path.unlink()
        return True
    except Exception as e:
        print(f"Extraction failed: {e}")
        return False


def setup_kadid():
    KADID_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = KADID_DIR / "kadid10k.csv"
    if csv_path.exists():
        print(f"KADID-10k metadata already present at {csv_path}")
        return True

    success = download_file(KADID10K_CSV_URL, csv_path)
    if not success:
        print("\n" + "=" * 60)
        print("NOTE: KADID-10k metadata download attempted.")
        print(f"Target URL: {KADID10K_CSV_URL}")
        print(f"Target path: {csv_path.resolve()}")
        print("=" * 60 + "\n")
        return False
    return True


if __name__ == "__main__":
    div2k_ok = setup_div2k()
    kadid_ok = setup_kadid()
    print(f"Summary: DIV2K: {'OK' if div2k_ok else 'FAILED'}, KADID metadata: {'OK' if kadid_ok else 'FAILED'}")
