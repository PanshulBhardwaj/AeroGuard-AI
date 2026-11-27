"""Download C-MAPSS from Kaggle (needs Kaggle API credentials) or explain manual setup."""
import subprocess
import sys
from pathlib import Path

DATASET = "behrad3d/nasa-cmaps"
RAW = Path("data/raw")


def main() -> int:
    RAW.mkdir(parents=True, exist_ok=True)
    if any(RAW.rglob("train_FD001.txt")):
        print("Dataset already present in data/raw - nothing to do.")
        return 0
    print(f"Downloading {DATASET} via Kaggle API ...")
    try:
        subprocess.run(
            [sys.executable, "-m", "kaggle", "datasets", "download", "-d", DATASET,
             "-p", str(RAW), "--unzip"], check=True)
    except (subprocess.CalledProcessError, FileNotFoundError):
        print(
            "\nKaggle download failed. Either:\n"
            "  A) Create an API token at kaggle.com > Settings > API, save it as\n"
            "     %USERPROFILE%\\.kaggle\\kaggle.json, then re-run this script; or\n"
            "  B) Download the zip manually from\n"
            "     https://www.kaggle.com/datasets/behrad3d/nasa-cmaps\n"
            "     and extract it anywhere inside data/raw/ (subfolders are fine)."
        )
        return 1
    print("Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
