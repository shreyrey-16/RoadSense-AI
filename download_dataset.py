"""
Download and extract the BDD100K 100K-image archive from a public Hugging Face mirror.
The archive is approximately 5.7 GB. Use only for research/education and follow the
original BDD100K terms. The downloader does not fetch the 1.8 TB video collection.
"""
from pathlib import Path
import zipfile
from huggingface_hub import hf_hub_download

REPO_ID = "Xing1210/bdd100k"
FILENAME = "bdd100k_images_100k.zip"
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
ARCHIVE_DIR = DATA_DIR / "downloads"
EXTRACT_DIR = DATA_DIR / "bdd100k"

def download_bdd100k():
    ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
    EXTRACT_DIR.mkdir(parents=True, exist_ok=True)
    archive = hf_hub_download(
        repo_id=REPO_ID,
        repo_type="dataset",
        filename=FILENAME,
        local_dir=str(ARCHIVE_DIR),
    )
    print(f"Downloaded archive: {archive}")
    print("Extracting BDD100K images. This can take several minutes...")
    with zipfile.ZipFile(archive, "r") as zf:
        bad = zf.testzip()
        if bad:
            raise RuntimeError(f"Archive integrity check failed at {bad}")
        zf.extractall(EXTRACT_DIR)
    print(f"Extraction complete: {EXTRACT_DIR}")
    candidates = list(EXTRACT_DIR.rglob("*.jpg")) + list(EXTRACT_DIR.rglob("*.jpeg"))
    print(f"Found {len(candidates):,} image files.")
    if not candidates:
        raise RuntimeError("No images found after extraction. Check the archive layout.")
    return EXTRACT_DIR

if __name__ == "__main__":
    download_bdd100k()
