"""Download PeruFoodNet (Mendeley Data, CC BY 4.0), verify its checksum and extract it.

Usage:
    python scripts/download_data.py            # downloads to data/raw/ and extracts
    python scripts/download_data.py --skip-download   # only verifies and extracts an existing zip
"""
import argparse
import hashlib
import shutil
import urllib.request
import zipfile
from pathlib import Path

URL = ("https://data.mendeley.com/public-files/datasets/hxhbbm497d/files/"
       "fdb678ce-c70a-400d-b55f-64853316007b/file_downloaded")
SHA256 = "1409ab250290ffcb707e788a4247ddfaab76e969119e4a8cbf6104b893168fb5"
ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "raw")
    parser.add_argument("--skip-download", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    zip_path = args.output / "PeruFoodNet.zip"

    if not args.skip_download:
        print(f"Downloading {URL} (about 758 MB)...")
        request = urllib.request.Request(URL, headers={"User-Agent": "python-urllib"})
        with urllib.request.urlopen(request, timeout=300) as response, zip_path.open("wb") as f:
            shutil.copyfileobj(response, f, 1 << 20)

    digest = sha256(zip_path)
    if digest != SHA256:
        raise SystemExit(f"Checksum mismatch: {digest} (expected {SHA256})")
    print("Checksum OK")

    with zipfile.ZipFile(zip_path) as archive:
        names = [n for n in archive.namelist() if not n.endswith("/")]
        unsafe = [n for n in names if n.startswith("/") or ".." in Path(n).parts]
        if unsafe:
            raise SystemExit(f"Unsafe paths in archive: {unsafe[:3]}")
        archive.extractall(args.output)
    print(f"Extracted {len(names)} files to {args.output / 'Dataset PeruFoodNet'}")


if __name__ == "__main__":
    main()
