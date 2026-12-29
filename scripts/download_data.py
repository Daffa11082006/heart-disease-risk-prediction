from pathlib import Path
import hashlib
import urllib.request

DATA_URL = (
    "https://github.com/Daffa11082006/"
    "heart-disease-risk-prediction/releases/download/data-v1.0.0/heart.csv"
)
RAW_PATH = Path("data/raw/heart.csv")
CHECKSUM_PATH = Path("metadata/checksums.sha256")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def expected_sha256() -> str:
    line = CHECKSUM_PATH.read_text(encoding="utf-8").strip().splitlines()[0]
    return line.split()[0]


def main() -> None:
    RAW_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not RAW_PATH.exists():
        print(f"Downloading {DATA_URL} -> {RAW_PATH}")
        urllib.request.urlretrieve(DATA_URL, RAW_PATH)
        RAW_PATH.chmod(0o444)
    else:
        print(f"{RAW_PATH} already exists, skipping download")

    actual = sha256_file(RAW_PATH)
    expected = expected_sha256()
    if actual != expected:
        raise ValueError(f"Checksum mismatch! expected={expected} actual={actual}")
    print(f"OK: {RAW_PATH} matches SHA256 {actual[:12]}...")


if __name__ == "__main__":
    main()
