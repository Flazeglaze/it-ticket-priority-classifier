"""Download the IT Ticket Triage dataset into data/raw/."""

from pathlib import Path
from urllib.request import urlretrieve

BASE = "https://huggingface.co/datasets/shreyabatra6/it-ticket-triage/resolve/main/data"
SPLITS = ("train", "validation", "test")

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        dest = DATA_DIR / f"{split}.parquet"
        if dest.exists():
            print(f"{split}: already exists ({dest.stat().st_size} bytes)")
            continue
        url = f"{BASE}/{split}-00000-of-00001.parquet"
        print(f"{split}: downloading {url}")
        urlretrieve(url, dest)
        print(f"{split}: saved to {dest}")
    print("Done. Files are in", DATA_DIR)


if __name__ == "__main__":
    main()
