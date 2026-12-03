from __future__ import annotations

import hashlib
from pathlib import Path
from urllib.request import urlopen

DATASET_URL = (
    "https://raw.githubusercontent.com/rfordatascience/tidytuesday/"
    "d75aaa0d31596ad6487ae0db20138067d301e031/"
    "data/2020/2020-02-11/hotels.csv"
)
EXPECTED_MD5 = "5bf588c5a949443e021fb7c847d31b27"
DATA_PATH = Path("data/hotel_bookings.csv")


def fetch_dataset(destination: Path = DATA_PATH) -> str:
    with urlopen(DATASET_URL, timeout=30) as response:
        contents = response.read()

    actual_md5 = hashlib.md5(contents).hexdigest()
    if actual_md5 != EXPECTED_MD5:
        raise ValueError(
            f"Downloaded dataset MD5 mismatch: expected {EXPECTED_MD5}, "
            f"got {actual_md5}."
        )

    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(contents)
    return actual_md5


def main() -> None:
    md5 = fetch_dataset()
    print(f"Downloaded {DATA_PATH}; verified MD5 {md5}.")


if __name__ == "__main__":
    main()
