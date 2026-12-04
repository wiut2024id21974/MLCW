"""downloads the 2 raw OpenFEMA files into data/raw/

    python scripts/download_data.py            # skip files that already exist
    python scripts/download_data.py --force    # re-download everything

NB OpenFEMA updates the data now and then - the project uses the copy from 25 Nov 2026,
a fresh download might give slightly different numbers
"""
from __future__ import annotations

import argparse
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]

RAW_DIR = ROOT / "data" / "raw"
OPENFEMA = "https://www.fema.gov/api/open/v2"
# only disaster 4827, all records, csv
FEMA_FILES = {
    "IndividualsAndHouseholdsProgramValidRegistrations.csv":
        f"{OPENFEMA}/IndividualsAndHouseholdsProgramValidRegistrations"
        "?$filter=disasterNumber eq 4827&$format=csv&$allrecords=true",
    "disaster_declarations_4827.csv":
        f"{OPENFEMA}/DisasterDeclarationsSummaries"
        "?$filter=disasterNumber eq 4827&$format=csv&$allrecords=true",
}


def download(url: str, dest: Path) -> None:
    """streams in 1MB chunks, the file is big"""
    with requests.get(url, stream=True, timeout=600) as r:
        r.raise_for_status()
        with open(dest, "wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 20):
                f.write(chunk)


def main(force: bool = False) -> None:
    """skips files that are already there unless --force"""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for name, url in FEMA_FILES.items():
        dest = RAW_DIR / name
        if dest.exists() and not force:
            print(f"skip {name} (exists)")
            continue
        print(f"download {name} ...")
        download(url, dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="re-download existing files")
    main(force=parser.parse_args().force)
