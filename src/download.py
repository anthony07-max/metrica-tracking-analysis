"""Download Metrica Sports' public sample tracking and event data (games 1 and 2).

Source: https://github.com/metrica-sports/sample-data (anonymised; acknowledge Metrica Sports when used publicly).
"""
from pathlib import Path
import requests

BASE = "https://raw.githubusercontent.com/metrica-sports/sample-data/master/data"
RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
FILES = [
    f"Sample_Game_{g}/Sample_Game_{g}_{kind}.csv"
    for g in (1, 2)
    for kind in ("RawTrackingData_Home_Team", "RawTrackingData_Away_Team", "RawEventsData")
]


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    for f in FILES:
        out = RAW / Path(f).name
        if out.exists() and out.stat().st_size > 0:
            print("exists", out.name)
            continue
        r = requests.get(f"{BASE}/{f}", timeout=120)
        r.raise_for_status()
        out.write_bytes(r.content)
        print("saved", out.name, f"{len(r.content)/1e6:.1f} MB")


if __name__ == "__main__":
    main()
