"""Run every scraper:  python -m scrapers [--refresh] [--only weather air traffy osm]"""
import argparse
import time

from scrapers import air_quality, osm, traffy, weather

JOBS = {"weather": weather.run, "air": air_quality.run, "traffy": traffy.run, "osm": osm.run}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true", help="re-download instead of using cached raw JSON")
    ap.add_argument("--only", nargs="*", choices=list(JOBS), default=list(JOBS))
    a = ap.parse_args()
    failed = []
    for name in a.only:
        t0 = time.time()
        try:
            JOBS[name](a.refresh)
            print(f"[{name}] ok in {time.time() - t0:.0f}s\n")
        except Exception as e:  # keep going - one dead API should not kill the others
            failed.append(name)
            print(f"[{name}] FAILED: {e}\n")
    if failed:
        raise SystemExit(f"Failed sources: {failed}")
