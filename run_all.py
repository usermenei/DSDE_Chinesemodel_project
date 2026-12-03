"""End-to-end pipeline.

  1. detect    YOLO11 vehicle detection on all CCTV frames            -> output/detections/
  2. spatial   spatio-temporal + spatial statistics, maps, figures     -> output/
  3. scrape    external data: weather, air quality, Traffy, OSM        -> external/
  4. external  integrate external data + analysis                      -> output/external_analysis/
  5. transit   taxi (colour + CLIP) and bus counts                     -> output/public_transport/
  6. scene     crosswalk blocking on red + pedestrians (scene_config.json) -> output/scene/
  then:        python -m streamlit run app.py

  python run_all.py                       # everything (each step is cached / resumable)
  python run_all.py --steps spatial external
  python run_all.py --refresh-scrape      # re-download API data
"""
import argparse
import time

import config as C

STEPS = ["detect", "spatial", "scrape", "external", "transit", "scene"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", nargs="*", choices=STEPS, default=STEPS)
    ap.add_argument("--refresh-scrape", action="store_true")
    a = ap.parse_args()
    t_all = time.time()
    for step in STEPS:
        if step not in a.steps:
            continue
        print(f"\n{'=' * 70}\n  STEP: {step}\n{'=' * 70}")
        t0 = time.time()
        if step == "detect":
            import detect_vehicles
            detect_vehicles.run(argparse.Namespace(weights=C.YOLO_WEIGHTS, imgsz=C.IMG_SIZE, conf=C.CONF_THRES,
                                                   batch=C.BATCH_SIZE, limit=0, cameras=None))
        elif step == "spatial":
            import spatial_analysis
            spatial_analysis.main()
        elif step == "scrape":
            from scrapers import air_quality, osm, traffy, weather
            for name, job in (("weather", weather.run), ("air", air_quality.run),
                              ("traffy", traffy.run), ("osm", osm.run)):
                try:
                    job(a.refresh_scrape)
                except Exception as e:  # one dead API should not stop the pipeline
                    print(f"[{name}] FAILED: {e} - continuing with cached data if any")
        elif step == "external":
            import integrate_external
            integrate_external.main()
        elif step == "transit":
            import public_transport
            public_transport.main()
        elif step == "scene":
            import scene_analysis
            scene_analysis.main()
        print(f"--- {step} done in {time.time() - t0:.0f}s")
    print(f"\nPipeline finished in {(time.time() - t_all) / 60:.1f} min. Dashboard: python -m streamlit run app.py")


if __name__ == "__main__":
    main()
