"""Run with python -B -m unittest discover -s tests -p test_final_analysis.py."""
import sys
import unittest
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from final_analysis import (HOURS, VEHICLES, POI_NAMES, cluster_place_names, filter_panel,
                            fit_clusters, grid_hour, load_data, rain_pairs, select_tickets,
                            weighted_summary)


def row(camera="a", time="2026-08-25 06:00", frames=1, total=2, rain=0):
    t = pd.Timestamp(time)
    return dict(camera_id=camera, slot_hour=t, hour=t.hour, date=t.normalize(),
                is_weekend=t.dayofweek >= 5, frames=frames, n_total=total,
                pcu=total, n_car=total, n_motorcycle=0, n_bus=0, n_truck=0,
                precipitation=rain, group="P01")


class FinalAnalysisTests(unittest.TestCase):
    def test_original_weather_rejoin_shifts_rain_only(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "external").mkdir()
            pd.DataFrame({"camera_id": ["a"], "location": ["example"], "latitude": [13.7], "longitude": [100.5]}).to_csv(root / "cctv_info.csv", index=False)
            pd.DataFrame([row()]).to_csv(root / "external/panel_camera_hour.csv", index=False)
            pd.DataFrame({"camera_id": ["a", "a"], "slot_hour": ["2026-08-25 06:00", "2026-08-25 07:00"],
                          "precipitation": [0, 2], "temperature_2m": [25, 30], "grid_lat": [13.7] * 2, "grid_lon": [100.5] * 2}).to_csv(root / "external/weather_hourly.csv", index=False)
            data = load_data(root, "2026-08-25", "2026-08-25")
            self.assertEqual(data["panel"].iloc[0].precipitation, 2)
            self.assertEqual(data["panel"].iloc[0].temperature_2m, 25)
            self.assertTrue(data["air"].empty)
            self.assertTrue(data["tickets"].empty)

    def test_frame_weighting_does_not_average_hourly_means(self):
        p = pd.DataFrame([row(frames=1, total=10), row(time="2026-08-25 07:00", frames=9, total=0)])
        result = weighted_summary(p, ["camera_id"]).iloc[0]
        self.assertAlmostEqual(result.n_total, 1)
        self.assertEqual(result.frames, 10)

    def test_grid_deduplication_prevents_camera_count_weighting(self):
        p = pd.DataFrame({"air_lat": [1, 1, 2], "air_lon": [1, 1, 2],
                          "slot_hour": pd.to_datetime(["2026-08-25 06:00"] * 3), "pm2_5": [10, 10, 30]})
        grid = grid_hour(p, "pm2_5", "air")
        self.assertEqual(len(grid), 2)
        self.assertEqual(grid.pm2_5.mean(), 20)

    def test_rain_baseline_matches_camera_hour_and_daytype(self):
        p = pd.DataFrame([row(total=10), row(time="2026-08-26 06:00", total=15, rain=1),
                          row(time="2026-08-25 07:00", total=100),
                          row(camera="b", time="2026-08-26 06:00", total=20, rain=1)])
        pairs = rain_pairs(p, "n_total")
        self.assertEqual(len(pairs), 1)
        self.assertEqual(pairs.iloc[0].difference, 5)

    def test_missing_rain_is_not_dry(self):
        p = pd.DataFrame([row(rain=np.nan), row(time="2026-08-26 06:00", rain=1)])
        self.assertTrue(rain_pairs(p, "n_total").empty)

    def test_cluster_caps_distinct_profiles_and_is_reproducible(self):
        f = pd.DataFrame({"x": [0, 0, 10, 10]}, index=list("abcd"))
        labels, _, k = fit_clusters(f, 10)
        self.assertEqual(k, 2)
        self.assertTrue(labels.equals(fit_clusters(f, 10)[0]))
        self.assertEqual(fit_clusters(f * 0, 10)[2], 1)
        self.assertEqual(fit_clusters(f.iloc[:0])[2], 0)

    def test_place_names_describe_offices_and_schools(self):
        counts = pd.DataFrame({"poi_count_office": [10, 12, 0, 0],
                               "poi_count_school": [0, 0, 10, 12]}, index=list("abcd"))
        labels = pd.Series([1, 1, 2, 2], index=counts.index)
        names = cluster_place_names(counts, labels)
        self.assertEqual(names[1], "ใกล้สำนักงาน")
        self.assertEqual(names[2], "ใกล้โรงเรียน/วิทยาลัย")
        self.assertEqual(len(POI_NAMES), 7)
        self.assertNotIn("bus_stop", POI_NAMES)
        self.assertNotIn("traffic_signal", POI_NAMES)

    def test_empty_pois_do_not_get_an_invented_school_or_office_label(self):
        counts = pd.DataFrame({"poi_count_office": [0, 0], "poi_count_school": [0, 0]})
        names = cluster_place_names(counts, pd.Series([1, 1]))
        self.assertEqual(names[1], "สถานที่โดยรวมเบาบาง")

    def test_filters_do_not_mutate_reference(self):
        p = pd.DataFrame([row(), row(time="2026-08-26 07:00")])
        selected = filter_panel(p, ["2026-08-25", "2026-08-25"], (6, 6), "ทั้งหมด", ["a"])
        self.assertEqual(len(selected), 1)
        self.assertEqual(len(p), 2)
        self.assertTrue(filter_panel(p, ["2026-08-25"] * 2, (6, 20), "เสาร์–อาทิตย์", ["a"]).empty)

    def test_tickets_use_actual_distance_and_exclusive_end(self):
        t = pd.DataFrame({"ticket_id": ["1", "2", "3"],
                          "timestamp": pd.to_datetime(["2026-08-25 06:00", "2026-08-25 06:00", "2026-08-26 00:00"]),
                          "nearest_camera_id": ["a"] * 3, "dist_to_camera_m": [500, 501, 100]})
        result = select_tickets(t, ["2026-08-25"] * 2, (0, 23), "ทั้งหมด", ["a"])
        self.assertEqual(result.ticket_id.tolist(), ["1"])


if __name__ == "__main__":
    unittest.main()
