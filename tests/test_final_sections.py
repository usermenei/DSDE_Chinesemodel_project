"""Statistical and filter regression cases for the four focused analysis pages."""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from final_analysis import (assign_periods, period_summary, report_selection,
                            complaint_grid, rain_group_summary, weekend_comparison)


def row(camera="a", time="2026-08-25 06:00", frames=1, total=2, rain=0):
    t = pd.Timestamp(time)
    return dict(group="P01", camera_id=camera, slot_hour=t, date=t.normalize(), hour=t.hour,
                is_weekend=t.dayofweek >= 5, frames=frames, n_total=total, pcu=total,
                n_car=total, n_motorcycle=0, n_bus=0, n_truck=0, precipitation=rain)


class FocusedAnalysisTests(unittest.TestCase):
    def test_period_boundaries_cover_each_hour_once(self):
        p = pd.DataFrame([row(time=f"2026-08-25 {h:02d}:00") for h in [6, 10, 11, 15, 16, 20]])
        self.assertEqual(assign_periods(p).period.tolist(), ["เช้า", "เช้า", "เที่ยง", "เที่ยง", "เย็น", "เย็น"])
        with self.assertRaises(ValueError):
            assign_periods(p, (10, 10))

    def test_period_means_weight_frames_within_camera_then_cameras_equally(self):
        p = pd.DataFrame([row(frames=1, total=10), row(time="2026-08-25 07:00", frames=9, total=0), row(camera="b", frames=1, total=20)])
        s = period_summary(p, "n_total")
        self.assertEqual(len(s), 1)  # Missing periods are not fabricated as zero.
        self.assertAlmostEqual(s.iloc[0].value, 10.5)
        self.assertEqual(s.iloc[0].cameras, 2)

    def test_all_area_reports_keep_night_and_distant_cases(self):
        t = pd.DataFrame({"ticket_id": ["1", "1", "2"], "timestamp": pd.to_datetime(["2026-08-25 02:00"] * 2 + ["2026-08-25 10:00"]),
                          "nearest_camera_id": ["a", "a", "b"], "dist_to_camera_m": [2000, 2000, 100],
                          "cat_traffic": [True, True, False], "cat_road": [True, True, True]})
        all_area = report_selection(t, ["2026-08-25"] * 2, categories=["cat_traffic", "cat_road"])
        self.assertEqual(set(all_area.ticket_id), {"1", "2"})
        self.assertEqual(len(all_area), 2)
        self.assertTrue(report_selection(t, ["2026-08-25"] * 2, categories=[]).empty)
        self.assertTrue(report_selection(t, ["2026-08-25"] * 2, camera_ids=["a"]).empty)

    def test_grid_count_preserves_unique_geolocated_tickets(self):
        t = pd.DataFrame({"ticket_id": ["1", "1", "2", "3"], "latitude": [13.7, 13.7, 13.7, np.nan], "longitude": [100.5] * 4})
        result = complaint_grid(t)
        self.assertEqual(result.complaints.sum(), 2)

    def test_rain_group_summary_requires_five_cameras_and_twenty_matched_wet_hours(self):
        rows = []
        for camera in "abcde":
            rows.append(row(camera=camera, time="2026-08-24 06:00", total=10))
            rows.extend(row(camera=camera, time=f"2026-08-{day:02d} 06:00", total=20, rain=1) for day in range(25, 29))
        s, pairs = rain_group_summary(pd.DataFrame(rows), "n_total")
        self.assertEqual(len(pairs), 20)
        self.assertEqual(s.iloc[0].dry, 10)
        self.assertEqual(s.iloc[0].wet, 20)
        self.assertEqual(s.iloc[0].percent_difference, 100)
        self.assertTrue(s.iloc[0].enough)
        zero, _ = rain_group_summary(pd.DataFrame([row(total=0), row(time="2026-08-26 06:00", total=1, rain=1)]), "n_total")
        self.assertTrue(pd.isna(zero.iloc[0].percent_difference))
        self.assertFalse(zero.iloc[0].enough)

    def test_weekend_pairs_same_camera_hour_not_unequal_day_totals(self):
        p = pd.DataFrame([row(total=0, frames=9), row(time="2026-08-26 06:00", total=100, frames=1),
                          row(time="2026-08-29 06:00", total=20), row(time="2026-08-30 06:00", total=20),
                          row(time="2026-08-25 07:00", total=999), row(camera="b", time="2026-08-29 06:00", total=999)])
        s, pairs = weekend_comparison(p, "n_total")
        self.assertEqual(len(pairs), 1)
        self.assertEqual(s.iloc[0].weekday, 10)
        self.assertEqual(s.iloc[0].weekend, 20)
        self.assertEqual(s.iloc[0].percent_difference, 100)
        missing, _ = weekend_comparison(p[~p.is_weekend], "n_total")
        self.assertTrue(missing.empty)


if __name__ == "__main__":
    unittest.main()
