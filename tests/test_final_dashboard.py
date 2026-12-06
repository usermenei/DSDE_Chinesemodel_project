"""Regression: changing a fitted clustering must update every visible group."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from streamlit.testing.v1 import AppTest
from final_dashboard import PAGES, cached_models, revisions
import config as C


class ClusterControlsTests(unittest.TestCase):
    def test_analysis_page_filters_and_missing_comparison_days(self):
        entry = Path(__file__).resolve().parents[1] / "final_dashboard.py"
        app = AppTest.from_file(str(entry), default_timeout=120).run()

        def check():
            self.assertFalse(app.exception, [e.message for e in app.exception])

        app.session_state["final_page"] = PAGES[2]
        app.run()
        check()
        self.assertEqual(len(app.get("iframe")), 1)
        playback = app.get("iframe")[0].proto.srcdoc
        self.assertIn('traffic-hour-playback', playback)
        self.assertIn('setInterval', playback)
        self.assertIn('500)', playback)
        self.assertIn('#172554', playback)
        self.assertFalse(any(w.key == "final_radius" for w in app.slider))
        self.assertFalse(any(w.key == "final_rain_threshold" for w in app.slider))
        app.radio(key="final_traffic_map_mode").set_value("เช้า / เที่ยง / เย็น").run()
        app.slider(key="final_traffic_periods").set_value((10, 10)).run()
        check()
        self.assertTrue(app.warning)
        app.slider(key="final_traffic_periods").set_value((9, 14)).run()
        app.slider(key="final_hours").set_value((17, 19)).run()
        check()
        app.radio(key="final_traffic_map_period").set_value("เย็น").run()
        check()
        self.assertEqual(len(app.get("iframe")), 1)

        app.session_state["final_page"] = PAGES[3]
        app.run()
        check()
        self.assertEqual(app.metric[0].value, "7,246")  # All dates, all 24 report hours.
        app.multiselect(key="final_groups_P").set_value([]).run()
        check()
        self.assertEqual(app.metric[0].value, "7,246")  # All-area scope is independent of groups.
        app.checkbox(key="final_report_all").set_value(False).run()
        check()
        self.assertEqual(app.metric[0].value, "1,840")
        app.multiselect(key="final_report_categories").set_value(["cat_traffic", "cat_road"]).run()
        check()
        total = int(app.metric[0].value.replace(",", ""))
        self.assertTrue(1840 <= total <= 1840 + 1452)
        app.multiselect(key="final_report_categories").set_value([]).run()
        check()
        self.assertTrue(app.info)
        groups = app.multiselect(key="final_groups_P").options
        app.multiselect(key="final_groups_P").set_value(groups).run()

        app.selectbox(key="final_daytype").set_value("วันธรรมดา").run()
        app.session_state["final_page"] = PAGES[5]
        app.run()
        check()
        self.assertFalse(any(w.key == "final_daytype" for w in app.selectbox))
        self.assertEqual(app.metric[0].value, "5")
        self.assertEqual(app.metric[1].value, "2")
        app.radio(key="final_weekend_effect_unit").set_value("เปอร์เซ็นต์").run()
        check()
        self.assertEqual(len(app.get("iframe")), 1)
        app.radio(key="final_weekend_map_mode").set_value("วันธรรมดา").run()
        check()
        app.date_input(key="final_dates").set_value((__import__('datetime').date(2026, 8, 25),) * 2).run()
        check()
        self.assertTrue(app.info)
        app.date_input(key="final_dates").set_value((__import__('datetime').date(2026, 8, 25), __import__('datetime').date(2026, 8, 31))).run()
        app.session_state["final_page"] = PAGES[4]
        app.run()
        app.selectbox(key="final_daytype").set_value("ทั้งหมด").run()

        app.session_state["final_page"] = PAGES[4]
        app.run()
        self.assertEqual(len(app.get("iframe")), 1)
        app.radio(key="final_rain_map_mode").set_value("ฝนตก").run()
        check()
        for radio in app.radio:
            if radio.key == "final_rain_effect_unit":
                radio.set_value("เปอร์เซ็นต์").run()
                check()
                break
        first_camera = app.multiselect(key="final_camera_ids_P").options[0]
        app.multiselect(key="final_camera_ids_P").set_value([first_camera]).run()
        check()
        self.assertTrue(app.warning or app.info)  # One camera cannot meet the five-camera rule.
        app.slider(key="final_rain_threshold").set_value(10.).run()
        check()

    def test_k_refits_reset_obsolete_filters_and_update_profile_tables(self):
        entry = Path(__file__).resolve().parents[1] / "final_dashboard.py"
        app = AppTest.from_file(str(entry), default_timeout=120).run()
        app.session_state["final_page"] = "2 · Clustering"
        app.run()

        self.assertFalse(any(widget.key == "final_view" for widget in app.radio))
        self.assertFalse(any(widget.key == "final_kb" for widget in app.selectbox))
        self.assertEqual(app.slider(key="final_radius").value, 500)
        self.assertFalse(any(w.key == "final_metric" for w in app.selectbox))
        model = cached_models(str(C.ROOT), revisions(), 500, None)
        self.assertEqual(len(model["counts"].columns), 7)
        self.assertNotIn("poi_count_bus_stop", model["counts"])
        self.assertNotIn("poi_count_traffic_signal", model["counts"])

        def check_groups(count):
            self.assertFalse(app.exception, [e.message for e in app.exception])
            widget = app.multiselect(key="final_groups_P")
            expected = widget.options
            self.assertEqual(len(expected), count)
            self.assertTrue(all(" · " in label for label in expected))
            self.assertEqual(widget.value, expected)
            profile = app.dataframe[0].value
            self.assertEqual(profile["กลุ่ม"].tolist(), expected)
            self.assertEqual(len(profile), count)
            self.assertEqual(profile["จำนวนกล้อง"].sum(), 100)

        first_group = app.multiselect(key="final_groups_P").options[0]
        app.multiselect(key="final_groups_P").set_value([first_group]).run()
        camera_widget = app.multiselect(key="final_camera_ids_P")
        camera_widget.set_value([camera_widget.options[0]]).run()
        app.selectbox(key="final_kp").set_value(5).run()
        check_groups(5)
        self.assertEqual(app.multiselect(key="final_camera_ids_P").value, [])
        app.selectbox(key="final_kp").set_value(2).run()
        check_groups(2)
        app.selectbox(key="final_kp").set_value(10).run()
        check_groups(10)

        # Preserve deliberate report filters when the clustering did not change.
        first_group = app.multiselect(key="final_groups_P").options[0]
        app.multiselect(key="final_groups_P").set_value([first_group]).run()
        app.session_state["final_page"] = PAGES[0]
        app.run()
        app.selectbox(key="final_metric").set_value("รถบรรทุก / เฟรม").run()
        self.assertEqual(app.multiselect(key="final_groups_P").value, [first_group])
        app.session_state["final_page"] = PAGES[1]
        app.run()
        self.assertEqual(app.slider(key="final_radius").value, 500)
        self.assertEqual(app.selectbox(key="final_kp").value, 10)
        app.slider(key="final_radius").set_value(1500).run()
        check_groups(10)
        for page in PAGES:
            app.session_state["final_page"] = page
            app.run()
            self.assertFalse(app.exception, [e.message for e in app.exception])
            self.assertGreaterEqual(len(app.get("iframe")), 1, f"Missing map: {page}")
        app.session_state["final_page"] = PAGES[7]
        app.run()
        app.selectbox(key="final_pollutant").set_value("NO₂").run()
        self.assertFalse(app.exception, [e.message for e in app.exception])
        self.assertIn("NO₂", app.get("iframe")[0].proto.srcdoc)


if __name__ == "__main__":
    unittest.main()
