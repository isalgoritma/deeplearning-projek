import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest

from app_pages.common import MODE_TAMPILAN


APP_FILE = Path(__file__).resolve().parents[1] / "streamlit_app.py"


class StreamlitAppTests(unittest.TestCase):
    def test_all_pages_render_without_exceptions(self):
        app = AppTest.from_file(str(APP_FILE), default_timeout=120).run()
        self.assertFalse(app.exception)

        for page_path in (
            "app_pages/comparison.py",
            "app_pages/gradcam.py",
            "app_pages/about.py",
            "app_pages/classification.py",
        ):
            with self.subTest(page=page_path):
                app.switch_page(page_path).run()
                self.assertFalse(app.exception)

    def test_sample_selection_runs_in_current_mode(self):
        app = AppTest.from_file(str(APP_FILE), default_timeout=120).run()
        app.button(key="example_Plastik").click().run()
        app.button(key="classify_button").click().run()

        self.assertFalse(app.exception)
        self.assertIn("Hasil klasifikasi", [heading.value for heading in app.subheader])
        if MODE_TAMPILAN:
            self.assertTrue(
                any("Mode tampilan" in element.value for element in app.info)
            )
        else:
            self.assertTrue(app.image)

    def test_comparison_views_render_from_available_assets(self):
        app = AppTest.from_file(str(APP_FILE), default_timeout=120).run()
        app.switch_page("app_pages/comparison.py").run()

        for option in (
            "Kurva latih",
            "Confusion matrix",
            "Per kelas",
            "Fase 1 vs 2",
            "3 kelompok",
        ):
            with self.subTest(view=option):
                app.get("segmented_control")[0].set_value(option).run()
                self.assertFalse(app.exception)

    def test_non_image_upload_shows_validation_error(self):
        app = AppTest.from_file(str(APP_FILE), default_timeout=120).run()
        app.file_uploader[0].set_value(
            ("dokumen.pdf", b"%PDF-1.7", "application/pdf")
        ).run()

        self.assertFalse(app.exception)
        self.assertTrue(
            any("tidak didukung" in element.value.lower() for element in app.error)
        )


if __name__ == "__main__":
    unittest.main()
