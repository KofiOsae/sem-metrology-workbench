import io
import json
import unittest
from unittest.mock import AsyncMock, patch

import numpy as np
from PIL import Image

import web_app


class BrowserMetrologyTests(unittest.TestCase):
    def test_particle_crop_preserves_original_coordinates(self):
        image = io.BytesIO()
        Image.new("RGB", (100, 80)).save(image, format="PNG")
        image.seek(0)
        rows = [{"Centroid X (px)": 3.0, "Centroid Y (px)": 4.0}]
        with patch.object(web_app, "detect_footer", return_value=80), \
             patch.object(web_app, "detect_scale_bar", return_value=None), \
             patch.object(web_app, "_recommend_model", return_value=None), \
             patch.object(web_app, "analyze_shapes", return_value=(rows, None, [])) as detector, \
             patch.object(web_app, "shape_overlay", side_effect=lambda rgb, *_: np.asarray(rgb)):
            request = web_app.analyze(
                image=AsyncMock(read=AsyncMock(return_value=image.getvalue())), recipe="particles",
                nm_per_px=2, min_size_nm=10, max_size_nm=100, sensitivity=.82,
                polarity="bright", orientation="auto", reject_border=True,
                reference_roi="", analysis_roi="[10,20,40,30]", scale_line="",
                calibration_source="direct", period_x_nm=500, period_y_nm=0,
                layer_period_count=0, class_mode="one", classes_confirmed=False,
            )
            # The mocked read completes synchronously; no local event-loop
            # sockets are needed to exercise the analysis implementation.
            with self.assertRaises(StopIteration) as finished:
                request.send(None)
            response = finished.exception.value
        self.assertEqual(detector.call_args.args[0].shape, (30, 40))
        result = json.loads(response.body)
        self.assertEqual(result["rows"][0]["Centroid X (px)"], 13)
        self.assertEqual(result["rows"][0]["Centroid Y (px)"], 24)
        self.assertNotIn("Period X confidence (%)", result["rows"][0])
