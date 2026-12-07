import unittest
import numpy as np
from shapely.geometry import box, mapping
from image_bglm.bglm import process, images, metrics, pixel_metrics, prompt


def feature(name, geometry):
    return {"type": "Feature", "properties": {"id": name}, "geometry": mapping(geometry)}


class RasterTests(unittest.TestCase):
    def setUp(self):
        self.doc = {"type": "FeatureCollection", "features": [
            feature("LOCATION_1", box(0, 0, 1, 1)),
            feature("LOCATION_2", box(3, 0, 4, 1)),
            feature("TARGET", box(1, 0, 3, 1)),
        ]}
        self.text = "TARGET is between LOCATION_1 and LOCATION_2"
        self.code = "Between(LOCATION_1,LOCATION_2)"

    def test_grid_preserves_positions_and_colours(self):
        result, reasons, flags = process(self.doc, self.text, self.code)
        self.assertEqual(reasons, [])
        masks, _ = result
        self.assertTrue(all(m.any() for m in masks))
        self.assertLess(np.nonzero(masks[0])[1].mean(), np.nonzero(masks[1])[1].mean())
        self.assertFalse(flags["target_clipped"])
        combined, a, b = images(masks)
        self.assertTrue(((a[:, :, 0] == 220) & (a[:, :, 1] == 55)).any())
        self.assertTrue(((b[:, :, 2] == 220) & (b[:, :, 0] == 45)).any())
        self.assertIn("red reference", prompt(self.text))
        self.assertIn("blue reference", prompt(self.text))

    def test_grid_does_not_depend_on_target(self):
        original, _, _ = process(self.doc, self.text, self.code)
        self.doc["features"][2] = feature("TARGET", box(100, 100, 101, 101))
        result, reasons, flags = process(self.doc, self.text, self.code)
        self.assertIsNone(result)
        self.assertIn("TARGET_empty_raster", reasons)
        self.assertTrue(flags["target_clipped"])
        # A different in-frame target leaves both input masks and bounds unchanged.
        self.doc["features"][2] = feature("TARGET", box(1.2, 0.1, 2.8, 0.9))
        changed, _, _ = process(self.doc, self.text, self.code)
        self.assertEqual(original[1], changed[1])
        np.testing.assert_array_equal(original[0][0], changed[0][0])
        np.testing.assert_array_equal(original[0][1], changed[0][1])

    def test_extra_reference_is_rejected(self):
        self.doc["features"].append(feature("LOCATION_3", box(5, 0, 6, 1)))
        result, reasons, _ = process(self.doc, self.text, self.code)
        self.assertIsNone(result)
        self.assertIn("not_exactly_two_named_references", reasons)

    def test_metrics_and_empty_predictions(self):
        z = np.zeros((2, 2), dtype=bool)
        o = np.ones((2, 2), dtype=bool)
        self.assertEqual(metrics(z, z), (1.0, 1.0))
        self.assertEqual(metrics(z, o), (0.0, 0.0))
        self.assertEqual(metrics(o, o), (1.0, 1.0))
        self.assertEqual(pixel_metrics(z, o), {"tp": 0, "fp": 0, "fn": 4, "precision": 0.0, "recall": 0.0})


if __name__ == "__main__":
    unittest.main()
