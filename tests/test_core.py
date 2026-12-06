import unittest

import numpy as np

from app_pages.common import CLASS_NAMES_EN, MODEL_PATHS, example_path
from core import predict


@unittest.skipUnless(
    all(path.is_file() for path in MODEL_PATHS.values()),
    "Both saved model files are required for inference tests.",
)
class ModelInferenceTests(unittest.TestCase):
    def test_models_predict_and_create_gradcam_for_every_example(self):
        for model_name in MODEL_PATHS:
            for class_name in CLASS_NAMES_EN:
                with self.subTest(model=model_name, class_name=class_name):
                    image_path = example_path(class_name)
                    self.assertIsNotNone(image_path)
                    result = predict(model_name, image_path.read_bytes())

                    self.assertEqual(result["probabilities"].shape, (9,))
                    self.assertIn(result["top1"], CLASS_NAMES_EN)
                    self.assertAlmostEqual(
                        float(result["probabilities"].sum()),
                        1.0,
                        delta=1e-4,
                    )
                    self.assertGreaterEqual(float(result["cam"].min()), 0.0)
                    self.assertLessEqual(float(result["cam"].max()), 1.0)
                    self.assertEqual(result["overlay"].shape, (224, 224, 3))
                    self.assertEqual(len(result["top3"]), 3)
                    self.assertTrue(result["group"])
                    self.assertTrue(np.isfinite(result["ms"]))
                    print(
                        f"{model_name} | {class_name} -> {result['top1']} "
                        f"({result['confidence']:.4f}) | {result['ms']:.2f} ms"
                    )


if __name__ == "__main__":
    unittest.main()
