import unittest
from lab.core import run,synthetic_png
from unittest.mock import patch
import base64
class CoreTests(unittest.TestCase):
    def test_fusion(self):
        r=run({"sample":{"image":[.8,.9],"wave":[.4],"note":"pattern-alpha pattern-alpha"}})
        self.assertGreater(r["class1_probability"],.5)
        self.assertEqual(len(r["heldout_accuracy"]),4)
        self.assertEqual(r["test_size"],100)
    def test_missing(self):
        r=run({"sample":{"note":"pattern-beta"}})
        self.assertEqual(r["missing_modalities"],["image","wave"])
        self.assertLess(r["class1_probability"],.5)
    def test_empty(self):
        with self.assertRaises(ValueError):run({"sample":{}})

    def test_vision_adapter(self):
        self.assertEqual(base64.b64decode(synthetic_png([0,.5,1,.5]).split(",")[1])[:8],bytes([137,80,78,71,13,10,26,10]))
        with patch("lab.core.complete",return_value="fixture description") as model:
            r=run({"sample":{"image":[0,.5,1,.5]},"use_local_model":True})
            self.assertEqual(r["unverified_multimodal_model_draft"],"fixture description")
            self.assertTrue(model.call_args.args[1].startswith("data:image/png;base64,"))
