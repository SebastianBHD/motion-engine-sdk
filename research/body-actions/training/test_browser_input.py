"""Pins browser fixture bytes to Python exporter AND notebook training operations, with real statistics."""
import base64
import json
import unittest
import numpy as np
import torch
import browser_input_fixture as fx
from test_onnx_export import NB

class BrowserInputParity(unittest.TestCase):
    def test_committed_fixture_matches_exporter(self):
        self.assertEqual(json.loads(fx.TARGET.read_text()), fx.generate())

    def test_production_statistics_match_notebook_bit_for_bit(self):
        fixture = fx.generate()
        source = json.loads((fx.ROOT / 'tests/fixtures/body-actions/ntu-parity-windows.json').read_text())
        stats = {k: torch.from_numpy(v) for k, v in fx.statistics().items()}
        for case in fixture['cases']:
            tensors = case.get('tensors') or source['cases'][case['sourceCase']]['expected']
            t = {k: torch.from_numpy(np.frombuffer(base64.b64decode(tensors[k]), '<f4').copy().reshape(shape)).unsqueeze(0)
                 for k, shape in fx.SHAPES.items()}
            actual = NB['build_frame_features'](t['positions'], t['mask'], t['root'], t['rootMask'], True, stats)[0].numpy()
            self.assertEqual(actual.tobytes(), base64.b64decode(case['features']), case['name'])

if __name__ == '__main__':
    unittest.main()
