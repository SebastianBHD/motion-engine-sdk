"""Reproducible browser encoder golden bytes, using the authoritative export function and production statistics.
Run: python3 research/body-actions/training/browser_input_fixture.py
No models, manifests, checkpoints or held-out test data are changed/used.
"""
import base64
import hashlib
import json
from pathlib import Path
import numpy as np
from onnx_export import standardized_frame_features

ROOT = Path(__file__).resolve().parents[3]
METADATA = ROOT / 'public/models/body-actions-v1/body_action_lstm_v1.metadata.json'
TARGET = ROOT / 'tests/fixtures/body-actions/browser-input.json'
LOGITS_TARGET = ROOT / 'tests/fixtures/body-actions/browser-logits.json'
SHAPES = {'positions': (30, 15, 3), 'mask': (30, 15), 'root': (30, 3), 'rootMask': (30,)}

def statistics():
    meta = json.loads(METADATA.read_text())['inputEncoding']['standardization']
    return {key: np.asarray(meta[field], np.float32) for key, field in
            [('joint_mean', 'jointMean'), ('joint_std', 'jointStd'), ('root_mean', 'rootMean'), ('root_std', 'rootStd')]}

def encode(tensors):
    return standardized_frame_features(tensors['positions'], tensors['mask'], tensors['root'], tensors['rootMask'], statistics())

def pack(array):
    return base64.b64encode(array.astype('<f4').tobytes()).decode()

def generate():
    source = json.loads((ROOT / 'tests/fixtures/body-actions/ntu-parity-windows.json').read_text())
    cases = []
    for case in source['cases']:
        t = {key: np.frombuffer(base64.b64decode(case['expected'][key]), '<f4').reshape(shape) for key, shape in SHAPES.items()}
        cases.append({'name': case['recording'] + '/' + case['label'], 'sourceCase': len(cases),
                      'features': pack(encode(t))})
    for name in ['all-missing', 'mixed-validity-nonzero-masked-coordinates', 'root-missing']:
        t = {'positions': (np.arange(1350, dtype=np.float32).reshape(30, 15, 3) - 611) / np.float32(127),
             'mask': (np.arange(450).reshape(30, 15) % 3 != 0).astype(np.float32),
             'root': (np.arange(90, dtype=np.float32).reshape(30, 3) - 37) / np.float32(61),
             'rootMask': (np.arange(30) % 2).astype(np.float32)}
        if name == 'all-missing':
            t = {k: np.zeros(shape, np.float32) for k, shape in SHAPES.items()}
        if name == 'root-missing':
            t['rootMask'][:] = 0
            t['root'][:] = 0
        cases.append({'name': name, 'tensors': {k: pack(v) for k, v in t.items()}, 'features': pack(encode(t))})
    return {'source': 'onnx_export.standardized_frame_features; production metadata; existing NTU parity windows + synthetic masks',
            'metadataSha256': hashlib.sha256(METADATA.read_bytes()).hexdigest(), 'shape': [1, 30, 64], 'cases': cases}

if __name__ == '__main__':
    TARGET.write_text(json.dumps(generate(), indent=2) + '\n')
    import onnxruntime as ort
    model = ROOT / 'public/models/body-actions-v1/body_action_lstm_v1.onnx'
    session = ort.InferenceSession(str(model), providers=['CPUExecutionProvider'])
    cases = generate()['cases']
    outputs = []
    for i in [0, len(cases) - 3, len(cases) - 2, len(cases) - 1]:
        features = np.frombuffer(base64.b64decode(cases[i]['features']), '<f4').reshape(1, 30, 64)
        outputs.append({'caseIndex': i, 'name': cases[i]['name'], 'logits': session.run(['logits'], {'input': features})[0][0].tolist()})
    LOGITS_TARGET.write_text(json.dumps({'modelSha256': hashlib.sha256(model.read_bytes()).hexdigest(), 'tolerance': 1e-4,
                                        'reference': 'ONNX Runtime CPU, supplied production graph', 'cases': outputs}, indent=2) + '\n')
    print(TARGET)
