"""Verify the adapter reproduces exactly the same prediction without schema.json."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import numpy as np
import joblib
import model_pipeline as mp

root = Path(__file__).resolve().parent
meta = json.loads((root / 'artifacts/metadata.json').read_text(encoding='utf-8'))
model = joblib.load(root / 'artifacts/model.joblib')
examples = list(meta['examples'].values())
expected = [mp.make_input(row, meta['features']) for row in examples]
with TemporaryDirectory() as tmp:
    mp.SCHEMA_PATH = Path(tmp) / 'schema.json'
    mp.load_schema.cache_clear()
    for row, baseline in zip(examples, expected):
        actual = mp.make_input(row, meta['features'])
        assert actual.equals(baseline)
        np.testing.assert_allclose(model.predict_proba(actual), model.predict_proba(baseline), rtol=0, atol=1e-12)
        np.testing.assert_array_equal(model.predict(actual), model.predict(baseline))
    mp.SCHEMA_PATH.write_text('{}', encoding='utf-8')
    mp.load_schema.cache_clear()
    try:
        mp.load_schema()
    except (KeyError, ValueError):
        pass
    else:
        raise AssertionError('Invalid schema accepted')
print('PASS: missing schema fallback identical; invalid schema rejected')
