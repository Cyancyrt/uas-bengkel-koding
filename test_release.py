"""Regression: old/missing metadata never affects RF21; wrong model fails closed."""
from pathlib import Path
from tempfile import TemporaryDirectory
import shutil, json
import numpy as np
from rf21_release import load_metadata, load_schema, read_model_bytes, deserialize_verified, MODEL_FILENAME
from model_pipeline import make_input
ROOT=Path(__file__).resolve().parent
meta=load_metadata(); schema=load_schema()
assert meta['feature_count']==len(meta['features'])==len(schema['fields'])==21
baseline=deserialize_verified(read_model_bytes(ROOT))
with TemporaryDirectory() as tmp:
    root=Path(tmp)
    try: read_model_bytes(root)
    except FileNotFoundError: pass
    else: raise AssertionError('Missing model accepted')
    shutil.copyfile(ROOT/MODEL_FILENAME,root/MODEL_FILENAME)
    for stale in (False,True):
        if stale:
            a=root/'artifacts';a.mkdir()
            (a/'metadata.json').write_text(json.dumps({'feature_count':22,'features':['old']}))
            (a/'schema.json').write_text('invalid JSON')
        actual=deserialize_verified(read_model_bytes(root))
        for values in meta['examples'].values():
            frame=make_input(values,meta['features'])
            np.testing.assert_array_equal(actual.predict(frame),baseline.predict(frame))
            np.testing.assert_allclose(actual.predict_proba(frame),baseline.predict_proba(frame),rtol=0,atol=1e-12)
    (root/MODEL_FILENAME).write_bytes(b'old or corrupted model')
    try: read_model_bytes(root)
    except ValueError: pass
    else: raise AssertionError('Wrong model accepted')
print('PASS: missing and stale artifacts ignored; missing/wrong model rejected; predictions identical.')
