"""Offline smoke test: pipeline release, schema and prediction consistency."""
from pathlib import Path
import numpy as np
import pandas as pd
from predict_service import load_release, prepare_frame, predict

ROOT=Path(__file__).resolve().parent
model,schema=load_release(ROOT)
fields=[f['name'] for f in schema['fields']]
assert len(fields)==21 and len(set(fields))==21
assert 'lama_pengalaman_thn' not in fields
assert 'estimasi_gaji_bulanan_juta' in fields
assert set(fields).issubset(schema['raw_columns'])
assert schema['test']['confusion_matrix']==[[1309,130],[213,264]]
assert abs(schema['test']['precision']-.6700507614213198)<1e-12
empty={field:np.nan for field in fields}
filled={field:(f['options'][0] if f['kind']=='category' and f['options'] else np.nan) for field,f in [(f['name'],f) for f in schema['fields']]}
for rows in [[empty],[filled],[empty,filled]]:
    frame=prepare_frame(pd.DataFrame(rows),schema,strict=True)
    labels,scores=predict(model,schema,frame)
    assert len(labels)==len(rows) and len(scores)==len(rows)
    assert set(np.unique(labels)).issubset({0,1})
    assert np.isfinite(scores).all()
    assert np.array_equal(labels,(scores >= schema['threshold']).astype(int))
    assert np.allclose(scores,model.predict_proba(frame)[:,1])
try:
    prepare_frame(pd.DataFrame([{'kode_kota':'K1'}]),schema,strict=True)
    raise AssertionError('Missing columns should fail')
except ValueError:
    pass
bad=pd.DataFrame([filled]);bad['jam_pelatihan']='bukan angka'
try:
    prepare_frame(bad,schema,strict=True)
    raise AssertionError('Invalid numeric values should fail')
except ValueError:
    pass
print('PASS: Decision Tree release; 21 fitur; output single/batch; threshold; missing/numeric validation; testing metrics.')
