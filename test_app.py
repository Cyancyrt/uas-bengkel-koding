"""Run backend checks; add --ui to run Streamlit AppTest after installing requirements."""
from pathlib import Path
import argparse, ast, json, hashlib
import joblib
import numpy as np
import pandas as pd
from model_pipeline import make_input
from rf21_release import load_metadata, read_model_bytes, deserialize_verified, read_result, MODEL_FILENAME
ROOT=Path(__file__).resolve().parent
meta=load_metadata()
model=deserialize_verified(read_model_bytes(ROOT))
features=meta['features']
def backend():
    assert meta['feature_count']==len(features)==21
    assert 'lama_pengalaman_thn' not in features and 'estimasi_gaji_bulanan_juta' in features
    assert hashlib.sha256((ROOT/MODEL_FILENAME).read_bytes()).hexdigest()==meta['model_sha256']
    assert [meta[k] for k in ['train_rows','validation_rows','test_rows']]==[15326,1916,1916]
    assert tuple(meta['metrics'][k] for k in ['tn','fp','fn','tp'])==(1190,249,124,353)
    source=ast.parse((ROOT/'app.py').read_text())
    stages=next(ast.literal_eval(n.value) for n in source.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='STAGES' for t in n.targets))
    assert sorted(k for _,_,items in stages for k in items)==sorted(features)
    for name,label in [('Karier stabil',0),('Eksplorasi karier',1)]:
        frame=make_input(meta['examples'][name],features)
        score=model.predict_proba(frame)[0,1]
        assert np.isfinite(score) and int(model.predict(frame)[0])==label
        print(name,label,score)
    profile={k:None for k in features}; profile['kode_kota']='k103'
    assert np.isfinite(model.predict_proba(make_input(profile,features))).all()
    profile['kode_kota']='kode_baru'; assert np.isfinite(model.predict_proba(make_input(profile,features))).all()
    table=read_result('comparison.csv'); assert len(table)==10
    row=table[(table.Model=='Random Forest')&(table.Skenario=='Tuning')].iloc[0]
    assert np.isclose(row['F1-score'],meta['metrics']['f1'])
    print('PASS: backend, schema, two classes, missing, unknown category, metrics, syntax.')
def ui():
    from streamlit.testing.v1 import AppTest
    at=AppTest.from_file(str(ROOT/'app.py'),default_timeout=60).run()
    assert not at.exception,at.exception
    for name,label in [('Karier stabil',0),('Eksplorasi karier',1)]:
        at.button(key='example_'+name).click().run()
        assert not at.exception,at.exception
        assert at.session_state['prediction']['label']==label
        expected=model.predict_proba(make_input(meta['examples'][name],features))[0,1]
        assert np.isclose(at.session_state['prediction']['score'],expected)
        next(b for b in at.button if b.label=='Prediksi peserta baru').click().run()
        assert not at.exception,at.exception
    # Manually fill one field and navigate through all three stages.
    at.selectbox(key='field_kode_kota').select(meta['defaults']['kode_kota'])
    for label in ['Lanjutkan','Lanjutkan','Lihat hasil prediksi']:
        next(b for b in at.button if b.label==label).click().run()
        assert not at.exception,at.exception
    assert at.session_state['prediction']['missing']==20
    print('PASS: Streamlit wizard and example profiles.')
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--ui',action='store_true');args=parser.parse_args();backend()
    if args.ui: ui()
