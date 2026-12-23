"""Production inference utilities. Never fit the estimator or resample during inference.

Only the 13 selected raw features are accepted for user input.
The saved model itself expects the full 26-column raw frame; excluded columns
are restored as missing values, then dropped by the unchanged fitted pipeline.
"""
from __future__ import annotations

import json
from datetime import date,datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from ui_schema import canonical, category_options, input_field_names, check_groups, PLACEHOLDERS

ROOT = Path(__file__).resolve().parent


def load_release(root=ROOT):
    root=Path(root)
    schema=json.loads((root/'schema.json').read_text(encoding='utf-8'))
    model=joblib.load(root/'model.joblib')
    check_groups(schema)
    features=input_field_names(schema)
    if len(features)!=13 or len(set(features))!=13:
        raise ValueError('Jumlah fitur form tidak sesuai dengan 13 fitur formulir.')
    if schema['model']!='Decision Tree' or abs(float(schema['threshold'])-0.734375)>1e-8:
        raise ValueError('Metadata model final tidak sesuai notebook presentasi.')
    if schema['raw_columns'] is None or len(schema['raw_columns'])!=26:
        raise ValueError('Skema raw model bukan 26 kolom sesuai notebook.')
    if not set(features).issubset(set(schema['raw_columns'])):
        raise ValueError('Fitur form bukan subset fitur raw model.')
    if list(model.classes_)!=[0,1]:
        raise ValueError('Urutan kelas model tidak sesuai target UAS.')
    expected_steps=['clean','select','mixed','sampler','encode','model']
    if list(model.named_steps)!=expected_steps:
        raise ValueError('Pipeline tidak sesuai struktur model final.')
    if model.named_steps['sampler'].method!='smotenc' or model.named_steps['sampler'].majority_cap!=8000:
        raise ValueError('Konfigurasi balancing bukan RUS 8.000 + SMOTENC.')
    return model,schema


def _first_bad(series):
    return int(np.flatnonzero(series.to_numpy(dtype=bool))[0])+1


def prepare_frame(raw, schema, strict=True):
    """Validate, normalize, and reindex feature data without modifying training pipeline."""
    if not isinstance(raw,pd.DataFrame): raw=pd.DataFrame(raw)
    if raw.empty: raise ValueError('Tidak ada data untuk diprediksi.')
    features=input_field_names(schema)
    missing=[name for name in features if name not in raw.columns]
    if strict and missing:
        raise ValueError('Kolom fitur belum lengkap: '+', '.join(missing))
    df=raw.reindex(columns=features).copy()
    kinds={f['name']:f['kind'] for f in schema['fields']}
    for name in features:
        kind=kinds[name]
        if kind=='number':
            source=df[name].astype('string').str.strip()
            source=source.mask(source.str.lower().isin(PLACEHOLDERS))
            numeric=pd.to_numeric(source.str.replace(',','.',regex=False),errors='coerce')
            bad=source.notna() & numeric.isna()
            if bad.any():
                raise ValueError(f'Kolom {name}: angka tidak valid pada baris {_first_bad(bad)}.')
            finite=np.isfinite(numeric.dropna().to_numpy(dtype=float))
            if not finite.all():
                raise ValueError(f'Kolom {name}: nilai tak hingga tidak diperbolehkan.')
            limits={
                'indeks_pembangunan_kota':(0,1),
                'skor_tes_awal':(0,100),
                'skor_kepuasan_kerja':(0,100),
                'jam_pelatihan':(0,None),
                'jumlah_modul_selesai':(0,None),
                'jarak_rumah_ke_kantor_km':(0,None),
                'estimasi_gaji_bulanan_juta':(0,None),
            }
            if name in limits:
                lo,hi=limits[name]
                invalid=numeric.notna() & ((numeric<lo) | ((numeric>hi) if hi is not None else False))
                if invalid.any():
                    raise ValueError(f'Kolom {name}: nilai di luar batas pada baris {_first_bad(invalid)}.')
            df[name]=numeric.astype(float)
        elif kind=='date':
            cleaned=df[name].map(lambda x: x.strftime('%m/%d/%Y') if isinstance(x,(date,datetime)) else (canonical(x) if pd.notna(x) else None))
            parsed=pd.to_datetime(cleaned,format='%m/%d/%Y',errors='coerce')
            bad=cleaned.notna() & parsed.isna()
            if bad.any():
                raise ValueError(f'Kolom {name}: tanggal harus dalam format MM/DD/YYYY (baris {_first_bad(bad)}).')
            df[name]=parsed.dt.strftime('%m/%d/%Y').where(parsed.notna(),np.nan)
        else:
            vals=df[name].map(lambda x: canonical(x,name) if pd.notna(x) else None)
            allowed=set(category_options(name,schema))
            invalid=vals.notna() & ~vals.isin(allowed)
            if invalid.any():
                row=_first_bad(invalid)
                raise ValueError(f'Kolom {name}: kategori tidak dikenal pada baris {row}: {vals.iloc[row-1]!r}. Gunakan opsi di template/form.')
            df[name]=vals.where(vals.notna(),np.nan)
    # The original fitted pipeline is unmodified; 5 excluded and 8 hidden features are NA.
    result=df.reindex(columns=schema['raw_columns']).copy()
    for name in schema['numeric']:
        result[name]=pd.to_numeric(result[name],errors='coerce').astype(float)
    return result


def predict(model,schema,frame):
    scores=np.asarray(model.predict_proba(frame),dtype=float)
    if scores.ndim!=2 or scores.shape[1]!=2:raise ValueError('Bentuk skor model tidak valid.')
    scores=scores[:,list(model.classes_).index(1)]
    if not np.isfinite(scores).all():raise ValueError('Model menghasilkan skor tidak valid.')
    result=(scores>=float(schema['threshold'])).astype(int)
    return result,scores


def predict_records(model,schema,data,strict=True):
    return predict(model,schema,prepare_frame(data,schema,strict=strict))


def grouped_feature_importance(model,schema):
    """Group one-hot contributions back to original features for display only."""
    names=model.named_steps['encode'].get_feature_names_out()
    weights=model.named_steps['model'].estimator_.feature_importances_
    if len(names)!=len(weights):raise ValueError('Jumlah hasil encoding tidak sesuai feature importance.')
    features=input_field_names(schema)
    aggregates={key:0.0 for key in features}
    aggregates['Fitur turunan / indikator data kosong']=0.0
    for full,weight in zip(names,weights):
        base=full.split('__',1)[-1]
        matched=None
        for field in sorted(features,key=len,reverse=True):
            if base==field or base.startswith(field+'_'):
                matched=field;break
        aggregates[matched or 'Fitur turunan / indikator data kosong']+=float(weight)
    return pd.Series(aggregates,dtype=float).sort_values(ascending=False)
