"""Single source of truth for model inputs and inference.
No sampler fitting or model training happens at prediction time.
"""
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent


def load_release(root=ROOT):
    root = Path(root)
    schema = json.loads((root / 'schema.json').read_text(encoding='utf-8'))
    # Custom classes are automatically importable through bundled uas_model_utils.py.
    model = joblib.load(root / 'model.joblib')
    expected = [f['name'] for f in schema['fields']]
    if len(expected) != 21 or len(expected) != len(set(expected)):
        raise ValueError('Skema tidak sesuai dengan 21 fitur model UAS.')
    if schema['model'] != 'Decision Tree' or abs(schema['threshold'] - 0.734375) > 1e-9:
        raise ValueError('Metadata bukan rilis Decision Tree final UAS presentasi.')
    if list(model.classes_) != [0, 1]:
        raise ValueError('Label kelas model tidak cocok dengan skema.')
    return model, schema


def prepare_frame(raw, schema, strict=False):
    if not isinstance(raw, pd.DataFrame):
        raw = pd.DataFrame(raw)
    expected = [f['name'] for f in schema['fields']]
    missing = [name for name in expected if name not in raw.columns]
    if strict and missing:
        raise ValueError('Kolom wajib tidak ditemukan: ' + ', '.join(missing))
    if len(raw) == 0:
        raise ValueError('Tidak ada baris data untuk diprediksi.')
    result = raw.reindex(columns=schema['raw_columns']).copy()
    for name in schema['numeric']:
        if name in raw.columns:
            # Detect invalid numeric values rather than silently interpreting them as missing.
            original = raw[name].astype('string').str.strip().str.replace(',', '.', regex=False)
            numerical = pd.to_numeric(original, errors='coerce')
            bad = original.notna() & original.ne('') & numerical.isna()
            if bad.any():
                raise ValueError(f'Kolom {name}: ada nilai yang bukan angka (baris {int(bad[bad].index[0])+1}).')
            if not np.isfinite(numerical.dropna().to_numpy(dtype=float)).all():
                raise ValueError(f'Kolom {name}: nilai tak hingga tidak diperbolehkan.')
            result[name] = numerical.astype('float64')
        else:
            result[name] = np.nan
    return result


def predict(model, schema, frame):
    probabilities = np.asarray(model.predict_proba(frame), dtype=float)
    if probabilities.ndim != 2 or probabilities.shape[1] != 2:
        raise ValueError('Keluaran model tidak sesuai klasifikasi biner.')
    scores = probabilities[:, list(model.classes_).index(1)]
    if not np.isfinite(scores).all():
        raise ValueError('Skor model tidak valid.')
    # Explicit score comparison makes the threshold policy auditable.
    labels = (scores >= float(schema['threshold'])).astype(int)
    return labels, scores


def predict_records(model, schema, data, strict=True):
    frame = prepare_frame(data, schema, strict=strict)
    return predict(model, schema, frame)
