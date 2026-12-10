"""Input adapter for the notebook-exported pipeline. Never retrains at inference."""
import json
from pathlib import Path
from inference import make_frame

SCHEMA = json.loads((Path(__file__).resolve().parent / 'artifacts/schema.json').read_text())

def make_input(values, features):
    if set(features) != {f['name'] for f in SCHEMA['fields']}:
        raise ValueError('Fitur UI tidak sesuai skema model')
    return make_frame(values, SCHEMA)
