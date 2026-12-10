"""Adapter input: schema always comes from the same verified release as the model."""
from rf21_release import load_schema
from inference import make_frame

def make_input(values, features):
    schema = load_schema()
    if list(features) != [f['name'] for f in schema['fields']]:
        raise ValueError('Urutan fitur UI tidak sesuai skema RF21.')
    return make_frame(values, schema)
