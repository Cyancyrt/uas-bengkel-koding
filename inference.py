import numpy as np
import pandas as pd

def make_frame(values,schema):
    if set(values)!={f['name'] for f in schema['fields']}: raise ValueError('Input tidak sesuai skema')
    frame=pd.DataFrame([{c:values.get(c,np.nan) for c in schema['raw_columns']}])
    for c in frame:
        frame[c]=pd.to_numeric(frame[c],errors='raise').astype(float) if c in schema['numeric'] else frame[c].astype(object)
    return frame

def predict_row(values,model,schema):
    return int(model.predict(make_frame(values,schema))[0])
