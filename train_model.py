"""Optional verification/reproduction of the exported RF model. Does not overwrite deployment files."""
import argparse
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from model_utils import TARGET, ID, clean_features, build, rf, exp, train_test_split, StratifiedGroupKFold, confusion_matrix
ROOT=Path(__file__).resolve().parent

def verify(csv):
    df=pd.read_csv(csv); df=df.drop_duplicates(subset=[c for c in df if c!=ID],keep='first')
    X=df.drop(columns=TARGET);y=df[TARGET].astype(int)
    groups=pd.util.hash_pandas_object(clean_features(X),index=False)
    if groups.is_unique:
        tr,rest=train_test_split(X.index,test_size=.2,random_state=42,stratify=y)
        va,te=train_test_split(rest,test_size=.5,random_state=42,stratify=y.loc[rest])
    else:
        folds=list(StratifiedGroupKFold(n_splits=10,shuffle=True,random_state=42).split(X,y,groups))
        te=X.index[folds[0][1]];va=X.index[folds[1][1]];tr=X.index[~X.index.isin(te.union(va))]
    from rf21_release import read_model_bytes, deserialize_verified
    exported=deserialize_verified(read_model_bytes(ROOT))
    pred=exported.predict(X.loc[te]); print('Confusion matrix exported:',confusion_matrix(y.loc[te],pred))
    fitted=build(rf(14,5),exp).fit(X.loc[tr],y.loc[tr]); new=fitted.predict(X.loc[te]);print('Confusion matrix reproduced:',confusion_matrix(y.loc[te],new))
    assert np.array_equal(pred,new),'Reproduksi berbeda. Jalankan notebook sumber untuk audit; jangan overwrite model.'
    print('PASS: reproduction matches exported classes. No files overwritten.')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('csv',type=Path);verify(p.parse_args().csv)
