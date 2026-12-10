from pathlib import Path
from time import perf_counter
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import sklearn
from scipy.stats import chi2_contingency
from sklearn.base import BaseEstimator, TransformerMixin, ClassifierMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, OneHotEncoder, StandardScaler, FunctionTransformer
from sklearn.impute import SimpleImputer, MissingIndicator
from sklearn.model_selection import (train_test_split, StratifiedKFold, StratifiedGroupKFold,
                                     GridSearchCV, ParameterGrid, cross_validate)
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
    balanced_accuracy_score, confusion_matrix, classification_report, ConfusionMatrixDisplay,
    make_scorer, roc_auc_score, average_precision_score, RocCurveDisplay, PrecisionRecallDisplay)
from sklearn.inspection import permutation_importance
from sklearn.utils.validation import check_is_fitted
from IPython.display import display


from xgboost import XGBClassifier
RANDOM_STATE=42
N_JOBS=2
TARGET="ingin_pindah_kerja"
ID="id_peserta"
EXPECTED_NUMERIC = ['indeks_pembangunan_kota', 'jam_pelatihan', 'skor_tes_awal',
    'jumlah_modul_selesai', 'skor_kepuasan_kerja', 'persentase_kenaikan_gaji',
    'jarak_rumah_ke_kantor_km', 'estimasi_gaji_bulanan_juta']
EXPECTED_TEXT = [ID, 'kode_kota', 'jenis_kelamin', 'pengalaman_relevan', 'status_kuliah',
    'pendidikan', 'jurusan', 'lama_pengalaman_thn', 'ukuran_perusahaan', 'tipe_perusahaan',
    'jeda_pindah_kerja_thn', 'tanggal_daftar', 'sumber_info', 'sudah_ajukan_resign',
    'kegiatan_ekstrakurikuler', 'akses_lamaran_linkedin', 'kode_departemen_asal', 'sertifikasi_it']

PLACEHOLDER = {'?', '-', 'tidak diisi', '', 'n/a', 'na', 'null', 'nan'}
def normalize_text(series):
    s = series.astype('string').str.strip().str.lower().str.replace(r'\s+', ' ', regex=True)
    return s.mask(s.isin(PLACEHOLDER))



DROP_FEATURES = [ID,'kode_departemen_asal','sudah_ajukan_resign','akses_lamaran_linkedin']
def clean_features(frame):
    # Menolak target sebagai input agar tidak tidak sengaja ikut transformasi.
    if TARGET in frame.columns:
        raise ValueError('Target tidak boleh masuk clean_features.')
    a = frame.copy().drop(columns=DROP_FEATURES, errors='ignore')
    for col in ['lama_pengalaman_thn','estimasi_gaji_bulanan_juta']:
        if col not in a: a[col] = np.nan if col == 'estimasi_gaji_bulanan_juta' else pd.Series(np.nan, index=a.index, dtype=object)
    for col in a.select_dtypes(exclude='number').columns:
        s = normalize_text(a[col])
        a[col] = s.astype(object).where(s.notna(),np.nan)
    a['ukuran_perusahaan'] = a['ukuran_perusahaan'].replace({'oct-49':'10-49'})
    exp = a['lama_pengalaman_thn'].astype('string').str.replace(r'\s*tahun$', '', regex=True).str.strip()
    a['pengalaman_kurang_1'] = exp.eq('<1').fillna(False).astype(float)
    a['pengalaman_lebih_20'] = exp.eq('>20').fillna(False).astype(float)
    a['lama_pengalaman_thn'] = pd.to_numeric(exp.replace({'<1':'0.5','>20':'21'}),errors='coerce').astype(float)
    a['lama_pengalaman_thn'] = a['lama_pengalaman_thn'].where(a['lama_pengalaman_thn']>=0)
    dates = pd.to_datetime(a.pop('tanggal_daftar'),format='%m/%d/%Y',errors='coerce')
    a['tahun_daftar'] = dates.dt.year.astype(float)
    a['bulan_daftar'] = dates.dt.month.astype(float)
    for col in EXPECTED_NUMERIC:
        a[col] = pd.to_numeric(a[col], errors='coerce').replace([np.inf,-np.inf],np.nan)
    for col, lo, hi in [('indeks_pembangunan_kota',0,1),('skor_tes_awal',0,100),('skor_kepuasan_kerja',0,100)]:
        a[col] = a[col].where(a[col].between(lo,hi))
    for col in ['jam_pelatihan','jumlah_modul_selesai','jarak_rumah_ke_kantor_km','estimasi_gaji_bulanan_juta']:
        a[col] = a[col].where(a[col]>=0)
    return a



class UpperQuantileClipper(TransformerMixin,BaseEstimator):
    def __init__(self,quantile=.99):self.quantile=quantile
    def fit(self,X,y=None):
        arr=np.asarray(X,dtype=float)
        self.n_features_in_=arr.shape[1]
        self.upper_=np.array([np.quantile(c[np.isfinite(c)],self.quantile)
                              if self.quantile is not None and np.isfinite(c).any() else np.inf
                              for c in arr.T])
        return self
    def transform(self,X):
        check_is_fitted(self,'upper_')
        return np.minimum(np.asarray(X,dtype=float),self.upper_)
    def get_feature_names_out(self,input_features=None):
        return np.asarray(input_features if input_features is not None else
                         [f'x{i}' for i in range(self.n_features_in_)],dtype=object)

def hours_columns(frame):
    return ['jam_pelatihan'] if 'jam_pelatihan' in frame.columns else []

def other_numeric(frame):
    return [c for c in frame.select_dtypes(include='number') if c!='jam_pelatihan']
def categorical_columns(frame):
    return frame.select_dtypes(exclude='number').columns.tolist()
def all_numeric(frame):
    return frame.select_dtypes(include='number').columns.tolist()

preprocessor=ColumnTransformer([
    ('hours',Pipeline([('clip',UpperQuantileClipper()),
        ('impute',SimpleImputer(strategy='median',keep_empty_features=True)),('scale',StandardScaler())]),hours_columns),
    ('numeric',Pipeline([('impute',SimpleImputer(strategy='median',keep_empty_features=True)),
        ('scale',StandardScaler())]),other_numeric),
    ('missing_flags',MissingIndicator(features='missing-only',error_on_new=False),all_numeric),
    ('categorical',Pipeline([('impute',SimpleImputer(strategy='constant',fill_value='__MISSING__',keep_empty_features=True)),
        ('encode',OneHotEncoder(handle_unknown='infrequent_if_exist',min_frequency=20,sparse_output=False))]),categorical_columns)
],remainder='drop')


from sklearn.utils.metaestimators import available_if
def can_predict_proba(wrapper):
    return hasattr(getattr(wrapper,'estimator_',wrapper.estimator),'predict_proba')

class BalancedClassifier(ClassifierMixin,BaseEstimator):
    def __init__(self,estimator,random_state=42,ratio=1.0,threshold=None):
        self.estimator=estimator
        self.random_state=random_state
        self.ratio=ratio
        self.threshold=threshold
    def fit(self,X,y):
        X,y=np.asarray(X),np.asarray(y)
        rng=np.random.default_rng(self.random_state)
        labels,counts=np.unique(y,return_counts=True)
        if self.ratio is not None and not 0<self.ratio<=1:
            raise ValueError('ratio harus (0,1] atau None')
        target_count=int(np.ceil(counts.max()*self.ratio)) if self.ratio is not None else 0
        indices=[]
        for label in labels:
            idx=np.flatnonzero(y==label)
            extra=rng.choice(idx,size=max(0,target_count-len(idx)),replace=True)
            indices.append(np.concatenate([idx,extra]))
        indices=rng.permutation(np.concatenate(indices))
        self.estimator_=clone(self.estimator).fit(X[indices],y[indices])
        self.classes_=self.estimator_.classes_
        self.resampled_counts_={int(k):int(v) for k,v in zip(*np.unique(y[indices],return_counts=True))}
        self.n_features_in_=X.shape[1]
        return self
    def predict(self,X):
        check_is_fitted(self,'estimator_')
        if self.threshold is not None and hasattr(self.estimator_, 'predict_proba'):
            return (self.predict_proba(X)[:,list(self.classes_).index(1)] >= self.threshold).astype(int)
        return self.estimator_.predict(X)
    @available_if(can_predict_proba)
    def predict_proba(self,X):
        check_is_fitted(self,'estimator_')
        return self.estimator_.predict_proba(X)

def safe_pipeline(est):
    return Pipeline([('clean',FunctionTransformer(clean_features,validate=False)),
                     ('preprocess',clone(preprocessor)),
                     ('model',BalancedClassifier(clone(est),random_state=RANDOM_STATE))])


class DropCleanColumns(TransformerMixin,BaseEstimator):
    def __init__(self,columns=()): self.columns=columns
    def fit(self,X,y=None): return self
    def transform(self,X): return X.drop(columns=list(self.columns),errors='raise')
def build(est,drop=()):
    return Pipeline([('clean',FunctionTransformer(clean_features,validate=False)),('drop',DropCleanColumns(drop)),('preprocess',clone(preprocessor)),('model',BalancedClassifier(clone(est),random_state=RANDOM_STATE,ratio=1.0))])
exp=('lama_pengalaman_thn','pengalaman_kurang_1','pengalaman_lebih_20')
salary=('estimasi_gaji_bulanan_juta',)
low=('sertifikasi_it','sumber_info','kegiatan_ekstrakurikuler','tahun_daftar','bulan_daftar')
feature_sets={'lengkap':(), 'tanpa_gaji':salary, 'tanpa_pengalaman':exp, 'tanpa_keduanya':salary+exp, 'tanpa_gaji_dan_fitur_lemah':salary+low, 'tanpa_pengalaman_dan_fitur_lemah':exp+low}
def dt(depth,leaf): return DecisionTreeClassifier(max_depth=depth,min_samples_leaf=leaf,random_state=RANDOM_STATE)
def rf(depth,leaf): return RandomForestClassifier(n_estimators=100,max_depth=depth,min_samples_leaf=leaf,max_features='sqrt',random_state=RANDOM_STATE,n_jobs=N_JOBS)
def vote(depth,leaf,k,smooth): return VotingClassifier(estimators=[('dt',dt(depth,leaf)),('knn',KNeighborsClassifier(n_neighbors=k,n_jobs=N_JOBS)),('gnb',GaussianNB(var_smoothing=smooth))],voting='soft')
def xgb(alpha,lam): return XGBClassifier(n_estimators=200,max_depth=5,learning_rate=.05,subsample=.8,colsample_bytree=.8,min_child_weight=3,reg_alpha=alpha,reg_lambda=lam,objective='binary:logistic',eval_metric='logloss',tree_method='hist',random_state=RANDOM_STATE,n_jobs=N_JOBS)
models={
 'Decision Tree':{'minimal':dt(None,1),'sedang':dt(10,5),'kuat':dt(6,15)},
 'Random Forest':{'minimal':rf(None,1),'sedang':rf(14,5),'kuat':rf(8,15)},
 'Voting Classifier':{'minimal':vote(None,1,5,1e-9),'sedang':vote(12,5,15,1e-6),'kuat':vote(6,15,31,1e-4)},
 'XGBoost':{'minimal':xgb(0,0),'sedang':xgb(.1,1),'kuat':xgb(1,10)}}
