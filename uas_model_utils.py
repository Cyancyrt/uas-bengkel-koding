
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
    return ['jam_pelatihan'] if 'jam_pelatihan' in frame else []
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



def select_features(frame, drop_raw=()):
    drop=list(drop_raw)
    if 'lama_pengalaman_thn' in drop:
        drop += ['pengalaman_kurang_1','pengalaman_lebih_20']
    if 'tanggal_daftar' in drop:
        drop += ['tahun_daftar','bulan_daftar']
    return frame.drop(columns=drop,errors='ignore')

def build_pipeline(est, drop_raw=(), random_state=42):
    return Pipeline([('clean',FunctionTransformer(clean_features,validate=False)),
        ('select',FunctionTransformer(select_features,validate=False,kw_args={'drop_raw':tuple(drop_raw)})),
        ('preprocess',clone(preprocessor)),
        ('model',BalancedClassifier(clone(est),random_state=random_state))])


from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTENC

class MixedForSMOTE(TransformerMixin, BaseEstimator):
    """Fold-local imputation/scaling; categorical and indicator columns stay categorical."""
    def fit(self, X, y=None):
        self.num_ = [c for c in X.select_dtypes(include='number') if c not in ['tahun_daftar','bulan_daftar','pengalaman_kurang_1','pengalaman_lebih_20']]
        self.cat_ = [c for c in X if c not in self.num_]
        self.hours_upper_ = X['jam_pelatihan'].quantile(.99) if 'jam_pelatihan' in X else None
        a = self._numeric(X)
        self.imputer_ = SimpleImputer(strategy='median',keep_empty_features=True).fit(a)
        self.scaler_ = StandardScaler().fit(self.imputer_.transform(a))
        self.flags_ = [c for c in self.num_ if X[c].isna().any()]
        return self
    def _numeric(self,X):
        a=X[self.num_].copy()
        if self.hours_upper_ is not None and 'jam_pelatihan' in a:
            a['jam_pelatihan']=a['jam_pelatihan'].clip(upper=self.hours_upper_)
        return a
    def transform(self,X):
        check_is_fitted(self,'scaler_')
        a=pd.DataFrame(self.scaler_.transform(self.imputer_.transform(self._numeric(X))),columns=self.num_,index=X.index)
        for c in self.cat_:
            a[c]=X[c].astype('string').fillna('__MISSING__').astype('category')
        for c in self.flags_:
            a['missing__'+c]=X[c].isna().map({True:'yes',False:'no'}).astype('category')
        return a

from imblearn.under_sampling import RandomUnderSampler
from imblearn.over_sampling import RandomOverSampler

class HybridSampler(BaseEstimator):
    """RUS caps majority; oversampling equalizes classes. Fit only, never transform/predict."""
    def __init__(self, majority_cap=6500, method='smotenc', k_neighbors=5, random_state=42):
        self.majority_cap=majority_cap
        self.method=method
        self.k_neighbors=k_neighbors
        self.random_state=random_state
    @staticmethod
    def counts(y):
        return {int(k):int(v) for k,v in zip(*np.unique(y,return_counts=True))}
    def fit_resample(self,X,y):
        self.before_counts_=self.counts(y)
        if len(self.before_counts_)!=2:raise ValueError('Target harus biner dan kedua kelas tersedia')
        major=max(self.before_counts_,key=self.before_counts_.get)
        minor=next(k for k in self.before_counts_ if k!=major)
        n_major,n_minor=self.before_counts_[major],self.before_counts_[minor]
        if self.majority_cap is not None and (not isinstance(self.majority_cap,(int,np.integer)) or self.majority_cap<=0):raise ValueError('Cap harus integer positif atau None')
        self.effective_cap_=n_major if self.majority_cap is None else min(n_major,max(n_minor,int(self.majority_cap)))
        if self.effective_cap_<n_major:
            self.under_=RandomUnderSampler(sampling_strategy={major:self.effective_cap_},random_state=self.random_state)
            X,y=self.under_.fit_resample(X,y)
        else:self.under_=None
        self.after_under_counts_=self.counts(y)
        self.removed_=n_major-self.effective_cap_
        self.added_=self.effective_cap_-n_minor
        self.effective_k_=None
        if self.method not in ('smotenc','ros'):raise ValueError('method harus smotenc atau ros')
        if self.added_:
            if self.method=='smotenc':
                if n_minor<2:raise ValueError('SMOTENC memerlukan minimal 2 sampel minoritas')
                self.effective_k_=min(int(self.k_neighbors),n_minor-1)
                self.over_=SMOTENC(categorical_features='auto',sampling_strategy={minor:self.effective_cap_},k_neighbors=self.effective_k_,random_state=self.random_state)
            else:self.over_=RandomOverSampler(sampling_strategy={minor:self.effective_cap_},random_state=self.random_state)
            X,y=self.over_.fit_resample(X,y)
        else:self.over_=None
        self.resampled_counts_=self.counts(y)
        assert self.after_under_counts_[minor]==n_minor
        assert self.resampled_counts_[major]==self.resampled_counts_[minor]==self.effective_cap_
        assert len(X)==len(y)==2*self.effective_cap_
        return X,y

def build_smote_pipeline(est,drop_raw=(),random_state=42,memory=None):
    encoder=ColumnTransformer([
        ('num','passthrough',all_numeric),
        ('cat',OneHotEncoder(handle_unknown='infrequent_if_exist',min_frequency=20,sparse_output=False),categorical_columns)
    ])
    return ImbPipeline([('clean',FunctionTransformer(clean_features,validate=False)),
        ('select',FunctionTransformer(select_features,validate=False,kw_args={'drop_raw':tuple(drop_raw)})),
        ('mixed',MixedForSMOTE()),
        ('sampler',HybridSampler(random_state=random_state)),
        ('encode',encoder),('model',BalancedClassifier(clone(est),random_state=random_state,ratio=None))],memory=memory)

