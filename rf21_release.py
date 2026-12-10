"""Immutable release data copied from the verified notebook export. Do not mix releases."""
from copy import deepcopy
from pathlib import Path
from io import BytesIO, StringIO
import hashlib
import joblib
import pandas as pd

RELEASE = 'RF21-20261210-r3'
MODEL_FILENAME = 'careersignal_rf21.joblib'
MODEL_SHA256 = '9ebb5be5821552265ae3048414020d11719d2ad8c1b2dedd27939988617bc8f6'
_METADATA = {'model': 'Random Forest',
 'threshold': 0.5,
 'source_notebook': 'UAS_Seleksi_Terarah_Colab.ipynb',
 'train_rows': 15326,
 'validation_rows': 1916,
 'test_rows': 1916,
 'raw_rows': 25000,
 'unique_rows': 19158,
 'feature_count': 21,
 'features': ['kode_kota',
              'indeks_pembangunan_kota',
              'jenis_kelamin',
              'pengalaman_relevan',
              'status_kuliah',
              'pendidikan',
              'jurusan',
              'ukuran_perusahaan',
              'tipe_perusahaan',
              'jeda_pindah_kerja_thn',
              'jam_pelatihan',
              'tanggal_daftar',
              'sumber_info',
              'skor_tes_awal',
              'jumlah_modul_selesai',
              'skor_kepuasan_kerja',
              'persentase_kenaikan_gaji',
              'jarak_rumah_ke_kantor_km',
              'kegiatan_ekstrakurikuler',
              'estimasi_gaji_bulanan_juta',
              'sertifikasi_it'],
 'numeric': ['indeks_pembangunan_kota',
             'jam_pelatihan',
             'skor_tes_awal',
             'jumlah_modul_selesai',
             'skor_kepuasan_kerja',
             'persentase_kenaikan_gaji',
             'jarak_rumah_ke_kantor_km',
             'estimasi_gaji_bulanan_juta'],
 'options': {'kode_kota': ['k103',
                           'k21',
                           'k16',
                           'k114',
                           'k160',
                           'k136',
                           'k67',
                           'k75',
                           'k104',
                           'k102',
                           'k73',
                           'k100',
                           'k71',
                           'k11',
                           'k90',
                           'k61',
                           'k28',
                           'k23',
                           'k65',
                           'k36',
                           'k173',
                           'k83',
                           'k50',
                           'k116',
                           'k162',
                           'k46',
                           'k64',
                           'k138',
                           'k45',
                           'k19',
                           'k57',
                           'k97',
                           'k74',
                           'k41',
                           'k149',
                           'k159',
                           'k99',
                           'k128',
                           'k10',
                           'k123',
                           'k101',
                           'k98',
                           'k165',
                           'k40',
                           'k105',
                           'k150',
                           'k89',
                           'k145',
                           'k24',
                           'k13',
                           'k115',
                           'k142',
                           'k158',
                           'k152',
                           'k27',
                           'k143',
                           'k91',
                           'k134',
                           'k76',
                           'k70',
                           'k77',
                           'k20',
                           'k78',
                           'k144',
                           'k141',
                           'k126',
                           'k14',
                           'k7',
                           'k1',
                           'k118',
                           'k84',
                           'k176',
                           'k94',
                           'k30',
                           'k53',
                           'k93',
                           'k26',
                           'k72',
                           'k157',
                           'k44',
                           'k69',
                           'k9',
                           'k117',
                           'k12',
                           'k55',
                           'k175',
                           'k33',
                           'k155',
                           'k43',
                           'k42',
                           'k39',
                           'k37',
                           'k54',
                           'k80',
                           'k48',
                           'k133',
                           'k167',
                           'k59',
                           'k106',
                           'k2',
                           'k109',
                           'k180',
                           'k131',
                           'k127',
                           'k146',
                           'k81',
                           'k107',
                           'k120',
                           'k79',
                           'k179',
                           'k139',
                           'k82',
                           'k62',
                           'k121',
                           'k18',
                           'k31',
                           'k129',
                           'k166',
                           'k111',
                           'k8',
                           'k171',
                           'k25',
                           'k140'],
             'jenis_kelamin': ['laki-laki', 'perempuan', 'lainnya'],
             'pengalaman_relevan': ['ada', 'tidak ada'],
             'status_kuliah': ['tidak kuliah', 'kuliah penuh waktu', 'kuliah paruh waktu'],
             'pendidikan': ['s1', 's2', 'sma', 's3', 'sd'],
             'jurusan': ['stem', 'humaniora', 'lainnya', 'bisnis', 'seni', 'tanpa jurusan'],
             'ukuran_perusahaan': ['50-99',
                                   '100-500',
                                   '10000+',
                                   '10-49',
                                   '1000-4999',
                                   '<10',
                                   '500-999',
                                   '5000-9999'],
             'tipe_perusahaan': ['swasta (pt)',
                                 'startup berpendanaan',
                                 'sektor publik',
                                 'startup tahap awal',
                                 'lsm',
                                 'lainnya'],
             'jeda_pindah_kerja_thn': ['1', '>4', '2', 'belum pernah', '3', '4'],
             'sumber_info': ['linkedin', 'instagram', 'teman', 'website kampus', 'iklan'],
             'kegiatan_ekstrakurikuler': ['seni', 'relawan', 'olahraga', 'tidak ada'],
             'sertifikasi_it': ['tidak ada',
                                'data science bootcamp',
                                'cloud etl associate',
                                'experiment design pro',
                                'sql performance speci',
                                'big data architect li',
                                'data ethics officer',
                                'applied statistics pr',
                                'nlp engineer basic',
                                'deep learning practit',
                                'time series specialis',
                                'ml ops foundations',
                                'automl practitioner',
                                'certified data wrangl',
                                'computer vision start',
                                'graph analytics cert',
                                'streaming data engine',
                                'analytics translator',
                                'python automation cer',
                                'bi dashboard master',
                                'data governance basic',
                                'feature store admin']},
 'defaults': {'kode_kota': 'k103',
              'indeks_pembangunan_kota': 0.903,
              'jenis_kelamin': 'laki-laki',
              'pengalaman_relevan': 'ada',
              'status_kuliah': 'tidak kuliah',
              'pendidikan': 's1',
              'jurusan': 'stem',
              'ukuran_perusahaan': '50-99',
              'tipe_perusahaan': 'swasta (pt)',
              'jeda_pindah_kerja_thn': '1',
              'jam_pelatihan': 47.0,
              'tanggal_daftar': '12/14/2023',
              'sumber_info': 'linkedin',
              'skor_tes_awal': 62.1,
              'jumlah_modul_selesai': 6.0,
              'skor_kepuasan_kerja': 69.3,
              'persentase_kenaikan_gaji': 11.41,
              'jarak_rumah_ke_kantor_km': 30.0,
              'kegiatan_ekstrakurikuler': 'seni',
              'estimasi_gaji_bulanan_juta': 17.895,
              'sertifikasi_it': 'tidak ada'},
 'examples': {'Umum': {'kode_kota': 'k103',
                       'indeks_pembangunan_kota': 0.903,
                       'jenis_kelamin': 'laki-laki',
                       'pengalaman_relevan': 'ada',
                       'status_kuliah': 'tidak kuliah',
                       'pendidikan': 's1',
                       'jurusan': 'stem',
                       'ukuran_perusahaan': '50-99',
                       'tipe_perusahaan': 'swasta (pt)',
                       'jeda_pindah_kerja_thn': '1',
                       'jam_pelatihan': 47.0,
                       'tanggal_daftar': '12/14/2023',
                       'sumber_info': 'linkedin',
                       'skor_tes_awal': 62.1,
                       'jumlah_modul_selesai': 6.0,
                       'skor_kepuasan_kerja': 69.3,
                       'persentase_kenaikan_gaji': 11.41,
                       'jarak_rumah_ke_kantor_km': 30.0,
                       'kegiatan_ekstrakurikuler': 'seni',
                       'estimasi_gaji_bulanan_juta': 17.895,
                       'sertifikasi_it': 'tidak ada'},
              'Karier stabil': {'kode_kota': 'k103',
                                'indeks_pembangunan_kota': 0.92,
                                'jenis_kelamin': 'laki-laki',
                                'pengalaman_relevan': 'ada',
                                'status_kuliah': 'tidak kuliah',
                                'pendidikan': 's1',
                                'jurusan': 'stem',
                                'ukuran_perusahaan': '1000-4999',
                                'tipe_perusahaan': 'swasta (pt)',
                                'jeda_pindah_kerja_thn': '1',
                                'jam_pelatihan': 47.0,
                                'tanggal_daftar': '12/14/2023',
                                'sumber_info': 'linkedin',
                                'skor_tes_awal': 62.1,
                                'jumlah_modul_selesai': 6.0,
                                'skor_kepuasan_kerja': 88.0,
                                'persentase_kenaikan_gaji': 17.0,
                                'jarak_rumah_ke_kantor_km': 30.0,
                                'kegiatan_ekstrakurikuler': 'seni',
                                'estimasi_gaji_bulanan_juta': 17.895,
                                'sertifikasi_it': 'tidak ada'},
              'Eksplorasi karier': {'kode_kota': 'k103',
                                    'indeks_pembangunan_kota': 0.58,
                                    'jenis_kelamin': 'laki-laki',
                                    'pengalaman_relevan': 'tidak ada',
                                    'status_kuliah': 'kuliah penuh waktu',
                                    'pendidikan': 's1',
                                    'jurusan': 'stem',
                                    'ukuran_perusahaan': None,
                                    'tipe_perusahaan': None,
                                    'jeda_pindah_kerja_thn': '1',
                                    'jam_pelatihan': 47.0,
                                    'tanggal_daftar': '12/14/2023',
                                    'sumber_info': 'linkedin',
                                    'skor_tes_awal': 62.1,
                                    'jumlah_modul_selesai': 6.0,
                                    'skor_kepuasan_kerja': 36.0,
                                    'persentase_kenaikan_gaji': 1.0,
                                    'jarak_rumah_ke_kantor_km': 30.0,
                                    'kegiatan_ekstrakurikuler': 'seni',
                                    'estimasi_gaji_bulanan_juta': 17.895,
                                    'sertifikasi_it': 'tidak ada'}},
 'metrics': {'accuracy': 0.8053235908141962,
             'precision': 0.5863787375415282,
             'recall': 0.740041928721174,
             'f1': 0.6543095458758109,
             'roc_auc': 0.8614268877029967,
             'average_precision': 0.6838197783034057,
             'tn': 1190,
             'fp': 249,
             'fn': 124,
             'tp': 353},
 'train_counts': {'0': 11504, '1': 3822},
 'resampled_counts': {'0': 11504, '1': 11504},
 'sklearn_version': '1.8.0',
 'dataset_sha256': '3071ac728ac16a31ae50d4d628736aa2ea39243fcdf144f467528942fa2aa5e4',
 'model_sha256': '9ebb5be5821552265ae3048414020d11719d2ad8c1b2dedd27939988617bc8f6'}
_SCHEMA = {'raw_columns': ['id_peserta',
                 'kode_kota',
                 'indeks_pembangunan_kota',
                 'jenis_kelamin',
                 'pengalaman_relevan',
                 'status_kuliah',
                 'pendidikan',
                 'jurusan',
                 'lama_pengalaman_thn',
                 'ukuran_perusahaan',
                 'tipe_perusahaan',
                 'jeda_pindah_kerja_thn',
                 'jam_pelatihan',
                 'tanggal_daftar',
                 'sumber_info',
                 'skor_tes_awal',
                 'jumlah_modul_selesai',
                 'sudah_ajukan_resign',
                 'skor_kepuasan_kerja',
                 'persentase_kenaikan_gaji',
                 'jarak_rumah_ke_kantor_km',
                 'kegiatan_ekstrakurikuler',
                 'akses_lamaran_linkedin',
                 'estimasi_gaji_bulanan_juta',
                 'kode_departemen_asal',
                 'sertifikasi_it'],
 'numeric': ['indeks_pembangunan_kota',
             'jam_pelatihan',
             'skor_tes_awal',
             'jumlah_modul_selesai',
             'skor_kepuasan_kerja',
             'persentase_kenaikan_gaji',
             'jarak_rumah_ke_kantor_km',
             'estimasi_gaji_bulanan_juta'],
 'fields': [{'name': 'kode_kota'},
            {'name': 'indeks_pembangunan_kota'},
            {'name': 'jenis_kelamin'},
            {'name': 'pengalaman_relevan'},
            {'name': 'status_kuliah'},
            {'name': 'pendidikan'},
            {'name': 'jurusan'},
            {'name': 'ukuran_perusahaan'},
            {'name': 'tipe_perusahaan'},
            {'name': 'jeda_pindah_kerja_thn'},
            {'name': 'jam_pelatihan'},
            {'name': 'tanggal_daftar'},
            {'name': 'sumber_info'},
            {'name': 'skor_tes_awal'},
            {'name': 'jumlah_modul_selesai'},
            {'name': 'skor_kepuasan_kerja'},
            {'name': 'persentase_kenaikan_gaji'},
            {'name': 'jarak_rumah_ke_kantor_km'},
            {'name': 'kegiatan_ekstrakurikuler'},
            {'name': 'estimasi_gaji_bulanan_juta'},
            {'name': 'sertifikasi_it'}]}
_TABLES = {'comparison.csv': 'Model,Skenario,Accuracy,Precision,Recall,F1-score,TN,FP,FN,TP\n'
                   'Decision '
                   'Tree,Direct,0.8021920668058455,0.5907407407407408,0.6687631027253669,0.6273352999016716,1218,221,158,319\n'
                   'Random '
                   'Forest,Direct,0.9211899791231732,0.888095238095238,0.7819706498951782,0.8316610925306578,1392,47,104,373\n'
                   'Voting '
                   'Classifier,Direct,0.8710855949895616,0.8212290502793296,0.6163522012578616,0.704191616766467,1375,64,183,294\n'
                   'Decision '
                   'Tree,Preprocessing,0.7698329853862212,0.5373443983402489,0.5429769392033543,0.5401459854014599,1216,223,218,259\n'
                   'Random '
                   'Forest,Preprocessing,0.8355949895615866,0.6947115384615384,0.6058700209643606,0.6472564389697648,1312,127,188,289\n'
                   'Voting '
                   'Classifier,Preprocessing,0.75,0.4985875706214689,0.740041928721174,0.5957805907172996,1084,355,124,353\n'
                   'Decision '
                   'Tree,Tuning,0.778705636743215,0.5375886524822695,0.7945492662473794,0.6412859560067682,1113,326,98,379\n'
                   'Random '
                   'Forest,Tuning,0.8053235908141962,0.5863787375415282,0.740041928721174,0.6543095458758109,1190,249,124,353\n'
                   'Voting '
                   'Classifier,Tuning,0.7682672233820459,0.5221476510067115,0.8155136268343816,0.6366612111292962,1083,356,88,389\n'
                   'XGBoost,Tambahan '
                   'XGBoost,0.802713987473904,0.5774647887323944,0.7735849056603774,0.6612903225806451,1169,270,108,369\n',
 'seleksi_21_14_9.csv': 'Skenario,Jumlah fitur,Accuracy,Precision,Recall,F1,TN,FP,FN,TP,Delta Accuracy,Delta '
                        'F1,Delta Recall,Lolos\n'
                        '21 - '
                        'Baseline,21,0.8094989561586639,0.5889763779527559,0.7824267782426778,0.6720575022461814,1177,261,104,374,0.0,0.0,0.0,True\n'
                        '14 - '
                        'Menengah,14,0.8001043841336117,0.5741029641185648,0.7698744769874477,0.6577301161751564,1165,273,110,368,-0.009394572025052117,-0.014327386071025017,-0.012552301255230103,False\n'
                        '9 - '
                        'Utama,9,0.7881002087682673,0.5538922155688623,0.7740585774058577,0.6457242582897034,1140,298,108,370,-0.0213987473903966,-0.02633324395647807,-0.008368200836820106,False\n',
 'ablation_rf.csv': 'Fitur,Accuracy,Precision,Recall,F1,TN,FP,FN,TP,Delta F1,Delta Accuracy,Delta '
                    'Recall,Lolos\n'
                    'lengkap,0.8048016701461378,0.5838709677419355,0.7573221757322176,0.6593806921675774,1180,258,116,362,0.0,0.0,0.0,True\n'
                    'tanpa_gaji,0.8100208768267223,0.5925324675324676,0.7635983263598326,0.6672760511882998,1187,251,113,365,0.007895359020722359,0.005219206680584509,0.006276150627614996,True\n'
                    'tanpa_pengalaman,0.8094989561586639,0.5889763779527559,0.7824267782426778,0.6720575022461814,1177,261,104,374,0.012676810078603995,0.0046972860125260585,0.025104602510460206,True\n',
 'importance.csv': 'fitur,mean_delta_f1,std\n'
                   'skor_kepuasan_kerja,0.0509629004955662,0.0004049465782013\n'
                   'kode_kota,0.0457270792132326,0.0014473547448289\n'
                   'ukuran_perusahaan,0.041531278558517,0.0027750275154155\n'
                   'tipe_perusahaan,0.0352704236321474,0.0066237740991443\n'
                   'indeks_pembangunan_kota,0.031724349533745,0.0004794049976282\n'
                   'persentase_kenaikan_gaji,0.0241257138915032,0.0007654263802723\n'
                   'jurusan,0.0151021724204272,0.0038220553332564\n'
                   'pendidikan,0.0134101387370081,0.0038748389775051\n'
                   'estimasi_gaji_bulanan_juta,0.0120553204207869,0.0012000039669552\n'
                   'status_kuliah,0.0059843435199357,0.0018067320835814\n'
                   'jenis_kelamin,0.0029789248336012,0.0018074985367869\n'
                   'jeda_pindah_kerja_thn,0.0027029290179234,0.0002962772641323\n'
                   'skor_tes_awal,0.0026810782771513,0.0002986662836774\n'
                   'pengalaman_relevan,0.0026810709321639,0.0015096446353496\n'
                   'sertifikasi_it,0.0005898115338863,0.000604381359777\n'
                   'sumber_info,0.0002835290196993,0.000887897277115\n'
                   'kegiatan_ekstrakurikuler,0.0002748849013557,0.001502581211131\n'
                   'jam_pelatihan,-0.0005968309887554,0.0012001142044162\n'
                   'tanggal_daftar,-0.0012415813417108,0.0036239933351847\n'
                   'jarak_rumah_ke_kantor_km,-0.0015033848398317,0.0002935603533398\n'
                   'jumlah_modul_selesai,-0.0030438991596349,0.0005986889284203\n'}

def load_metadata():
    return deepcopy(_METADATA)

def load_schema():
    return deepcopy(_SCHEMA)

def read_result(name):
    return pd.read_csv(StringIO(_TABLES[name]))

def read_model_bytes(root):
    path = Path(root) / MODEL_FILENAME
    if not path.is_file():
        raise FileNotFoundError(f'File {MODEL_FILENAME} belum ada di root branch deployment. Upload file model dari ZIP r3, bukan model.joblib lama.')
    blob = path.read_bytes()
    actual = hashlib.sha256(blob).hexdigest()
    if actual != MODEL_SHA256:
        raise ValueError(f'File {MODEL_FILENAME} bukan model RF21 yang benar. SHA-256 aktual: {actual}; diharapkan: {MODEL_SHA256}. Upload ulang file dari ZIP r3.')
    return blob

def deserialize_verified(blob):
    if hashlib.sha256(blob).hexdigest() != MODEL_SHA256:
        raise ValueError('Hash model RF21 tidak sesuai.')
    return joblib.load(BytesIO(blob))
