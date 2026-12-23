"""CareerSignal | Streamlit UAS Bengkel Koding, aligned to the final notebook.

Start: streamlit run app.py
Uses the released Decision Tree pipeline, never retrains or resamples on inputs.
"""
from __future__ import annotations

from datetime import date,datetime
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from predict_service import load_release,prepare_frame,predict,grouped_feature_importance
from ui_schema import (LABELS,GROUPS,NUMERIC_PARAMS,DEMO_VALUES,category_options,
                       display_option,input_field_names)

st.set_page_config(page_title='CareerSignal | Prediksi Pindah Kerja',page_icon=':material/analytics:',
                   layout='wide',initial_sidebar_state='expanded')

# Style only our own decorative markup, never override native Streamlit input colors.
st.markdown('''<style>
.block-container {max-width:1230px;padding-top:1.6rem;padding-bottom:3.5rem;}
.hero {background:linear-gradient(110deg,#10283D 0%,#174A5B 62%,#087F72 100%);
       padding:34px 38px;border-radius:22px;color:#fff;margin-bottom:22px;
       border:1px solid #1C5F65;}
.hero .eyebrow {font-size:12px;letter-spacing:.16em;font-weight:750;color:#A6E8DD;}
.hero h1 {color:#fff;font-size:clamp(2rem,4vw,3rem);letter-spacing:-.035em;margin:7px 0 9px;}
.hero p {color:#DFEEEF;margin:0;max-width:770px;line-height:1.7;}
.tag {display:inline-block;background:#E5F5F2;color:#056256;border:1px solid #B5DDD5;
      border-radius:99px;padding:6px 12px;font-size:12px;font-weight:700;margin-bottom:10px;}
.section-kicker {color:#087F72;letter-spacing:.07em;font-weight:700;font-size:13px;}
.step {background:#fff;border:1px solid #DFE7EE;border-radius:16px;padding:18px 19px;min-height:142px;}
.step .num {color:#087F72;font-size:12px;font-weight:800;letter-spacing:.08em;}
.step h3 {color:#18304B;font-size:17px;margin:8px 0;}
.step p {color:#4D6378;font-size:13px;line-height:1.7;margin:0;}
.muted {color:#53697B;font-size:13px;line-height:1.7;}
@media(max-width:700px){.hero {padding:25px 23px;border-radius:16px;}.step{min-height:auto;}}
</style>''',unsafe_allow_html=True)

@st.cache_resource(show_spinner='Memuat pipeline prediksi...')
def release():
    return load_release()

try:
    model,schema=release()
except Exception as exc:
    st.error('Gagal memuat model. Pastikan model.joblib, schema.json, dan uas_model_utils.py berada di folder proyek.')
    st.code(str(exc))
    st.stop()

FEATURES=input_field_names(schema)
THRESHOLD=float(schema['threshold'])
METRICS=schema['test']


def header(kicker,title,description):
    st.markdown(f'<div class="hero"><div class="eyebrow">{kicker}</div><h1>{title}</h1><p>{description}</p></div>',unsafe_allow_html=True)


def score_metrics(values, prefix='Testing'):
    cols=st.columns(4)
    for col,(key,label) in zip(cols,[('accuracy','Accuracy'),('precision','Precision'),('recall','Recall'),('f1','F1-score')]):
        col.metric(label,f"{values[key]*100:.2f}%",help=f'{prefix}: hasil evaluasi yang tersimpan pada notebook.')


def show_result(label,score, completeness):
    st.divider()
    st.subheader('Hasil prediksi')
    st.caption('Mode 13 input: delapan fitur lain diperlakukan sebagai missing; performa belum diuji ulang.')
    left,right=st.columns([1.45,1],gap='large')
    with left:
        if label==1:
            st.warning('**Diprediksi memiliki keinginan pindah kerja**')
        else:
            st.success('**Diprediksi tidak memiliki keinginan pindah kerja**')
        st.write(f'Model menghasilkan skor kelas positif **{score*100:.2f}%**. Keputusan didasarkan pada ambang **{THRESHOLD*100:.2f}%**.')
        st.progress(float(np.clip(score,0,1)))
        st.caption('Skor tidak dijamin sebagai probabilitas yang terkalibrasi. Hasil merupakan simulasi pembelajaran, bukan penilaian terhadap seseorang.')
    with right:
        st.metric('Input yang terisi',f'{completeness}/13')
        st.metric('Selisih dari ambang',f'{(score-THRESHOLD)*100:+.2f} poin')
        if completeness<13:
            st.info('Sebagian fitur masih kosong. Interpretasi prediksi perlu lebih hati-hati.')


def update_demo(reset=False):
    for name in FEATURES:
        st.session_state[f'field__{name}']=None if reset else DEMO_VALUES.get(name)
    st.session_state.pop('latest_single',None)


def individual_page():
    header('PREDIKSI INTERAKTIF','Prediksi satu peserta',
           'Isi 13 fitur teratas. Delapan fitur model lainnya dikirim sebagai nilai kosong. Nilai kosong akan ditangani oleh pipeline saat prediksi.')
    a,b,_=st.columns([1,1,3])
    with a:
        if st.button('Isi contoh ilustratif',use_container_width=True):
            update_demo();st.rerun()
    with b:
        if st.button('Kosongkan formulir',use_container_width=True):
            update_demo(reset=True);st.rerun()
    st.caption('Contoh merupakan profil ilustratif, bukan identitas peserta. Tidak perlu mengisi ID, status resign, atau akses lamaran.')

    results={}
    fields={x['name']:x for x in schema['fields']}
    with st.form('input_13_fitur'):
        for i,(heading,names) in enumerate(GROUPS,1):
            st.markdown(f'#### {i}. {heading}')
            cols=st.columns(2,gap='large')
            for j,name in enumerate(names):
                f=fields[name]
                with cols[j%2]:
                    key=f'field__{name}'
                    if f['kind']=='number':
                        results[name]=st.number_input(LABELS[name],value=None,key=key,
                            placeholder='Kosong jika tidak diketahui',**NUMERIC_PARAMS[name])
                    elif f['kind']=='date':
                        results[name]=st.date_input(LABELS[name],value=None,key=key,
                            format='MM/DD/YYYY',min_value=date(2020,1,1),max_value=date(2035,12,31),
                            help='Format data UAS adalah bulan/hari/tahun.')
                    else:
                        opts=[None]+category_options(name,schema)
                        results[name]=st.selectbox(LABELS[name],opts,index=0,key=key,
                            format_func=lambda v,n=name:display_option(n,v),
                            help='Pilihan sudah digabung dan dinormalisasi; tidak ada duplikasi huruf besar/kecil.')
            st.divider()
        submitted=st.form_submit_button('Analisis keinginan pindah kerja',type='primary',use_container_width=True)
    if submitted:
        try:
            record={key:(v.strftime('%m/%d/%Y') if isinstance(v,(date,datetime)) else v) for key,v in results.items()}
            count=sum(v is not None and not pd.isna(v) for v in record.values())
            if count==0:
                st.error('Isi beberapa fitur terlebih dahulu atau klik “Isi contoh ilustratif”.')
            else:
                frame=prepare_frame(pd.DataFrame([record]),schema,strict=True)
                labels,scores=predict(model,schema,frame)
                st.session_state['latest_single']={'label':int(labels[0]),'score':float(scores[0]),'count':count,'data':record}
        except (TypeError,ValueError,KeyError) as exc:
            st.error('Data belum dapat diproses: '+str(exc))
            st.session_state.pop('latest_single',None)
    if 'latest_single' in st.session_state:
        latest=st.session_state['latest_single']
        show_result(latest['label'],latest['score'],latest['count'])
        with st.expander('Lihat 13 nilai input yang digunakan'):
            shown=pd.DataFrame([latest['data']]).rename(columns=LABELS)
            st.dataframe(shown,use_container_width=True,hide_index=True)


def batch_page():
    header('PREDIKSI MASSAL','Prediksi menggunakan CSV',
           'Unggah data hingga 1.000 baris sekaligus. Kolom harus mengikuti 13 nama fitur yang ada di template.')
    template=pd.DataFrame(columns=FEATURES)
    left,right=st.columns(2)
    with left:
        st.download_button('Unduh template CSV kosong',data=template.to_csv(index=False).encode('utf-8-sig'),
                           file_name='template_careersignal_13_fitur.csv',mime='text/csv',use_container_width=True)
    with right:
        example=Path(__file__).resolve().parent/'contoh_input.csv'
        st.download_button('Unduh CSV contoh',data=example.read_bytes(),
                           file_name='contoh_input_careersignal.csv',mime='text/csv',use_container_width=True)
    st.caption('CSV menggunakan nama fitur asli; variasi kapitalisasi kategori akan dinormalisasi otomatis.')
    uploaded=st.file_uploader('Pilih file CSV',type=['csv'],accept_multiple_files=False,
                             help='Maksimum 10 MB dan 1.000 baris.')
    if uploaded is None:return
    try:
        payload=uploaded.getvalue()
        if len(payload)>10*1024*1024:raise ValueError('Ukuran file melebihi 10 MB.')
        raw=pd.read_csv(BytesIO(payload),dtype='string',keep_default_na=True,
                        encoding='utf-8-sig',sep=None,engine='python')
        if len(raw)>1000:raise ValueError('Maksimum 1.000 baris per unggahan.')
        if raw.empty:raise ValueError('CSV tidak memiliki baris data.')
        if raw.columns.duplicated().any():raise ValueError('CSV mengandung nama kolom duplikat.')
        missing=[c for c in FEATURES if c not in raw.columns]
        if missing:raise ValueError('Kolom yang belum tersedia: '+', '.join(missing))
        extra=[c for c in raw.columns if c not in FEATURES]
        if extra:st.info('Kolom tambahan diabaikan oleh model: '+', '.join(extra[:8]))
        frame=prepare_frame(raw,schema,strict=True)
        labels,scores=predict(model,schema,frame)
        result=raw[FEATURES].copy()  # hanya kolom yang tervalidasi, bukan kolom tambahan tak terduga
        result['prediksi_ingin_pindah_kerja']=labels
        result['hasil_prediksi']=np.where(labels==1,'Ingin pindah kerja','Tidak ingin pindah kerja')
        result['skor_kelas_positif']=np.round(scores,6)
        st.success(f'{len(result):,} baris berhasil diprediksi.')
        k1,k2,k3=st.columns(3)
        k1.metric('Total baris',len(result))
        k2.metric('Prediksi ingin pindah',int((labels==1).sum()))
        k3.metric('Prediksi tidak ingin pindah',int((labels==0).sum()))
        st.dataframe(result,use_container_width=True,hide_index=True,height=340)
        st.download_button('Unduh hasil prediksi',result.to_csv(index=False).encode('utf-8-sig'),
                           file_name='hasil_prediksi_careersignal.csv',mime='text/csv',type='primary',use_container_width=True)
        st.caption('Skor kelas positif belum dikalibrasi. Data CSV diproses dalam sesi aplikasi, tidak dipakai melatih ulang model.')
    except (UnicodeError,ValueError,pd.errors.ParserError) as exc:
        st.error('File CSV tidak dapat digunakan: '+str(exc))


def audit_page():
    header('EVALUASI & METODOLOGI','Bagaimana model dipilih?',
           'Ringkasan tahapan UAS, konfigurasi model, serta batasan hasil pada data pengujian.')
    st.warning('Mode 13 input belum dievaluasi ulang. Angka berikut hanya berlaku untuk model asli 21 fitur dengan input lengkap.')
    st.markdown('### Kinerja model asli pada data testing')
    score_metrics(schema['test'])
    st.caption('Angka bersumber dari hasil model yang tersimpan, bukan dihitung dari data pengunjung.')
    with st.expander('Bandingkan dengan data validation',expanded=False):
        score_metrics(schema['validation'],'Validation')
        chart=pd.DataFrame({
            'Validation':{key:schema['validation'][key]*100 for key in ['accuracy','precision','recall','f1']},
            'Testing':{key:schema['test'][key]*100 for key in ['accuracy','precision','recall','f1']},
        })
        st.bar_chart(chart,x_label='Metrik',y_label='Persentase (%)')
    st.markdown('### Confusion matrix testing')
    tn,fp=METRICS['confusion_matrix'][0]
    fn,tp=METRICS['confusion_matrix'][1]
    cols=st.columns(4)
    for col,label,num in zip(cols,['Benar negatif (TN)','Salah positif (FP)','Salah negatif (FN)','Benar positif (TP)'],[tn,fp,fn,tp]):
        col.metric(label,f'{num:,}')
    st.dataframe(pd.DataFrame(METRICS['confusion_matrix'],
        index=['Aktual: tidak pindah','Aktual: ingin pindah'],
        columns=['Prediksi: tidak pindah','Prediksi: ingin pindah']),use_container_width=True)
    st.warning('Recall 55,35%: masih ada peserta yang ingin pindah tetapi tidak terdeteksi. Jangan gunakan untuk keputusan SDM otomatis.')
    st.markdown('### Konfigurasi model aktif')
    cfg=[
        ('Model','Decision Tree'),('Jumlah fitur','13 input; model asli 21 fitur'),
        ('Balancing ketika training','Undersampling 8.000 + SMOTENC'),
        ('Pemilihan pengaturan','RandomizedSearchCV + Stratified 5-Fold'),
        ('Criterion','entropy'),('max_depth','8'),('min_samples_leaf','3'),
        ('Threshold',f'{THRESHOLD:.6f}'),('Data testing','1.916 sampel'),
    ]
    st.dataframe(pd.DataFrame(cfg,columns=['Komponen','Nilai']),use_container_width=True,hide_index=True)
    st.markdown('### Fitur yang paling sering dipakai pohon')
    try:
        importance=grouped_feature_importance(model,schema)
        friendly=importance.head(10).rename(index=LABELS)*100
        st.bar_chart(friendly.to_frame('Kontribusi importance (%)'),horizontal=True,x_label='Importance (%)')
        st.caption('Feature importance menggambarkan pembagian keputusan model, bukan hubungan sebab-akibat atau penilaian terhadap seseorang.')
    except Exception:
        st.caption('Feature importance tidak tersedia untuk artefak ini.')
    st.markdown('### Alur penelitian UAS')
    for title,desc in [
        ('1. Memahami dan memeriksa data','EDA: memeriksa data kosong, duplikasi, outlier, proporsi kelas, dan korelasi.'),
        ('2. Menyiapkan pembagian data','Deduplikasi 25.000 menjadi 19.158, lalu split 80% train, 10% validation, dan 10% testing.'),
        ('3. Direct modeling','Mencoba Decision Tree, Random Forest, dan Voting menggunakan 26 fitur awal.'),
        ('4. Seleksi fitur dan preprocessing','Mengeluarkan 5 fitur; memakai 21 fitur dan membersihkan data dalam pipeline.'),
        ('5. Tuning dan balancing','RandomizedSearchCV dengan 5-fold, RUS dan SMOTENC hanya pada data training setiap fold.'),
        ('6. Mengoptimalkan threshold','Memilih ambang keputusan berdasarkan prediksi out-of-fold untuk tujuan precision.'),
        ('7. Evaluasi final','Menilai konfigurasi terkunci pada validation dan testing; tidak memilih model dari testing.'),
    ]:
        with st.expander(title):st.write(desc)


def home_page():
    header('UAS BENGKEL KODING / DATA SCIENCE','CareerSignal',
           'Aplikasi demonstrasi prediksi keinginan pindah kerja. Memakai pipeline Decision Tree final dari notebook UAS Siap Presentasi Dosen.')
    st.markdown('<div class="tag">MODEL AKTIF  ·  DECISION TREE  ·  13 INPUT</div>',unsafe_allow_html=True)
    st.caption("Metrik historis model asli 21 fitur; bukan hasil evaluasi mode 13 input.")
    score_metrics(METRICS)
    st.write('')
    st.subheader('Tiga langkah untuk menggunakan aplikasi')
    columns=st.columns(3,gap='medium')
    cards=[
        ('01 / INPUT','Masukkan data','Isi 13 fitur pada formulir atau unggah CSV dengan format yang sesuai.'),
        ('02 / PROSES','Model memprediksi','Pipeline membersihkan, mengubah, lalu memproses input. Balancing tidak dilakukan saat prediksi.'),
        ('03 / HASIL','Lihat hasil','Skor dibandingkan dengan threshold 0,734375 untuk menentukan prediksi kelas.'),
    ]
    for col,(num,name,desc) in zip(columns,cards):
        with col:st.markdown(f'<div class="step"><div class="num">{num}</div><h3>{name}</h3><p>{desc}</p></div>',unsafe_allow_html=True)
    st.write('')
    st.subheader('Mengapa versi ini lebih rapi?')
    st.write('Kategori telah diseragamkan: misalnya **Kuliah paruh waktu**, **KULIAH PARUH WAKTU**, dan **kuliah paruh waktu** menjadi satu pilihan. Placeholder seperti `?` dan `-` ditampilkan sebagai kondisi kosong, bukan pilihan kategori.')
    st.info('Aplikasi ini dibuat untuk demonstrasi akademik. Hasil prediksi tidak boleh dipakai untuk menilai atau mengambil keputusan terkait individu/karyawan secara otomatis.')


with st.sidebar:
    st.markdown('## CareerSignal')
    st.caption('UAS Bengkel Koding · Versi siap presentasi')
    st.divider()
    page=st.radio('NAVIGASI',['Beranda','Prediksi individu','Prediksi CSV','Evaluasi & metode'],
                  label_visibility='visible',key='navigation')
    st.divider()
    st.markdown('**Model aktif**')
    st.write('Decision Tree')
    st.caption('13 input · model 21 fitur · RUS 8.000 + SMOTENC')
    st.caption(f'Threshold {THRESHOLD:.6f}')
    st.divider()
    st.caption('Data tidak disimpan sebagai dataset pelatihan. Gunakan hanya untuk kepentingan UAS.')

if page=='Beranda':home_page()
elif page=='Prediksi individu':individual_page()
elif page=='Prediksi CSV':batch_page()
else:audit_page()

st.divider()
st.caption('CareerSignal · Model Decision Tree final UAS · Hanya untuk tujuan pembelajaran dan demonstrasi.')
