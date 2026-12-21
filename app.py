"""CareerSignal — UAS Bengkel Koding, aligned with Siap Presentasi Dosen."""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from predict_service import load_release, prepare_frame, predict

st.set_page_config(page_title='CareerSignal | UAS Bengkel Koding', page_icon=':material/analytics:', layout='wide', initial_sidebar_state='expanded')
st.markdown('''<style>
:root{--ink:#e4eaf4;--sub:#9fb3c9;--accent:#66b2df}
.block-container{max-width:1190px;padding-top:1.5rem;padding-bottom:3rem}
[data-testid="stSidebar"]{background:#111d2c}
[data-testid="stMetric"]{border:1px solid rgba(135,170,200,.22);padding:14px;border-radius:12px;background:rgba(90,135,170,.07)}
.hero{padding:27px 30px;border-radius:20px;background:linear-gradient(120deg,#16283f,#1e4057 70%,#294a63);border:1px solid #3e627d;margin:0 0 22px}
.hero .eyebrow{color:#7dd3fc;font-weight:800;font-size:12px;letter-spacing:.13em}
.hero h1{font-size:2.3rem;color:#f1f6fd;margin:7px 0 7px}
.hero p{margin:0;color:#bed1e2}
.mini{border:1px solid rgba(130,160,192,.2);border-radius:13px;padding:19px 20px;background:rgba(135,170,200,.04);margin-bottom:10px}
.mini h3{font-size:1.05rem;margin:0 0 6px}.mini p{margin:0;color:#9cb0c6;font-size:.91rem}
.smallnote{font-size:12px;color:#94a8be}
[data-testid="stForm"]{border:1px solid rgba(135,170,200,.25);border-radius:14px}
</style>''', unsafe_allow_html=True)

@st.cache_resource(show_spinner='Memuat model Decision Tree...')
def artifacts():
    return load_release()

try:
    model, schema = artifacts()
except Exception as e:
    st.error('Model tidak dapat dimuat. Periksa model.joblib, schema.json, uas_model_utils.py, dan versi dependensi.')
    st.exception(e)
    st.stop()

FIELDS = schema['fields']
NUMERIC = set(schema['numeric'])
THRESHOLD = float(schema['threshold'])
LABELS = {
 'kode_kota':'Kode kota', 'indeks_pembangunan_kota':'Indeks pembangunan kota (0–1)',
 'jenis_kelamin':'Jenis kelamin', 'pengalaman_relevan':'Pengalaman relevan',
 'status_kuliah':'Status pendidikan', 'pendidikan':'Pendidikan terakhir', 'jurusan':'Bidang studi',
 'ukuran_perusahaan':'Ukuran perusahaan', 'tipe_perusahaan':'Jenis perusahaan',
 'jeda_pindah_kerja_thn':'Jeda pindah kerja (tahun)', 'jam_pelatihan':'Durasi pelatihan (jam)',
 'tanggal_daftar':'Tanggal pendaftaran (MM/DD/YYYY)', 'sumber_info':'Sumber informasi',
 'skor_tes_awal':'Skor tes awal (0–100)', 'jumlah_modul_selesai':'Jumlah modul selesai',
 'skor_kepuasan_kerja':'Skor kepuasan kerja (0–100)',
 'persentase_kenaikan_gaji':'Kenaikan gaji (%)', 'jarak_rumah_ke_kantor_km':'Jarak rumah–kantor (km)',
 'kegiatan_ekstrakurikuler':'Kegiatan ekstrakurikuler',
 'estimasi_gaji_bulanan_juta':'Estimasi gaji bulanan (juta rupiah)',
 'sertifikasi_it':'Sertifikasi IT'
}
GROUPS = [
 ('Profil dan pendidikan', {'kode_kota','indeks_pembangunan_kota','jenis_kelamin','status_kuliah','pendidikan','jurusan','tanggal_daftar'}),
 ('Pekerjaan dan kondisi karier', {'pengalaman_relevan','ukuran_perusahaan','tipe_perusahaan','jeda_pindah_kerja_thn','skor_kepuasan_kerja','persentase_kenaikan_gaji','jarak_rumah_ke_kantor_km','estimasi_gaji_bulanan_juta'}),
 ('Pelatihan dan pengembangan', {'jam_pelatihan','sumber_info','skor_tes_awal','jumlah_modul_selesai','kegiatan_ekstrakurikuler','sertifikasi_it'})
]


def options_for(field):
    # The training data contains whitespace variants. The preprocessing normalizes
    # these, so show unique, trimmed values to avoid duplicate dropdown entries.
    raw = field.get('options', [])
    clean = sorted({str(x).strip() for x in raw if x is not None and str(x).strip()}, key=str.casefold)
    return clean


def numeric_value(val, name):
    if not str(val).strip():
        return np.nan
    try:
        num = float(str(val).strip().replace(',', '.'))
    except ValueError:
        raise ValueError(f'{LABELS[name]} harus berisi angka.')
    if not np.isfinite(num):
        raise ValueError(f'{LABELS[name]} harus berupa angka yang valid.')
    if name in {'indeks_pembangunan_kota'} and not 0 <= num <= 1:
        raise ValueError('Indeks pembangunan kota harus 0–1.')
    if name in {'skor_tes_awal','skor_kepuasan_kerja'} and not 0 <= num <= 100:
        raise ValueError(f'{LABELS[name]} harus 0–100.')
    if name in {'jam_pelatihan','jumlah_modul_selesai','jarak_rumah_ke_kantor_km','estimasi_gaji_bulanan_juta'} and num < 0:
        raise ValueError(f'{LABELS[name]} tidak boleh negatif.')
    return num


def result_card(label, score):
    if int(label) == 1:
        st.warning('**Prediksi: Ingin pindah kerja**')
    else:
        st.success('**Prediksi: Tidak ingin pindah kerja**')
    a,b,c=st.columns(3)
    a.metric('Skor model untuk kelas ingin pindah',f'{score*100:.2f}%')
    b.metric('Ambang keputusan',f'{THRESHOLD*100:.2f}%')
    c.metric('Selisih skor–ambang',f'{(score-THRESHOLD)*100:+.2f} poin')
    st.progress(float(np.clip(score,0,1)))
    st.caption('Skor di atas belum dikalibrasi sebagai probabilitas yang akurat. Hasil ini merupakan simulasi akademik, bukan dasar keputusan SDM.')


st.markdown('''<div class="hero"><div class="eyebrow">UAS BENGKEL KODING / DATA SCIENCE</div>
<h1>CareerSignal</h1><p>Prediksi keinginan pindah kerja — Decision Tree · 21 fitur · Hybrid RUS + SMOTENC</p></div>''', unsafe_allow_html=True)

with st.sidebar:
    st.markdown('### CareerSignal')
    st.caption('Versi selaras dengan notebook **UAS Bengkel Koding — Siap Presentasi Dosen**')
    st.divider()
    st.markdown('**MODEL AKTIF**')
    st.write('Decision Tree')
    st.write('21 fitur input')
    st.write('RUS 8.000 + SMOTENC')
    st.write(f'Threshold: {THRESHOLD:.6f}')
    st.divider()
    st.caption('Data identitas, status resign, dan akses lamaran tidak diminta. Model hanya ditujukan untuk demonstrasi UAS.')

home,single,batch,audit=st.tabs(['Ringkasan','Prediksi Individu','Prediksi CSV','Evaluasi & Alur UAS'])

with home:
    st.subheader('Gambaran aplikasi')
    a,b,c,d=st.columns(4)
    a.metric('Akurasi testing',f"{schema['test']['accuracy']*100:.2f}%")
    b.metric('Precision testing',f"{schema['test']['precision']*100:.2f}%")
    c.metric('Recall testing',f"{schema['test']['recall']*100:.2f}%")
    d.metric('F1 testing',f"{schema['test']['f1']*100:.2f}%")
    st.markdown('#### Cara kerja model')
    columns=st.columns(3)
    for col,title,desc in zip(columns,
        ['1. Masukkan 21 fitur','2. Pipeline memproses','3. Lihat hasil'],
        ['Isi formulir atau unggah CSV. Data yang tidak diketahui boleh dikosongkan.',
         'Pembersihan, encoding dan model terlatih diterapkan konsisten. Resampling hanya dilakukan ketika training.',
         'Skor kelas positif dibandingkan dengan threshold 0,734375.']):
        with col:st.markdown(f'<div class="mini"><h3>{title}</h3><p>{desc}</p></div>',unsafe_allow_html=True)
    st.info('Hasil bukan penilaian personal atau rekomendasi tindakan terhadap karyawan. Precision 67,01% dan recall 55,35% berarti model masih melakukan kesalahan.')
    st.markdown('**Bacaan penelitian:** `UAS_Bengkel_Koding_Siap_Presentasi_Dosen.ipynb` disertakan di paket proyek.')

with single:
    st.subheader('Formulir prediksi')
    st.write('Isi sebanyak mungkin informasi yang diketahui. Kolom kosong akan melalui mekanisme imputasi sesuai pipeline.')
    submitted=False
    values={}
    with st.form('prediksi_individu'):
        for i,(group_title,names) in enumerate(GROUPS):
            with st.expander(f'{i+1}. {group_title}',expanded=i==0):
                cols=st.columns(2)
                fields=[f for f in FIELDS if f['name'] in names]
                for j,f in enumerate(fields):
                    name=f['name']
                    with cols[j%2]:
                        if name in NUMERIC:
                            values[name]=st.text_input(LABELS.get(name,name),placeholder='Kosongkan jika tidak diketahui',key='input_'+name)
                        elif name=='tanggal_daftar':
                            values[name]=st.text_input(LABELS[name],placeholder='Contoh: 12/21/2026',key='input_'+name)
                        else:
                            values[name]=st.selectbox(LABELS.get(name,name),['Tidak diketahui']+options_for(f),key='input_'+name)
        submitted=st.form_submit_button('Jalankan prediksi',type='primary',use_container_width=True)
    if submitted:
        try:
            cleaned={}
            for f in FIELDS:
                name=f['name']
                raw=values[name]
                if name in NUMERIC:
                    cleaned[name]=numeric_value(raw,name)
                elif name=='tanggal_daftar':
                    if raw.strip() and not re.fullmatch(r'\d{1,2}/\d{1,2}/\d{4}',raw.strip()):
                        raise ValueError('Tanggal pendaftaran harus berbentuk MM/DD/YYYY, misalnya 12/21/2026.')
                    cleaned[name]=raw.strip() or np.nan
                else:
                    cleaned[name]=np.nan if raw=='Tidak diketahui' else raw
            frame=prepare_frame(pd.DataFrame([cleaned]),schema,strict=True)
            labels,scores=predict(model,schema,frame)
            result_card(labels[0],scores[0])
            with st.expander('Data yang masuk ke model'):
                st.dataframe(pd.DataFrame([cleaned]),hide_index=True,use_container_width=True)
        except (ValueError,TypeError,KeyError) as exc:
            st.error(f'Periksa data masukan: {exc}')

with batch:
    st.subheader('Prediksi banyak data sekaligus')
    st.write('Unduh template yang cocok dengan 21 fitur, isi data, lalu unggah berkas CSV maksimal 1.000 baris.')
    sample=pd.DataFrame(columns=[f['name'] for f in FIELDS])
    st.download_button('Unduh template CSV',sample.to_csv(index=False).encode('utf-8-sig'),file_name='template_21_fitur_UAS.csv',mime='text/csv')
    file=st.file_uploader('Unggah berkas CSV',type=['csv'])
    if file:
        try:
            raw=pd.read_csv(file,dtype='string',keep_default_na=True)
            if raw.empty:raise ValueError('CSV tidak berisi baris data.')
            if len(raw)>1000:raise ValueError('Batas maksimum 1.000 baris per berkas.')
            needed=[f['name'] for f in FIELDS]
            missing=[n for n in needed if n not in raw.columns]
            if missing:raise ValueError('Kolom yang belum ada: '+', '.join(missing))
            x=prepare_frame(raw,schema,strict=True)
            labels,scores=predict(model,schema,x)
            output=raw.copy()
            output['prediksi_ingin_pindah_kerja']=labels
            output['hasil_prediksi']=np.where(labels==1,'Ingin pindah kerja','Tidak ingin pindah kerja')
            output['skor_kelas_positif_belum_terkalibrasi']=np.round(scores,6)
            a,b,c=st.columns(3)
            a.metric('Jumlah baris',len(output))
            b.metric('Prediksi ingin pindah',int((labels==1).sum()))
            c.metric('Prediksi tidak ingin pindah',int((labels==0).sum()))
            st.dataframe(output,use_container_width=True,hide_index=True)
            st.download_button('Unduh hasil prediksi CSV',output.to_csv(index=False).encode('utf-8-sig'),file_name='hasil_prediksi_UAS.csv',mime='text/csv')
        except Exception as exc:
            st.error(f'CSV tidak berhasil diproses: {exc}')

with audit:
    st.markdown("""
    <style>
    /* Background sidebar */
    [data-testid="stSidebar"] {
        background-color: #101c2c !important;
    }
    
    /* Semua teks di sidebar */
    [data-testid="stSidebar"] * {
        color: #f1f5f9 !important;
    }
    
    /* Judul sidebar */
    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3 {
        color: #ffffff !important;
    }
    
    /* Teks deskripsi */
    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] span,
    [data-testid="stSidebar"] label {
        color: #e2e8f0 !important;
    }
    
    /* Garis pemisah */
    [data-testid="stSidebar"] hr {
        border-color: #475569 !important;
    }
    </style>
    """, unsafe_allow_html=True)
    st.subheader('Hasil pengujian akhir')
    t=schema['test']
    a,b,c,d=st.columns(4)
    for col,key in zip((a,b,c,d),('accuracy','precision','recall','f1')):
        col.metric(key.capitalize(),f'{t[key]*100:.2f}%')
    st.markdown('#### Confusion matrix')
    cm=pd.DataFrame(t['confusion_matrix'],index=['Aktual: tidak ingin pindah','Aktual: ingin pindah'],columns=['Prediksi: tidak ingin pindah','Prediksi: ingin pindah'])
    st.dataframe(cm,use_container_width=True)
    with st.expander('Penjelasan arti kesalahan model',expanded=True):
        st.write('**130 false positive:** peserta diprediksi ingin pindah padahal tidak.')
        st.write('**213 false negative:** peserta sebenarnya ingin pindah tetapi tidak terdeteksi.')
        st.write('Karena itu, hasil ini belum cukup andal untuk keputusan terkait pekerja.')
    st.markdown('#### Alur eksperimen notebook')
    stages=[
      ('1. EDA','Memeriksa data kosong, duplikasi, sebaran kelas, korelasi dan outlier.'),
      ('2. Deduplikasi + split','25.000 baris menjadi 19.158 profil unik; split 80:10:10.'),
      ('3. Direct modeling','Tiga algoritma wajib diuji dengan 26 fitur dan pemrosesan minimal.'),
      ('4. Seleksi fitur','Fitur berisiko dan terlalu mirip disaring; 21 fitur digunakan pada model lanjut.'),
      ('5. Preprocessing','Mengisi data kosong, menangani nilai ekstrem, mengubah kategori dan skala.'),
      ('6. Tuning','RandomizedSearchCV dengan Stratified 5-Fold menguji hyperparameter serta strategi balancing.'),
      ('7. Hybrid resampling','Undersampling mayoritas cap 8.000 dilanjut SMOTENC pada training saja.'),
      ('8. Threshold','Ambang 0,734375 dipilih dengan prediksi OOF untuk prioritas precision.'),
      ('9. Evaluasi testing','Menguji pada 1.916 data yang disisihkan dan tidak dipakai memilih model.'),
    ]
    for title,body in stages:
        with st.expander(title):st.write(body)
    st.markdown('#### Konfigurasi model final')
    st.table(pd.DataFrame([
        ('Algoritma','Decision Tree'),('Jumlah fitur','21'),('Criterion','entropy'),('Max depth','8'),
        ('Min samples leaf','3'),('Min samples split','2'),('Undersampling cap','8.000'),
        ('Oversampling','SMOTENC'),('Threshold','0,734375'),('Testing','1.916 baris')
    ],columns=['Komponen','Nilai']))
    st.warning('Audit: model final relatif stabil pada validation–testing, tetapi recall 55,35% masih menjadi keterbatasan. Model pembanding, terutama Random Forest tuning, menunjukkan indikasi overfitting.')
    st.caption('Semua metrik pada halaman ini berasal dari evaluasi tersimpan, bukan dihitung dari input pengunjung.')
