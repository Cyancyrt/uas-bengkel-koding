"""CareerSignal | Streamlit inference app for UAS Bengkel Koding."""
from pathlib import Path
import io
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="CareerSignal | Prediksi Pindah Kerja", page_icon="📊", layout="wide", initial_sidebar_state="expanded")
st.markdown("""<style>
.block-container{max-width:1180px;padding-top:2rem}
[data-testid="stSidebar"]{background-color:rgba(125,125,125,.04)}
.hero {padding:1.5rem 1.8rem;border:1px solid rgba(125,125,125,.25);border-radius:16px;margin-bottom:1.2rem}
.eyebrow{font-size:.76rem;letter-spacing:.14em;font-weight:700;color:#6d94ad;text-transform:uppercase}
.hero h1{margin:.25rem 0;font-size:2.15rem}
.hero p{margin:0;color:#8893a0}
.stButton button[kind="primary"]{font-weight:700}
</style>""",unsafe_allow_html=True)

@st.cache_resource(show_spinner="Memuat model...")
def load_artifacts():
    model = joblib.load(ROOT / "model.joblib")
    schema = json.loads((ROOT / "schema.json").read_text(encoding="utf-8"))
    return model,schema

try:
    model, schema = load_artifacts()
except Exception as exc:
    st.error("Model tidak dapat dimuat. Pastikan model.joblib, schema.json, dan uas_model_utils.py tersedia pada folder yang sama.")
    st.exception(exc)
    st.stop()

FIELDS=schema["fields"]
NUMERIC=set(schema["numeric"])
RAW=schema["raw_columns"]
LABEL={
    "kode_kota":"Kode kota", "indeks_pembangunan_kota":"Indeks pembangunan kota",
    "jenis_kelamin":"Jenis kelamin", "pengalaman_relevan":"Pengalaman relevan",
    "status_kuliah":"Status kuliah", "pendidikan":"Pendidikan terakhir",
    "jurusan":"Jurusan", "ukuran_perusahaan":"Ukuran perusahaan",
    "tipe_perusahaan":"Tipe perusahaan", "jeda_pindah_kerja_thn":"Jeda pindah kerja (tahun)",
    "jam_pelatihan":"Jumlah jam pelatihan", "tanggal_daftar":"Tanggal pendaftaran (MM/DD/YYYY)",
    "sumber_info":"Sumber informasi", "skor_tes_awal":"Skor tes awal (0–100)",
    "jumlah_modul_selesai":"Jumlah modul selesai", "skor_kepuasan_kerja":"Skor kepuasan kerja (0–100)",
    "persentase_kenaikan_gaji":"Persentase kenaikan gaji", "jarak_rumah_ke_kantor_km":"Jarak ke kantor (km)",
    "kegiatan_ekstrakurikuler":"Kegiatan ekstrakurikuler", "estimasi_gaji_bulanan_juta":"Estimasi gaji bulanan (juta rupiah)",
    "sertifikasi_it":"Sertifikasi IT"
}
G1={"kode_kota","indeks_pembangunan_kota","jenis_kelamin","status_kuliah","pendidikan","jurusan","tanggal_daftar"}
G2={"pengalaman_relevan","ukuran_perusahaan","tipe_perusahaan","jeda_pindah_kerja_thn","skor_kepuasan_kerja","persentase_kenaikan_gaji","jarak_rumah_ke_kantor_km","estimasi_gaji_bulanan_juta"}
G3=set(LABEL)-G1-G2

def parse_number(raw, name):
    raw=raw.strip().replace(",",".")
    if not raw:return np.nan
    try:value=float(raw)
    except ValueError:raise ValueError(f"{LABEL[name]} harus berupa angka.")
    if not np.isfinite(value):raise ValueError(f"{LABEL[name]} harus berupa angka yang valid.")
    if name in {"jam_pelatihan","jumlah_modul_selesai","jarak_rumah_ke_kantor_km","estimasi_gaji_bulanan_juta"} and value<0:
        raise ValueError(f"{LABEL[name]} tidak boleh negatif.")
    if name in {"indeks_pembangunan_kota"} and not 0<=value<=1:
        raise ValueError(f"{LABEL[name]} harus antara 0 sampai 1.")
    if name in {"skor_tes_awal","skor_kepuasan_kerja"} and not 0<=value<=100:
        raise ValueError(f"{LABEL[name]} harus antara 0 sampai 100.")
    return value

def to_frame(records):
    data=pd.DataFrame(records).reindex(columns=RAW)
    for col in NUMERIC:data[col]=pd.to_numeric(data[col],errors="coerce")
    return data

def run_predictions(data):
    predictions=model.predict(data)
    probabilities=model.predict_proba(data)[:,list(model.classes_).index(1)]
    return predictions, probabilities

st.markdown('<div class="hero"><div class="eyebrow">UAS Bengkel Koding · Data Science</div><h1>Prediksi Keinginan Pindah Kerja</h1><p>Decision Tree • 21 fitur • Hybrid balancing RUS + SMOTENC • Threshold khusus</p></div>',unsafe_allow_html=True)
st.caption("Aplikasi demonstrasi akademik. Bukan alat untuk menilai, menyeleksi, atau mengambil keputusan tentang pekerja secara otomatis.")

with st.sidebar:
    st.header("Informasi Model")
    st.write("**Algoritma:**", schema["model"])
    st.write("**Jumlah fitur:**", len(FIELDS))
    st.write("**Balancing:** RUS +",schema["sampler"].upper())
    st.write("**Batas mayoritas:**",f'{schema["majority_cap"]:,}'.replace(",","."))
    st.write("**Threshold:**",schema["threshold"])
    st.divider()
    st.caption("Model dijalankan dari file joblib yang dilatih ulang dengan konfigurasi final pada notebook `baru (1).ipynb`. Skor model bukan probabilitas yang sudah dikalibrasi.")
    st.caption("Semua pemrosesan data dijalankan oleh pipeline asli, tanpa menyeimbangkan ulang data pada saat prediksi.")

tab1,tab2,tab3=st.tabs(["Prediksi Satu Data","Prediksi Banyak Data (CSV)","Evaluasi dan Metodologi"])
with tab1:
    st.subheader("Masukkan data profil")
    st.write("Isi informasi yang diketahui. Bagian kosong akan ditangani oleh preprocessing model, kecuali tanggal yang harus memakai format `MM/DD/YYYY` jika diisi.")
    values={}
    with st.form("profile",clear_on_submit=False):
        for title,group in [("1. Profil dan pendidikan",G1),("2. Kondisi pekerjaan",G2),("3. Pelatihan dan pengembangan",G3)]:
            st.markdown("#### "+title)
            columns=st.columns(2)
            subset=[f for f in FIELDS if f["name"] in group]
            for j,f in enumerate(subset):
                name=f["name"]
                with columns[j%2]:
                    if f["kind"]=="number":
                        values[name]=st.text_input(LABEL[name],placeholder="Kosongkan jika tidak diketahui",key="field_"+name)
                    else:
                        options=["Tidak diketahui"]+f["options"]
                        values[name]=st.selectbox(LABEL[name],options,key="field_"+name)
        submitted=st.form_submit_button("Prediksi keinginan pindah kerja",type="primary",use_container_width=True)
    if submitted:
        try:
            cleaned={}
            for f in FIELDS:
                name=f["name"]
                cleaned[name]=(parse_number(values[name],name) if f["kind"]=="number" else (np.nan if values[name]=="Tidak diketahui" else values[name]))
            x=to_frame([cleaned])
            p,s=run_predictions(x)
            if int(p[0])==1:st.warning("**Hasil prediksi: Ingin pindah kerja**")
            else:st.success("**Hasil prediksi: Tidak ingin pindah kerja**")
            a,b=st.columns(2)
            a.metric("Skor kelas 'ingin pindah'",f"{s[0]*100:.1f}%")
            b.metric("Ambang keputusan",f"{schema['threshold']*100:.1f}%")
            st.progress(float(np.clip(s[0],0,1)))
            st.info("Skor di atas merupakan keluaran model, bukan tingkat kepastian aktual. Model hanya mengenali pola dari data latihan.")
        except (ValueError,TypeError,KeyError) as exc:st.error(str(exc))

with tab2:
    st.subheader("Prediksi sekaligus dari file CSV")
    st.write("Unduh template, isi kolom sesuai data, lalu unggah. Kolom yang tidak diketahui boleh dibiarkan kosong; jangan menambahkan kolom target.")
    template=pd.DataFrame(columns=[f["name"] for f in FIELDS])
    st.download_button("Unduh template CSV",template.to_csv(index=False).encode("utf-8-sig"),file_name="template_prediksi_uas.csv",mime="text/csv")
    upload=st.file_uploader("Unggah CSV",type=["csv"])
    if upload is not None:
        try:
            incoming=pd.read_csv(upload,dtype={f["name"]:"string" for f in FIELDS if f["kind"]=="category"},low_memory=False)
            if len(incoming)==0:raise ValueError("File tidak memiliki baris data.")
            if len(incoming)>1000:raise ValueError("Maksimum 1.000 baris per unggahan untuk menjaga respons aplikasi.")
            missing=[f["name"] for f in FIELDS if f["name"] not in incoming.columns]
            if missing:raise ValueError("Kolom yang hilang: "+", ".join(missing))
            data=to_frame(incoming)
            p,s=run_predictions(data)
            result=incoming.copy()
            result["prediksi_ingin_pindah_kerja"]=p
            result["label_prediksi"]=["Ingin pindah kerja" if k==1 else "Tidak ingin pindah kerja" for k in p]
            result["skor_kelas_1_belum_terkalibrasi"]=np.round(s,4)
            st.success(f"Prediksi selesai untuk {len(result)} baris.")
            st.dataframe(result,hide_index=True,use_container_width=True)
            st.download_button("Download hasil prediksi CSV",result.to_csv(index=False).encode("utf-8-sig"),file_name="hasil_prediksi_uas.csv",mime="text/csv")
        except Exception as exc:st.error(f"Gagal memproses CSV: {exc}")

with tab3:
    st.subheader("Evaluasi data testing")
    a,b,c,d=st.columns(4)
    for col,key in zip((a,b,c,d),("accuracy","precision","recall","f1")):
        col.metric(key.capitalize(),f"{schema['test'][key]*100:.2f}%")
    cm=schema["test"]["confusion_matrix"]
    st.markdown("**Confusion matrix**")
    st.dataframe(pd.DataFrame(cm,index=["Aktual: tidak pindah","Aktual: ingin pindah"],columns=["Prediksi: tidak pindah","Prediksi: ingin pindah"]),use_container_width=True)
    st.markdown("**Bagaimana model dibuat?**")
    st.write("1. Dataset dibersihkan dari profil berulang lalu dibagi 80:10:10.")
    st.write("2. Seleksi fitur menyisakan 21 fitur asli.")
    st.write("3. RandomizedSearchCV dengan Stratified 5-Fold menguji kombinasi hyperparameter dan balancing.")
    st.write("4. Kelas mayoritas dikurangi sampai 8.000 lalu kelas minoritas ditambah menggunakan SMOTENC, hanya pada data training.")
    st.write("5. Threshold 0,734375 dipilih dari prediksi training OOF untuk memprioritaskan precision dengan batas recall dan F1.")
    st.write("6. Hasil akhir dievaluasi pada testing yang tidak digunakan untuk memilih model.")
    st.warning("Precision 67,01% berarti sekitar sepertiga prediksi 'ingin pindah' masih keliru pada data testing. Recall 55,35% berarti masih banyak kasus positif yang terlewat. Jangan digunakan untuk keputusan ketenagakerjaan nyata.")
    st.caption("Sumber: notebook `baru (1).ipynb`; hasil model dilatih ulang dan cocok dengan output testing notebook.")
