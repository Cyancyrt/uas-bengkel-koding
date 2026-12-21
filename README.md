# CareerSignal — Streamlit sesuai notebook UAS Siap Presentasi Dosen

Aplikasi dari proyek `uas-bengkel-koding-main`, **dirombak** agar konsisten dengan model final di `UAS_Bengkel_Koding_Siap_Presentasi_Dosen.ipynb`.

## Perubahan utama dari proyek asli

- **Model diganti:** semua artefak RF21/Random Forest versi lama disingkirkan; hanya satu `model.joblib` final Decision Tree yang aktif.
- **Input diperbarui:** 21 fitur persis seperti model final; tidak meminta ID peserta, lama pengalaman, status resign, akses lamaran LinkedIn, atau kode departemen.
- **Preprocessing persis dari notebook:** pipeline terlatih memuat pembersihan, seleksi fitur, penanganan numerik/kategorikal, encoding, dan estimator. Saat prediksi **tidak ada balancing ulang**.
- **Threshold 0,734375** diterapkan pada skor kelas positif, tidak otomatis 0,5.
- **Tiga fungsi utama:** form individu, CSV maksimal 1.000 baris dengan template, dan halaman evaluasi serta alur UAS; ditambah ringkasan awal.
- Metrik *testing* sesuai notebook: accuracy 82,10%, precision 67,01%, recall 55,35%, F1 60,62%; confusion matrix TN=1.309, FP=130, FN=213, TP=264.
- Notebook presentasi disertakan agar kode, hasil eksperimen, dan narasi dapat ditinjau dosen.

## Instalasi dan menjalankan

Gunakan Python 3.11 atau 3.12, dan install dependensi dari `requirements.txt` dalam virtual environment bersih.

**Windows PowerShell:**

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

**Linux/macOS:**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Terminal akan menampilkan alamat lokal (biasanya `http://localhost:8501`).

## Deployment di Streamlit Community Cloud

1. Upload file proyek **di root** repo GitHub (termasuk `model.joblib`, `schema.json`, `uas_model_utils.py`, `predict_service.py`, `.streamlit/config.toml`, `requirements.txt`, dan `app.py`).
2. Buka https://share.streamlit.io/, pilih repository dan file utama **`app.py`**.
3. Pilih lingkungan Python yang sesuai dengan dependensi (disarankan Python 3.11/3.12 jika tersedia).
4. Uji form, prediksi CSV, dan angka evaluasi setelah aplikasi online; jangan menganggap deploy berhasil sebelum pengujian.

**File dataset mentah tidak perlu diunggah untuk inference.** Notebook lengkap yang disertakan untuk dokumentasi memiliki ukuran lebih besar; boleh disimpan pada repo terpisah agar deploy lebih ringan.

## Menjalankan pemeriksaan backend

```bash
python test_inference.py
```

Jika Streamlit terinstal, dapat pula diuji antarmukanya dengan:

```bash
python test_ui.py
```

## Keterbatasan

- Model terlatih untuk demonstrasi UAS, bukan dasar seleksi, pengawasan, atau keputusan ketenagakerjaan.
- Skor model belum dikalibrasi sebagai probabilitas yang akurat.
- Resampling hanya digunakan ketika fitting, bukan pada input pengguna.
- Model joblib perlu versi scikit-learn dan imbalanced-learn yang sesuai dengan `requirements.txt`.
- Tidak ada klaim bahwa layanan Streamlit Cloud sudah dideploy atau diuji secara publik.
