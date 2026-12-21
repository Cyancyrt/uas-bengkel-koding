# CareerSignal — Streamlit UAS Bengkel Koding

Aplikasi Streamlit yang menggunakan **model Decision Tree asli dari konfigurasi final notebook `baru (1).ipynb`**, dilatih ulang pada dataset `UAS_DS_BENGKOD.csv` (tanpa menjalankan ulang proses pencarian acak).

## Ringkasan model

- 21 fitur masukan asli.
- Hybrid resampling Random Undersampling cap 8.000, dilanjutkan SMOTENC hanya pada training.
- `criterion=entropy`, `max_depth=8`, `min_samples_leaf=3`, `min_samples_split=2`.
- Threshold kelas positif `0.734375`.
- Testing: Accuracy **82,10%**, Precision **67,01%**, Recall **55,35%**, F1-score **60,62%**.
- Keluaran skor belum dikalibrasi. Aplikasi untuk demonstrasi akademik, bukan keputusan SDM.

## Menjalankan di komputer

Disarankan Python **3.11 atau 3.12**, lingkungan virtual baru.

### Windows PowerShell

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

### Mac / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Buka URL lokal yang ditunjukkan terminal (biasanya `http://localhost:8501`).

## Deployment Streamlit Community Cloud

1. Buat repository **private atau public** di GitHub, sesuai kemampuan akses akun Streamlit Cloud Anda. Unggah **semua file dalam folder ini** ke root repo, termasuk `model.joblib`, `schema.json`, dan `uas_model_utils.py`. Tidak perlu mengunggah CSV dataset mentah.
2. Masuk ke https://share.streamlit.io/, pilih **Create app**, lalu pilih repo, branch, dan file utama `app.py`.
3. Tetapkan versi Python yang kompatibel dengan requirements (disarankan **3.11 atau 3.12**) jika pilihan Python tersedia.
4. Deploy. Uji satu baris dari form, unggah template CSV, dan cek tabel evaluasi. Jangan klaim deploy sukses sebelum link publik dibuka dan diuji.

**Catatan versi:** Joblib memerlukan lingkungan scikit-learn/imbalanced-learn yang kompatibel. Paket ini dibuat dan diuji dengan versi pada `requirements.txt`. Jika hosting tidak mendukung kombinasi dependensi, gunakan image/venv Python 3.11/3.12 atau latih ulang dan ekspor ulang dalam lingkungan target.

## Isi folder

- `app.py`: antarmuka, input satu data dan CSV massal, serta penjelasan metrik.
- `model.joblib`: pipeline terlatih mencakup cleaning, seleksi, preprocess, sampler train-only, encoding, classifier, dan threshold.
- `schema.json`: 21 field, tipe kolom, opsi kategori, metrik testing, dan metadata.
- `uas_model_utils.py`: kelas/fungsi custom asli dari notebook sehingga joblib bisa dibuka.
- `requirements.txt`: dependensi yang digunakan untuk ekspor.
- `.streamlit/config.toml`: tema dan konfigurasi aplikasi.

## Validasi

Model setelah reload menghasilkan hasil testing yang sama dengan output notebook: TN=1309, FP=130, FN=213, TP=264. Pelatihan ulang menggunakan pembagian data dan parameter final yang identik; tidak dilakukan pencarian parameter ulang.
