# CareerSignal — Prediksi Keinginan Pindah Kerja

Versi diperbarui berdasarkan `notebook/UAS_Seleksi_Terarah_Colab.ipynb`. Desain CareerSignal, wizard tiga langkah, profil simulasi, tab Kinerja model dan Cara kerja dipertahankan. Model deployment adalah **Random Forest 21 fitur**, hasil ekspor notebook, bukan model yang dilatih ulang saat aplikasi dibuka.

## Model dan evaluasi

- 100 pohon, max_depth 14, min_samples_leaf 5, max_features sqrt, random_state 42.
- Threshold standar 0,5 (kelas 1 jika skor > 0,5; tie kelas 0 mengikuti predict estimator).
- Split 80:10:10: 15.326 training, 1.916 validation, 1.916 testing; 19.158 baris setelah deduplikasi.
- Lama pengalaman dihapus; estimasi gaji dipertahankan. Empat fitur ID, kode departemen, resign, akses lamaran LinkedIn tidak diminta. Reduksi 14 dan 9 fitur tidak lolos toleransi validation.
- Testing: accuracy 80,53%; precision 58,64%; recall 74,00%; F1 65,43%. Confusion matrix [[1190,249],[124,353]].
- XGBoost merupakan pembanding tambahan, bukan model deployment. Pemilihan model wajib berdasarkan F1 validation.

## Jalankan lokal

Gunakan Python 3.13 (runtime pengujian backend); Python 3.12 juga dapat dipilih apabila semua dependensi yang dipin berhasil diinstal.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

## Deploy / perbarui Streamlit Community Cloud

1. Ekstrak ZIP. Salin seluruh isi folder ke repository lama; ganti file yang namanya sama. Hapus notebook lama jika tidak diperlukan. Jangan hanya mengganti joblib karena class preprocessing dan schema berubah.
2. Commit dan push ke branch yang digunakan Streamlit. `app.py` tetap main file.
3. Buka pengelolaan aplikasi di https://share.streamlit.io/ dan reboot jika aplikasi belum memuat versi terbaru. Gunakan Python 3.13 jika tersedia.
4. Uji profil simulasi, wizard manual dan tab evaluasi. Cek 21 input dan accuracy 80,53%.

Dataset asli tidak diperlukan untuk menjalankan aplikasi dan tidak disertakan sebagai file CSV mentah. Notebook menyimpan output eksperimen; tinjau output sebelum mempublikasikan repository.

## Struktur

- `app.py`: UI CareerSignal.
- `model_utils.py`: preprocessing dan wrapper model sesuai ekspor joblib; diperlukan untuk deserialisasi.
- `inference.py`, `model_pipeline.py`: adapter input sesuai schema notebook.
- `artifacts/model.joblib`: pipeline terlatih yang disalin tanpa modifikasi dari hasil eksperimen terbaru.
- `artifacts/schema.json`, `metadata.json`: schema, profil simulasi, konfigurasi, metrik, hash model dan dataset.
- `artifacts/*.csv`: hasil eksperimen notebook, termasuk sembilan eksperimen wajib, XGBoost, regularisasi dan seleksi fitur.
- `notebook/`: notebook terbaru.
- `test_app.py`: verifikasi backend dan pengujian Streamlit opsional.
- `train_model.py`: verifikasi reproduksi model akhir (tidak menimpa model deployment).

## Pengujian

```bash
python test_app.py
python test_app.py --ui
# Opsional, jika memiliki CSV asli:
python train_model.py UAS_DS_BENGKOD.csv
```

**Sudah diuji:** pemuatan joblib, skema 21 fitur, dua kelas profil sintetis, input kosong, kategori baru, kesesuaian kelas dan skor pada seluruh 1.916 data testing dengan kolom tereliminasi diisi missing, kesesuaian confusion matrix dan metrik, reproduksi training konfigurasi final, kompilasi Python.

**Belum diuji:** Streamlit AppTest/browser dan deployment publik. Streamlit tidak tersedia di lingkungan pengujian backend; instalasi gagal karena jaringan. Jalankan tes `--ui` setelah memasang dependensi. Skor model bukan probabilitas terkalibrasi. Data uji pernah dipakai dalam eksperimen sebelumnya; belum ada validasi eksternal. Aplikasi hanya demonstrasi akademik, bukan dasar tunggal keputusan rekrutmen terhadap individu.

## Hotfix deployment: schema.json

Paket hotfix memiliki `app.py` di root ZIP. Ekstrak dan salin seluruh isi ke root repository pada branch yang benar. Pastikan `artifacts/model.joblib`, `artifacts/metadata.json`, `artifacts/schema.json`, dan CSV evaluasi terlihat di GitHub. `schema.json` memiliki fallback yang identik untuk kebutuhan inferensi, tetapi sebaiknya tetap diunggah. Aplikasi memverifikasi kecocokan hash model/metadata dan menampilkan pesan diagnostik bila paket tercampur. Tidak ada perubahan model, threshold, fitur, atau hasil evaluasi.

Uji startup adapter dengan dan tanpa schema.json menggunakan `python test_schema_fallback.py`.
