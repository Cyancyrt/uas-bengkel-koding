# Catatan versi 13 input
Delapan fitur tersembunyi dikirim sebagai missing ke pipeline asli. Model tidak dilatih ulang. Seluruh metrik historis berasal dari model 21 fitur dan tidak mengukur mode 13 input.

# CareerSignal — Streamlit Siap Deploy untuk UAS Bengkel Koding

Aplikasi demonstrasi akademik prediksi keinginan pindah kerja. Paket ini menggunakan **model Decision Tree final** berdasarkan notebook **`UAS_Bengkel_Koding_Siap_Presentasi_Dosen (1).ipynb`**, bukan model Random Forest dari eksperimen terdahulu.

## 1. Yang diperbaiki

- **Dropdown tidak duplikat.** `KULIAH PARUH WAKTU`, `Kuliah paruh waktu`, dan `kuliah paruh waktu` digabung menjadi satu pilihan. Field `status_kuliah` kini tepat **3 opsi**: Tidak kuliah, Kuliah paruh waktu, Kuliah penuh waktu.
- Pilihan kosong/placeholder seperti `?`, `-`, dan `tidak diisi` tidak ditampilkan sebagai kategori nyata.
- Perbaikan `Oct-49` (artefak format Excel) menjadi **10–49 orang** pada pilihan ukuran perusahaan.
- Formulir 13 fitur dikelompokkan secara logis; kode kota dapat dicari melalui dropdown.
- Input angka memiliki batas sesuai aturan pembersihan notebook, tanggal menggunakan kalender, contoh input untuk demonstrasi tersedia.
- **Tema terang konsisten** juga pada sidebar; tidak memakai CSS global yang membuat tulisan tidak terbaca.
- Prediksi individu, prediksi CSV, unduh contoh dan hasil, confusion matrix, ringkasan penelitian, dan feature importance.
- **Tidak ada resampling saat prediksi**; hybrid RUS + SMOTENC hanya terjadi ketika model dilatih di notebook.
- Paket tidak memuat model lama maupun dataset asli.

## 2. Spesifikasi model

| Parameter | Nilai |
|---|---|
| Model final | Decision Tree |
| Input aplikasi | 13 input (model asli 21 fitur) |
| Struktur raw yang diharapkan pipeline | 26 kolom (5 kolom yang dikeluarkan dibuat kosong) |
| Balancing training | Random undersampling cap 8.000 + SMOTENC |
| max_depth | 8 |
| min_samples_leaf | 3 |
| criterion | entropy |
| Threshold | 0.734375 |
| Accuracy testing | 82,10% |
| Precision testing | 67,01% |
| Recall testing | 55,35% |
| F1 testing | 60,62% |
| Testing | 1.916 sampel |

Model `model.joblib` dan `uas_model_utils.py` mengikuti artefak model yang telah diuji kesesuaiannya dengan notebook. Kategori pada skema hanya dinormalisasi untuk **input UI**; model, bobot hasil training, threshold, dan 21 fitur tidak diubah.

## 3. Isi folder

```
CareerSignal_Streamlit_Deploy/
├── app.py                 # Antarmuka utama Streamlit
├── predict_service.py     # Pemuatan model, validasi input, prediksi
├── ui_schema.py           # Label, pengelompokan fitur dan pilihan kategori
├── model.joblib            # Model terlatih (wajib ikut deploy)
├── uas_model_utils.py      # Definisi kelas transformer dari training
├── schema.json             # Urutan fitur, kategori bersih dan metrik
├── contoh_input.csv        # Contoh berkas untuk prediksi massal
├── requirements.txt        # Dependensi sesuai model
├── .streamlit/config.toml  # Tema light + sidebar yang kontras
├── .gitignore
└── tests/test_core.py      # Pengujian fungsi model dan normalisasi
```

## 4. Menjalankan di komputer

**Gunakan Python 3.13** agar sama dengan lingkungan model terlatih.

Di terminal, masuk ke folder proyek dan jalankan:

```bash
python -m venv .venv
```

Aktifkan environment:

**Windows (PowerShell)**

```powershell
.venv\Scripts\Activate.ps1
```

**macOS / Linux**

```bash
source .venv/bin/activate
```

Lalu:

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
streamlit run app.py
```

Buka URL lokal yang muncul di terminal, umumnya `http://localhost:8501`.

## 5. Deployment ke Streamlit Community Cloud

1. Buat repository baru di GitHub, misalnya `careersignal-uas`.
2. **Unggah isi folder ini ke root repository**: `app.py`, `requirements.txt`, `model.joblib`, `schema.json`, dan file lainnya sejajar. Jangan mengunggah ZIP tanpa mengekstraknya.
3. Buka <https://share.streamlit.io/>, pilih **Create app** dari repo GitHub tersebut.
4. Pilih repository dan branch yang benar; **main file path: `app.py`**.
5. Buka **Advanced settings** dan **pilih Python 3.13**, sesuai lingkungan library/model saat artefak dibuat. Jangan menaruh `python==3.13` di `requirements.txt`.
6. Deploy. Coba menu **Prediksi individu** dan klik **Isi contoh ilustratif**, lalu klik tombol analisis.
7. Uji **Prediksi CSV** dengan file `contoh_input.csv` yang disertakan.

Jika deployment gagal, lihat **Manage app → Logs**. Pastikan GitHub memuat seluruh file pendukung termasuk `uas_model_utils.py` dan `model.joblib`.

**Penting:** Proyek ini sudah dicek secara backend dan dikemas untuk deploy, tetapi keberhasilan run-time UI di browser dan deployment publik masih harus diverifikasi pada komputer/akun Streamlit Cloud. Dalam lingkungan pembuatannya, paket `streamlit` tidak tersedia dan koneksi ke repositori paket diblokir.

## 6. Cara mengatasi masalah yang sering muncul

- **Dropdown pendidikan berulang:** pastikan Anda deploy ZIP ini, bukan `app.py` dari ZIP sebelumnya. Pilihan dibentuk dari `schema.json` yang sudah deduplikasi.
- **Tulisan sidebar gelap pada latar gelap:** jangan salin CSS lama; tema sidebar sudah ditentukan secara eksplisit di `.streamlit/config.toml`.
- **`ModuleNotFoundError: uas_model_utils`:** file `uas_model_utils.py` harus berada di samping `model.joblib` dan `app.py`.
- **`InconsistentVersionWarning` dari scikit-learn:** sesuaikan Python 3.13 dan paket sesuai `requirements.txt`; jangan mengubah versi model tanpa evaluasi ulang.
- **Kesalahan kolom CSV:** unduh template CSV dari aplikasi dan lengkapi 13 judul kolom. Nilai boleh dibiarkan kosong, tetapi judul kolom harus tetap ada.
- **Kategori CSV tidak dikenal:** gunakan pilihan dari form atau `contoh_input.csv`. Kapitalisasi dan spasi akan dinormalisasi, tetapi kategori baru yang tidak pernah ada dalam pelatihan ditolak untuk mencegah input tak sengaja.
- **Status tidak berubah setelah upload ulang GitHub:** buka halaman pengaturan aplikasi dan lakukan reboot agar model baru dimuat.

## 7. Batasan penelitian

- Precision 67,01% dan recall 55,35% menunjukkan model masih menghasilkan prediksi salah, termasuk **213 false negative** dan **130 false positive** pada testing.
- Skor positif `predict_proba` belum dikalibrasi menjadi probabilitas yang akurat.
- Feature importance bukan hubungan sebab-akibat dan dapat menangkap pola spesifik dataset.
- Aplikasi **hanya untuk demonstrasi UAS**, bukan keputusan SDM, penilaian individu, atau keputusan rekrutmen otomatis.
- Pemilihan model dilakukan di notebook berdasarkan validation, bukan memilih ulang dari skor testing di halaman aplikasi.

## 8. Uji backend yang perlu lulus

```bash
python -m unittest discover -s tests -v
```

Pengujian mencakup 13 input, konsistensi input berkategori besar-kecil/ber-spasi, koreksi `Oct-49`, input tidak valid, inferensi dari CSV contoh, dan konsistensi confusion matrix.
