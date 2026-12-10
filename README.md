# CareerSignal RF21 — r3

Perbaikan deployment untuk error metadata/schema dari versi lama. Model Random Forest 21 fitur identik dengan ekspor notebook asli (tanpa retraining); SHA-256: `9ebb5be5821552265ae3048414020d11719d2ad8c1b2dedd27939988617bc8f6`.

## Upload ke GitHub

Ekstrak ZIP, lalu upload seluruh file di root repository pada branch yang dipakai Streamlit. Tidak perlu membuat folder artifacts. File lama dalam artifacts/ tidak dipakai. Pastikan `careersignal_rf21.joblib`, `rf21_release.py`, `app.py`, `model_utils.py`, `model_pipeline.py`, `inference.py`, dan `requirements.txt` ada di root. Commit, lalu Reboot app. Main file: `app.py`. Sidebar harus menampilkan RF21-20261210-r3. Jika masih muncul error versi lama, periksa branch, commit, dan main file path di Streamlit Cloud.

Metadata, schema dan empat tabel evaluasi yang dipakai UI berada di rf21_release.py. Hash model diverifikasi sebelum deserialisasi; model lama/rusak tidak dipakai. Nama model unik mencegah tertukar dengan model.joblib lama. CSV asli tidak diperlukan.

## Lokal

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
python test_app.py
python test_release.py
python test_app.py --ui
```

Model: RF 100 pohon, max_depth 14, min_samples_leaf 5, threshold 0.5. Accuracy 80.53%, F1 65.43%, precision 58.64%, recall 74.00%, 21 fitur asli. Split 80:10:10. Notebook disertakan sebagai sumber eksperimen; tinjau sebelum publikasi. Backend diuji pada Python 3.13 dengan scikit-learn 1.8.0. UI/cloud belum diverifikasi. Model untuk demonstrasi akademik, bukan dasar tunggal keputusan rekrutmen.
