"""Input adapter for the notebook-exported model; no training at inference."""
import json
from functools import lru_cache
from pathlib import Path
from inference import make_frame

SCHEMA_PATH = Path(__file__).resolve().parent / 'artifacts' / 'schema.json'
# Exact inference subset of the schema exported with this 21-feature model.
# The standalone JSON is preferred; this copy permits deployment without it.
_FALLBACK_SCHEMA = {'raw_columns': ['id_peserta',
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

@lru_cache(maxsize=1)
def load_schema():
    try:
        schema = json.loads(SCHEMA_PATH.read_text(encoding='utf-8'))
    except FileNotFoundError:
        schema = _FALLBACK_SCHEMA
    if (schema['raw_columns'] != _FALLBACK_SCHEMA['raw_columns']
            or schema['numeric'] != _FALLBACK_SCHEMA['numeric']
            or [f['name'] for f in schema['fields']] != [f['name'] for f in _FALLBACK_SCHEMA['fields']]):
        raise ValueError('schema.json tidak sesuai model 21 fitur. Unggah paket terbaru secara utuh.')
    return schema

def make_input(values, features):
    schema = load_schema()
    if set(features) != {f['name'] for f in schema['fields']}:
        raise ValueError('Fitur UI tidak sesuai skema model')
    return make_frame(values, schema)
