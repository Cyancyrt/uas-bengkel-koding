"""UI-only labels, safe canonical categorical choices, and example inputs.
The fitted model and its feature order are never changed by this module.
"""
from __future__ import annotations

from datetime import date
import re
import unicodedata

PLACEHOLDERS = {'', '?', '-', 'tidak diisi', 'tidak diketahui', 'n/a', 'na', 'null', 'nan'}

LABELS = {
    'kode_kota': 'Kode kota',
    'indeks_pembangunan_kota': 'Indeks pembangunan kota',
    'jenis_kelamin': 'Jenis kelamin',
    'pengalaman_relevan': 'Pengalaman relevan',
    'status_kuliah': 'Status perkuliahan',
    'pendidikan': 'Pendidikan terakhir',
    'jurusan': 'Bidang studi',
    'ukuran_perusahaan': 'Jumlah pegawai perusahaan',
    'tipe_perusahaan': 'Jenis perusahaan',
    'jeda_pindah_kerja_thn': 'Jeda pindah kerja (tahun)',
    'jam_pelatihan': 'Jam pelatihan',
    'tanggal_daftar': 'Tanggal pendaftaran',
    'sumber_info': 'Sumber informasi program',
    'skor_tes_awal': 'Skor tes awal',
    'jumlah_modul_selesai': 'Jumlah modul selesai',
    'skor_kepuasan_kerja': 'Skor kepuasan kerja',
    'persentase_kenaikan_gaji': 'Kenaikan gaji (%)',
    'jarak_rumah_ke_kantor_km': 'Jarak rumah–kantor (km)',
    'kegiatan_ekstrakurikuler': 'Kegiatan ekstrakurikuler',
    'estimasi_gaji_bulanan_juta': 'Gaji bulanan (juta rupiah)',
    'sertifikasi_it': 'Sertifikasi IT',
}

GROUPS = [
    ('Profil dan pendidikan', ['kode_kota','indeks_pembangunan_kota','jenis_kelamin','status_kuliah','pendidikan','jurusan','tanggal_daftar']),
    ('Pengalaman dan pekerjaan', ['pengalaman_relevan','ukuran_perusahaan','tipe_perusahaan','jeda_pindah_kerja_thn','skor_kepuasan_kerja','persentase_kenaikan_gaji','jarak_rumah_ke_kantor_km','estimasi_gaji_bulanan_juta']),
    ('Pelatihan dan pengembangan', ['jam_pelatihan','sumber_info','skor_tes_awal','jumlah_modul_selesai','kegiatan_ekstrakurikuler','sertifikasi_it']),
]

NUMERIC_PARAMS = {
    'indeks_pembangunan_kota': {'min_value':0.0,'max_value':1.0,'step':0.01,'format':'%.2f'},
    'jam_pelatihan': {'min_value':0,'step':1},
    'skor_tes_awal': {'min_value':0.0,'max_value':100.0,'step':0.1,'format':'%.1f'},
    'jumlah_modul_selesai': {'min_value':0,'step':1},
    'skor_kepuasan_kerja': {'min_value':0.0,'max_value':100.0,'step':0.1,'format':'%.1f'},
    'persentase_kenaikan_gaji': {'step':0.5,'format':'%.2f'},
    'jarak_rumah_ke_kantor_km': {'min_value':0.0,'step':0.5,'format':'%.1f'},
    'estimasi_gaji_bulanan_juta': {'min_value':0.0,'step':0.5,'format':'%.2f'},
}

DEMO_VALUES = {
    'kode_kota':'k21','indeks_pembangunan_kota':0.91,'jenis_kelamin':'perempuan',
    'pengalaman_relevan':'ada','status_kuliah':'kuliah paruh waktu','pendidikan':'s1',
    'jurusan':'stem','ukuran_perusahaan':'50-99','tipe_perusahaan':'swasta (pt)',
    'jeda_pindah_kerja_thn':'1','jam_pelatihan':47,
    'tanggal_daftar':date(2024,5,15),'sumber_info':'linkedin','skor_tes_awal':62.0,
    'jumlah_modul_selesai':6,'skor_kepuasan_kerja':69.3,
    'persentase_kenaikan_gaji':11.37,'jarak_rumah_ke_kantor_km':30.0,
    'kegiatan_ekstrakurikuler':'relawan','estimasi_gaji_bulanan_juta':17.89,
    'sertifikasi_it':'tidak ada',
}


def canonical(value, field=None):
    """Normalize precisely the same meaningful text variants as notebook cleaning."""
    if value is None: return None
    s = unicodedata.normalize('NFKC', str(value))
    s = ' '.join(s.strip().lower().split())
    if s in PLACEHOLDERS: return None
    if field=='ukuran_perusahaan' and s=='oct-49': return '10-49'
    return s


def category_options(field, schema):
    fld=next((f for f in schema['fields'] if f['name']==field),None)
    if fld is None or fld['kind']!='category': raise ValueError('Field bukan kategorikal: '+field)
    out={canonical(v,field) for v in fld['options']}
    out.discard(None)
    if field=='kode_kota':
        return sorted(out,key=lambda x: (int(x[1:]) if re.fullmatch(r'k\d+',x) else 10**12, x))
    special = {
        'status_kuliah':['tidak kuliah','kuliah paruh waktu','kuliah penuh waktu'],
        'jenis_kelamin':['laki-laki','perempuan','lainnya'],
        'pengalaman_relevan':['ada','tidak ada'],
        'pendidikan':['sd','sma','s1','s2','s3'],
        'jeda_pindah_kerja_thn':['belum pernah','1','2','3','4','>4'],
        'sertifikasi_it':['tidak ada'],
    }
    priority=special.get(field,[])
    return sorted(out,key=lambda x:(priority.index(x) if x in priority else 100, x))


def display_option(field, value):
    if value is None:return 'Pilih opsi (jika diketahui)'
    v=canonical(value,field)
    if field=='kode_kota': return v.upper()
    if field=='pendidikan': return v.upper()
    if field=='jurusan' and v=='stem':return 'STEM'
    if field=='tipe_perusahaan' and v=='lsm':return 'LSM'
    if field=='tipe_perusahaan' and v=='swasta (pt)':return 'Swasta (PT)'
    if field=='ukuran_perusahaan':
        return v.replace('10000+','10.000+').replace('1000-4999','1.000–4.999').replace('5000-9999','5.000–9.999').replace('500-999','500–999').replace('100-500','100–500').replace('50-99','50–99').replace('10-49','10–49') + ' orang'
    if field=='jeda_pindah_kerja_thn' and v in ('1','2','3','4','>4'):
        return f'{v} tahun'
    if field=='sumber_info' and v=='linkedin':return 'LinkedIn'
    return v.title()


def input_field_names(schema):
    return [f['name'] for f in schema['fields']]


def check_groups(schema):
    all_fields=[col for _,group in GROUPS for col in group]
    expected=input_field_names(schema)
    assert len(all_fields)==len(expected)==21
    assert len(set(all_fields))==21
    assert set(expected)==set(all_fields)
