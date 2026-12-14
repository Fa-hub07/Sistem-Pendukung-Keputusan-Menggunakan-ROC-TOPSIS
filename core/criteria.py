from __future__ import annotations
from copy import deepcopy

DEFAULT_CRITERIA = [
    {"code":"C1","name":"Tingkat Gangguan Keamanan dan Ketertiban","aspect":"Keamanan","description":"Menilai seberapa sering pengunjung menemukan atau menyaksikan gangguan keamanan dan ketertiban. Definisikan agar tidak menghitung ulang kejadian spesifik pada C2–C4."},
    {"code":"C2","name":"Pengalaman Mengalami Gangguan Verbal","aspect":"Keamanan","description":"Pengalaman gangguan verbal seperti penghinaan, ancaman, pelecehan verbal, catcalling, atau intimidasi melalui perkataan."},
    {"code":"C3","name":"Pengalaman Mengalami Gangguan Nonverbal atau Fisik","aspect":"Keamanan","description":"Pengalaman tindakan nonverbal/fisik seperti sentuhan tanpa persetujuan, dorongan, tarikan, tindakan agresif, atau intimidasi gestur."},
    {"code":"C4","name":"Pengalaman Mengalami Kejahatan terhadap Barang Pribadi","aspect":"Keamanan","description":"Pengalaman pencurian, pencopetan, perampasan, atau percobaan pencurian terhadap barang pribadi maupun kendaraan."},
    {"code":"C5","name":"Gangguan dari Aktivitas Pihak Tertentu","aspect":"Keamanan","description":"Gangguan dari aktivitas pihak tertentu yang disertai pemaksaan, intimidasi, atau tuntutan pembayaran yang mengganggu pengunjung."},
    {"code":"C6","name":"Tingkat Keamanan yang Dirasakan","aspect":"Keamanan","description":"Menilai sejauh mana pengunjung merasa aman ketika berada dan beraktivitas di kawasan tersebut."},
    {"code":"C7","name":"Keberadaan Petugas Keamanan","aspect":"Keamanan","description":"Menilai kemudahan pengunjung menemukan atau melihat petugas keamanan/ketertiban."},
    {"code":"C8","name":"Kondisi Penerangan Kawasan","aspect":"Keamanan","description":"Menilai kecukupan penerangan, khususnya ketika pengunjung beraktivitas pada sore atau malam hari."},
    {"code":"C9","name":"Visibilitas dan Keterbukaan Area","aspect":"Keamanan","description":"Menilai keterbukaan pandangan atau keberadaan bagian kawasan yang gelap, tersembunyi, dan sulit diawasi."},
    {"code":"C10","name":"Tingkat Kepadatan Pengunjung","aspect":"Kenyamanan","description":"Menilai apakah kepadatan pengunjung dan aktivitas mengganggu kenyamanan serta ruang gerak."},
    {"code":"C11","name":"Ketertiban Aktivitas Kawasan","aspect":"Kenyamanan","description":"Menilai keteraturan aktivitas pengunjung, pedagang, parkir, dan kegiatan lainnya."},
    {"code":"C12","name":"Kondisi Akses dan Jalur Pejalan Kaki","aspect":"Kenyamanan","description":"Menilai kemudahan dan kenyamanan pengunjung berjalan serta berpindah tempat."},
    {"code":"C13","name":"Kebersihan Kawasan","aspect":"Kenyamanan","description":"Menilai kebersihan lingkungan, termasuk sampah, bau tidak sedap, dan kebersihan area publik."},
    {"code":"C14","name":"Ketersediaan dan Kondisi Fasilitas Umum","aspect":"Kenyamanan","description":"Menilai ketersediaan dan kelayakan fasilitas umum yang dapat digunakan pengunjung."},
    {"code":"C15","name":"Tingkat Kenyamanan Kawasan","aspect":"Kenyamanan","description":"Penilaian umum kenyamanan pengunjung. Kriteria ini berpotensi tumpang tindih dengan indikator kenyamanan spesifik dan perlu validasi."},
    {"code":"C16","name":"Tingkat Kebisingan Kawasan","aspect":"Kenyamanan","description":"Menilai gangguan suara dari kendaraan, perdagangan, musik, atau aktivitas lain."},
    {"code":"C17","name":"Ketersediaan Area Istirahat dan Tempat Berteduh","aspect":"Kenyamanan","description":"Menilai ketersediaan tempat duduk, ruang istirahat, pepohonan, atau tempat berteduh."},
    {"code":"C18","name":"Aksesibilitas bagi Seluruh Pengunjung","aspect":"Kenyamanan","description":"Menilai kemudahan akses bagi berbagai kelompok, termasuk anak-anak, lansia, dan penyandang disabilitas."},
]

DEFAULT_ALTERNATIVES = [
    {"code":"A1","name":"Kawasan Kambang Iwak"},
    {"code":"A2","name":"Kawasan Jalan Jenderal Sudirman (Pedestrian)"},
    {"code":"A3","name":"Kawasan Pasar 16"},
]

# Urutan default, bukan pengganti hasil penilaian pakar.
DEFAULT_ROC_ORDER = ["C3","C4","C2","C1","C5","C6","C9","C8","C7","C15","C11","C12","C10","C18","C14","C13","C17","C16"]


def default_config() -> dict:
    criteria = deepcopy(DEFAULT_CRITERIA)
    alternatives = deepcopy(DEFAULT_ALTERNATIVES)
    return {
        "criteria": criteria,
        "alternatives": alternatives,
        "weight_method": "ROC",
        "roc_order": list(DEFAULT_ROC_ORDER),
        "manual_weights": {x["code"]: 1.0 for x in criteria},
    }


def codes_from_criteria(criteria: list[dict]) -> list[str]:
    return [str(x["code"]) for x in criteria]


def names_from_alternatives(alternatives: list[dict]) -> list[str]:
    return [str(x["name"]) for x in alternatives]
