## Aplikasi Streamlit untuk **Sistem Pendukung Keputusan Penentuan Prioritas Penanganan Gangguan Keamanan dan Kenyamanan pada Kawasan Keramaian Publik di Kota Palembang**.

**SPK ROC-TOPSIS**<br>
**Nama: Muhammad Fadilah**


## Fitur Aplikasi

- Metode yang digunakan, ROC (Rank Order Centroid) untuk pembobotan kriteria (atau bisa secara manual) dan TOPSIS (Technique for Order of Preference by Similarity to Ideal Solution) yang digunakan untuk perangkingan alternatif.
- Dashboard ringkasan sistem dan hasil prioritas.
- Halaman **Data Alternatif & Kriteria**.
- **Data Responden** memuat kalkulator ukuran sampel Lemeshow, input manual per responden, input manual berbentuk tabel, unggah CSV/XLSX, pratinjau, validasi, dan penyimpanan SQLite.
- **Konfigurasi SPK** menyediakan CRUD kriteria, alternatif, bobot ROC, dan bobot Manual.
- **Perhitungan TOPSIS** memuat tab Agregasi Mean, Matriks Keputusan, Normalisasi, Normalisasi Terbobot, Solusi Ideal, serta Jarak & Preferensi.
- Analisis profil keamanan dan kenyamanan setiap kawasan.
- Analisis sensitivitas terhadap seluruh bobot kriteria.
- Laporan Excel lengkap dan Log Audit yang menyimpan maksimal lima snapshot perhitungan. Setiap log dapat diunduh atau dihapus satu per satu; semua log juga dapat dihapus sekaligus.


## Struktur folder
  
```text
SPK_ROC_TOPSIS/
├── .streamlit/
│   └── config.toml
├── assets/
├── core/
│   ├── aggregation.py
│   ├── criteria.py
│   ├── reporting.py
│   ├── sample_size.py
│   ├── sensitivity.py
│   ├── topsis.py
│   ├── validation.py
│   └── weighting.py
├── data/
│   ├── README.md
│   └── template_kuesioner.csv
├── database/
│   └── db.py
├── tests/
│   ├── test_core.py
│   └── test_database.py
├── app.py
├── requirements.txt
└── run_windows.bat
```

Database `data/roc_topsis.db` dibuat otomatis ketika aplikasi pertama kali dijalankan dan tidak disertakan sebagai file database berisi data.


## Cara menjalankannya di terminal
```bash
py -3 -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```


## Format data responden
Formulir Input atau Upload data dapat digunakan dengan mendownload template yang telah disediakan atau menginputkan secara manual.
