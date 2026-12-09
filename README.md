# 🎓 AI Prediksi Kelulusan Siswa (V2)

Aplikasi web interaktif berbasis **Python**, **Scikit-learn**, **Altair**, dan **Streamlit** untuk mendeteksi risiko dan memprediksi potensi kelulusan siswa secara *end-to-end*. Versi V2 menghadirkan arsitektur **Dual-Mode (Deteksi Dini & Monitoring Tengah Semester)**, *Feature Engineering*, penanganan *class imbalance*, *Out-of-Fold (OOF) Threshold Tuning*, serta antarmuka modern yang adaptif terhadap **Light Mode & Dark Mode** perangkat.

> ⚠️ **Catatan Penting & Batasan Proyek**  
> Model dilatih menggunakan dataset publik **UCI Student Performance (`student-mat.csv`)** dari dua sekolah menengah di Portugal (395 siswa). Aplikasi ini merupakan proyek demonstrasi akademik sebagai sistem peringatan dini (*early warning system*) — hasil prediksi **bukan** keputusan kelulusan resmi dan **belum tervalidasi** untuk kurikulum pendidikan di Indonesia.

---

## ✨ Fitur Utama Aplikasi

Aplikasi Streamlit (`app.py`) dirancang *mobile-friendly* dengan navigasi **4 tab utama** dan tema otomatis mengikuti pengaturan perangkat (*Adaptive Light/Dark Mode*):

1. **Prediksi Tunggal (Dual-Mode)**  
   - **Mode 1 — Deteksi Dini (Awal Semester):** Menggunakan 15 fitur profil, perilaku, dan keluarga tanpa nilai ujian (`G1`/`G2`) agar bebas *data leakage*.
   - **Mode 2 — Monitoring Tengah Semester:** Menambahkan nilai periode awal (`G1` & `G2`) untuk pemantauan akurasi tinggi menjelang ujian akhir.
   - Dilengkapi tombol **Preset 1-Klik** (*Profil Aman*, *Profil Berisiko*, *Reset Standar*), kartu hasil prediksi dengan *progress bar* & tingkat risiko, grafik probabilitas interaktif, **tabel ringkasan seluruh variabel yang dianalisis** (input utama + *feature engineering*), serta **Analisis Faktor & Rekomendasi Guru** otomatis.
2. **Analisis Data (EDA)**  
   Eksplorasi interaktif dataset `student-mat.csv`: 4 kartu KPI distribusi kelulusan, grafik tingkat kelulusan (%) per fitur terpilih, histogram sebaran nilai akhir (`G3`), dan tabel perbandingan rata-rata fitur numerik antara siswa Lulus vs Tidak Lulus.
3. **Evaluasi Model**  
   Transparansi performa model secara ilmiah: tabel benchmark **Baseline (`DummyClassifier`) vs Mode 1 vs Mode 2**, kartu KPI (*Accuracy*, *Macro F1-Score*, *Recall Tidak Lulus*, *ROC-AUC*, *Threshold OOF*), visualisasi **Confusion Matrix 2×2**, perbandingan 3 kandidat algoritma (5-Fold *Stratified CV*), serta grafik **Top 10 Permutation Feature Importance**.
4. **Prediksi Batch (CSV)**  
   Prediksi massal banyak siswa sekaligus untuk kedua mode, dilengkapi tombol **Unduh Contoh Template CSV (15 Siswa)**, deteksi otomatis pemisah koma (`,`) atau titik koma (`;`), filter khusus siswa berisiko tidak lulus, 4 kartu ringkasan hasil, dan unduh hasil prediksi `.csv`.

---

## 🖼️ Tampilan Aplikasi

### 1. Halaman Prediksi Tunggal (Form & Hasil Lengkap)
![Beranda dan Formulir Prediksi](screenshots/01_beranda_form.png)
![Hasil Prediksi dan Ringkasan Variabel](screenshots/02_hasil_prediksi.png)

### 2. Halaman Analisis Data (EDA)
![KPI dan Grafik Tingkat Kelulusan](screenshots/03_analisis_grafik.png)
![Sebaran Nilai G3 dan Perbandingan Fitur](screenshots/04_analisis_g3.png)

### 3. Halaman Evaluasi Model & Benchmark V2
![Benchmark dan Confusion Matrix](screenshots/05_evaluasi_benchmark.png)
![Cross-Validation dan Feature Importance](screenshots/06_evaluasi_cv_fitur.png)
(screenshot/07_evaluasi_cv.png)

### 4. Halaman Prediksi Batch (CSV)
![Prediksi Massal CSV](screenshots/08_batch_csv.png)

### 5. Tampilan Responsif Mobile
![Tampilan Mobile](screenshots/09_tampilan_mobile.jpeg)

<!-- Opsional: Hapus tanda komentar di bawah jika kamu menambahkan screenshot tema kebalikan
### 6. Tema Adaptif (Light & Dark Mode)
![Tema Adaptif](screenshots/09_tema_adaptif.png)
-->

---

## 📊 Dataset, Feature Engineering & Metodologi V2

- **Sumber Dataset:** UCI Machine Learning Repository — *Student Performance* (`dataset/student-mat.csv`).
- **Ukuran & Target:** 395 baris siswa (33 kolom asli). Target klasifikasi biner: `G3 >= 10` → **Lulus (1)** (~67%), `G3 < 10` → **Tidak Lulus (0)** (~33%).
- **Pembagian Data:** 80% data latih (316 siswa) dan 20% data uji (79 siswa) dengan *stratified split*.
- **Penanganan *Class Imbalance*:** Seluruh kandidat model dilatih dengan `class_weight="balanced"` dan diseleksi berdasarkan **Macro F1-Score** (bukan akurasi mentah).
- **Out-of-Fold (OOF) Threshold Tuning:** Ambang keputusan probabilitas dioptimasi hanya dari prediksi *cross-validation* data latih agar evaluasi pada data uji tetap 100% objektif.

### Fitur Input & Feature Engineering
- **15 Fitur Dasar (Mode 1 — Deteksi Dini):**
  - *11 Numerik:* `age`, `Medu`, `Fedu`, `studytime`, `failures`, `absences`, `health`, `famrel`, `freetime`, `goout`, `Walc`.
  - *4 Kategorikal:* `sex`, `schoolsup`, `activities`, `romantic`.
  - *4 Fitur Rekayasa:* `parent_edu` (`Medu + Fedu`), `social_index` (`goout + Walc`), `absence_per_study`, dan `has_failure`.
- **Tambahan Fitur (Mode 2 — Monitoring Tengah Semester):**
  - *2 Input Nilai:* `G1` (Nilai Periode 1), `G2` (Nilai Periode 2).
  - *2 Fitur Rekayasa:* `avg_grade` (rata-rata `G1` & `G2`) dan `grade_trend` (`G2 - G1`).

---

## 📈 Hasil Evaluasi Model V2 (Data Uji — 79 Siswa)

Perbandingan kinerja model terhadap *baseline* mayoritas (`DummyClassifier`) membuktikan peningkatan signifikan pada deteksi siswa berisiko (*Recall Tidak Lulus*) dan keseimbangan kelas (*Macro F1-Score*):

| Skenario | Model Terbaik | Threshold OOF | Akurasi Uji | Macro F1-Score | Recall Tidak Lulus | Recall Lulus | ROC-AUC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline (Tebak Lulus Terus)** | `DummyClassifier` | — | 67,09% | 40,15% | 0,00% | 100,00% | — |
| **Mode 1: Deteksi Dini (Tanpa G1/G2)** | `RandomForest` | 0,46 | **68,35%** | **63,02%** | **46,15%** | 79,25% | **0,668** |
| **Mode 2: Tengah Semester (+ G1 & G2)** | `RandomForest` | 0,35 | **87,34%** | **86,38%** | **92,31%** | 84,91% | **0,942** |

**Ringkasan Confusion Matrix Data Uji (79 Siswa):**
- **Mode 1 (Deteksi Dini):** `TN = 12` | `FP = 14` | `FN = 11` | `TP = 42`
- **Mode 2 (Monitoring Tengah Semester):** `TN = 24` | `FP = 2` | `FN = 8` | `TP = 45` *(24 dari 26 siswa berisiko berhasil terdeteksi)*

---

## 📁 Struktur Proyek

```text
├── app.py                        # Aplikasi web Streamlit V2 (CSS adaptif tertanam)
├── train_model.py                # Pipeline training V2 (Dual-Mode, OOF Tuning, Evaluasi)
├── model_ai.pkl                  # Bundle model terlatih V2 (Mode 1 & Mode 2)
├── requirements.txt              # Daftar dependensi Python
├── .gitignore                    # Daftar file/folder lokal yang diabaikan Git
├── README.md                     # Dokumentasi utama proyek
├── library.ipynb                 # Notebook eksperimen data sintetis (terisolasi)
├── dataset/
│   └── student-mat.csv           # Dataset UCI Student Performance
├── reports/
│   └── metrics_v2.json           # Laporan metrik evaluasi aktual V2
└── screenshots/
    ├── 01_beranda_form.png
    ├── 02_hasil_prediksi.png
    ├── 03_analisis_grafik.png
    ├── 04_analisis_g3.png
    ├── 05_evaluasi_benchmark.png
    ├── 06_evaluasi_cv_fitur.png
    ├── 07_batch_csv.png
    └── 08_tampilan_mobile.png
```

---

## 🚀 Cara Menjalankan Secara Lokal

1. **Aktifkan virtual environment:**
   ```powershell
   # Windows (PowerShell)
   .\.venv\Scripts\Activate.ps1

   # macOS / Linux
   source .venv/bin/activate
   ```
2. **Install dependensi** *(jika belum terpasang)*:
   ```powershell
   pip install -r requirements.txt
   ```
3. **(Opsional) Latih ulang model V2:**
   ```powershell
   python train_model.py
   ```
4. **Jalankan aplikasi Streamlit:**
   ```powershell
   streamlit run app.py
   ```
   Buka di browser pada alamat `http://localhost:8501`.

---

## 🛠️ Teknologi & Library yang Digunakan

- **Python** — Bahasa pemrograman utama
- **Scikit-learn** — `Pipeline`, `ColumnTransformer`, `RandomForestClassifier`, `LogisticRegression`, `HistGradientBoostingClassifier`, `DummyClassifier`, `StratifiedKFold`, dan `permutation_importance`
- **Pandas & NumPy** — Pengolahan dataset, *feature engineering*, agregasi EDA, dan pemrosesan CSV batch
- **Altair** — Visualisasi grafik interaktif adaptif
- **Joblib** — Serialisasi bundle model V2 (`model_ai.pkl`)
- **Streamlit** — Antarmuka web interaktif, *adaptive theme*, dan *deployment*