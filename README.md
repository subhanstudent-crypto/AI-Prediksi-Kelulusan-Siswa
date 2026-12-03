# 🎓 AI Prediksi Kelulusan Siswa

Aplikasi web interaktif berbasis **Python**, **Scikit-learn**, dan **Streamlit** untuk memprediksi potensi kelulusan siswa menggunakan model klasifikasi biner (*Random Forest*). Proyek ini dirancang sebagai demonstrasi alur kerja *Machine Learning* end-to-end: mulai dari prapemrosesan tanpa *data leakage*, perbandingan algoritma dengan *Cross-Validation*, seleksi fitur berbasis *Feature Importance*, hingga validasi input pada aplikasi web.

> ⚠️ **Catatan Penting & Batasan Proyek**  
> Model dilatih menggunakan dataset publik **UCI Student Performance (`student-mat.csv`)** yang berasal dari dua sekolah menengah di Portugal (395 siswa). Aplikasi ini merupakan proyek demonstrasi akademik — hasil prediksi **bukan** keputusan kelulusan resmi dan **belum tervalidasi** untuk sistem pendidikan siswa di Indonesia.

---

## ✨ Fitur Utama Aplikasi

Aplikasi Streamlit (`app.py`) terdiri dari **4 modul utama**:

1. **🏠 Prediksi Tunggal**  
   Formulir ringkas berisi **15 fitur utama** siswa (dibagi menjadi Profil & Keluarga, Akademik & Dukungan, serta Gaya Hidup & Kesehatan). Menampilkan status prediksi (*Lulus* / *Tidak Lulus*), kartu probabilitas dengan *progress bar*, grafik peluang, dan ringkasan data yang dianalisis.
2. **📈 Analisis Data (EDA)**  
   Eksplorasi interaktif dataset `student-mat.csv`: ringkasan distribusi kelulusan, sebaran nilai akhir (`G3`), grafik tingkat kelulusan (%) untuk masing-masing dari 15 fitur terpilih, perbandingan rata-rata fitur numerik antara siswa Lulus vs Tidak Lulus, serta pratinjau data dan statistik deskriptif.
3. **📊 Evaluasi Model**  
   Menampilkan transparansi kinerja model secara lengkap: metrik uji (*Accuracy*, *Macro F1-Score*, *ROC-AUC*), tabel 5-Fold *Cross-Validation*, grafik & tabel *Feature Importance* (Gini & Permutation F1), *Classification Report*, serta visualisasi **Confusion Matrix 2×2** berwarna (`TN`, `FP`, `FN`, `TP`).
4. **📄 Prediksi Batch (CSV)**  
   Memprediksi banyak data siswa sekaligus lewat unggah file CSV, dilengkapi tombol **Unduh Template CSV**, deteksi pemisah koma (`,`) atau titik koma (`;`) secara otomatis, normalisasi huruf/spasi, catatan validasi data kosong/anomali, serta ekspor hasil prediksi ke file CSV.

---

## 🖼️ Tampilan Aplikasi

### 1. Halaman Prediksi Tunggal
![Prediksi Tunggal 1](screenshots/pred-1.png)
![Prediksi Tunggal 2](screenshots/pred-2.png)
![Prediksi Tunggal 3](screenshots/pred-3.png)

### 2. Halaman Analisis Data (EDA)
![Analisis Data 1](screenshots/ad-1.png)
![Analisis Data 2](screenshots/ad-2.png)
![Analisis Data 3](screenshots/ad-3.png)
![Analisis Data 4](screenshots/ad-4.png)

### 3. Halaman Evaluasi Model & Confusion Matrix
![Evaluasi Model 1](screenshots/evamo-1.png)
![Evaluasi Model 2](screenshots/evamo-2.png)

### 4. Halaman Prediksi Batch (CSV)
![Prediksi Batch](screenshots/pred-b.png)

## 📊 Dataset & Seleksi Fitur

- **Sumber Dataset:** UCI Machine Learning Repository — *Student Performance* (`dataset/student-mat.csv`).
- **Ukuran Data:** 395 baris siswa, 33 kolom asli.
- **Target Klasifikasi:** `G3 >= 10` → **Lulus (1)**, `G3 < 10` → **Tidak Lulus (0)**.
- **Pencegahan *Data Leakage*:** Kolom nilai periode sebelumnya (`G1`, `G2`) dan nilai akhir (`G3`) **tidak** dijadikan fitur input agar model benar-benar belajar dari faktor latar belakang, kebiasaan belajar, dan perilaku siswa.
- **Pembagian Data:** 80% data latih (316 siswa) dan 20% data uji (79 siswa) dengan *stratified split* (`random_state=42`).

### 15 Fitur Terpilih (Ambang Batas Gini Importance ≥ 3,0%)

Dari 25 fitur non-nilai awal, dilakukan seleksi fitur untuk memangkas *noise* dan menyederhanakan formulir input menjadi **15 fitur utama**:
- **11 Fitur Numerik:** `age`, `Medu`, `Fedu`, `studytime`, `failures`, `absences`, `health`, `famrel`, `freetime`, `goout`, `Walc`.
- **4 Fitur Kategorikal:** `sex`, `schoolsup`, `activities`, `romantic`.

**5 Faktor dengan Kontribusi Tertinggi (Gini Importance):**
1. `absences` (Ketidakhadiran) — **13,15%**
2. `failures` (Kegagalan Kelas Sebelumnya) — **12,82%**
3. `age` (Umur) — **8,03%**
4. `goout` (Frekuensi Keluar Bersama Teman) — **7,85%**
5. `health` (Kondisi Kesehatan) — **6,29%**

---

## 📈 Hasil Evaluasi Model (`RandomForestClassifier`)

Seleksi dari 25 fitur menjadi 15 fitur terbukti meningkatkan seluruh metrik utama model secara signifikan pada 5-Fold *Cross-Validation* maupun data uji:

| Metrik Evaluasi | Baseline (25 Fitur) | Model Final (15 Fitur) | Perubahan |
| :--- | :---: | :---: | :---: |
| **CV Mean Accuracy** | 70,58% | **72,78%** | +2,21% |
| **CV Mean Macro F1** | 59,43% | **65,10%** | +5,68% |
| **Test Accuracy** | 64,56% | **69,62%** | +5,06% |
| **Test Macro F1-Score** | 51,49% | **62,20%** | +10,71% |
| **Test ROC-AUC** | 0,626 | **0,638** | +0,012 |
| **Recall Kelas Tidak Lulus** | 19,23% | **38,46%** | +19,23% |
| **F1-Score Kelas Tidak Lulus** | 26,32% | **45,45%** | +19,14% |
| **F1-Score Kelas Lulus** | 76,67% | **78,95%** | +2,28% |

**Ringkasan Confusion Matrix Data Uji (79 Siswa):**
- **True Negative (TN):** 10 siswa (Aktual Tidak Lulus, diprediksi Tidak Lulus)
- **False Positive (FP):** 16 siswa (Aktual Tidak Lulus, diprediksi Lulus)
- **False Negative (FN):** 8 siswa (Aktual Lulus, diprediksi Tidak Lulus)
- **True Positive (TP):** 45 siswa (Aktual Lulus, diprediksi Lulus)

---

## 📁 Struktur Proyek

```text
├── app.py                        # Aplikasi web utama berbasis Streamlit
├── train_model.py                # Script pelatihan, seleksi model, dan evaluasi
├── style.css                     # Styling tema UI kustom untuk Streamlit
├── model_ai.pkl                  # Pipeline model RandomForest terlatih (15 fitur)
├── requirements.txt              # Daftar dependensi Python
├── .gitignore                    # Daftar file/folder lokal yang diabaikan Git
├── library.ipynb                 # Notebook eksperimen data sintetis (output terpisah)
├── dataset/
│   └── student-mat.csv           # Dataset UCI Student Performance
└── reports/
    ├── evaluation.json           # Laporan metrik evaluasi aktual
    ├── confusion_matrix.csv      # Data confusion matrix data uji
    └── feature_importance.csv    # Peringkat Gini & Permutation Feature Importance