import json
import io
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

# =========================
# 1. PENGATURAN APLIKASI & LOKASI
# =========================
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "dataset" / "student-mat.csv"
MODEL_PATH = BASE_DIR / "model_ai.pkl"
REPORT_PATH = BASE_DIR / "reports" / "evaluation.json"
CM_PATH = BASE_DIR / "reports" / "confusion_matrix.csv"
FI_PATH = BASE_DIR / "reports" / "feature_importance.csv"
CSS_PATH = BASE_DIR / "style.css"

st.set_page_config(
    page_title="AI Prediksi Kelulusan",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Memuat CSS eksternal jika berkas tersedia
if CSS_PATH.exists():
    with open(CSS_PATH, "r", encoding="utf-8") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# =========================
# 2. MEMUAT MODEL & DATA EVALUASI
# =========================
@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

if not MODEL_PATH.exists():
    st.error(
        "File model (`model_ai.pkl`) belum ditemukan. "
        "Jalankan `python train_model.py` di terminal terlebih dahulu untuk melatih model."
    )
    st.stop()

try:
    model = load_model()
except Exception as e:
    st.error(f"Model AI gagal dimuat: {e}")
    st.stop()

report = {}
if REPORT_PATH.exists():
    try:
        with open(REPORT_PATH, "r", encoding="utf-8") as file:
            report = json.load(file)
    except (OSError, json.JSONDecodeError):
        report = {}

accuracy = report.get("accuracy")
f1_macro = report.get("f1_macro")
roc_auc = report.get("roc_auc")
model_name = report.get("model_name", "Tidak diketahui")
trained_at = report.get("trained_at")
n_features = report.get("n_features", len(getattr(model, "feature_names_in_", [])))
fi_method = report.get("feature_importance_method")
fs_note = report.get("feature_selection_note")
cv_results = report.get("cv_results", {})
clf_report = report.get("classification_report", {})

@st.cache_data
def load_dataset():
    if not DATA_PATH.exists():
        return None
    try:
        df_raw = pd.read_csv(DATA_PATH, sep=";")
        if "G3" not in df_raw.columns or df_raw.empty:
            return None
        df_raw["target"] = (df_raw["G3"] >= 10).astype(int)
        df_raw["Status Kelulusan"] = df_raw["target"].map({0: "Tidak Lulus", 1: "Lulus"})
        return df_raw
    except Exception:
        return None

# =========================
# 3. SIDEBAR NAVIGASI
# =========================
st.sidebar.title("🎓 AI Prediksi Kelulusan")
menu = st.sidebar.radio(
    "Navigasi",
    ["🏠 Prediksi", "📈 Analisis Data", "📊 Evaluasi Model", "📄 Prediksi Batch"],
    label_visibility="collapsed"
)

st.sidebar.markdown("---")
st.sidebar.caption(
    "Proyek demonstrasi Machine Learning. "
    "Hasil prediksi bukan keputusan resmi."
)

# =========================
# UTILITAS
# =========================
KOLOM_INDO = {
    "age": "Umur",
    "Medu": "Pendidikan Ibu",
    "Fedu": "Pendidikan Ayah",
    "studytime": "Waktu Belajar",
    "failures": "Kegagalan Kelas",
    "absences": "Ketidakhadiran",
    "health": "Kesehatan",
    "famrel": "Hubungan Keluarga",
    "freetime": "Waktu Luang",
    "goout": "Frekuensi Keluar",
    "Walc": "Alkohol Akhir Pekan",
    "sex": "Jenis Kelamin",
    "schoolsup": "Dukungan Sekolah",
    "activities": "Ekstrakurikuler",
    "romantic": "Hubungan Romantik"
}

FITUR_NUMERIK_15 = [
    "age", "Medu", "Fedu", "studytime", "failures",
    "absences", "health", "famrel", "freetime", "goout", "Walc"
]
FITUR_TERPILIH_15 = list(KOLOM_INDO.keys())

LABEL_NILAI = {
    "sex": {"F": "Perempuan", "M": "Laki-laki"},
    "schoolsup": {"yes": "Ya", "no": "Tidak"},
    "activities": {"yes": "Ya", "no": "Tidak"},
    "romantic": {"yes": "Ya", "no": "Tidak"},
    "Medu": {0: "0 - Tidak sekolah", 1: "1 - SD", 2: "2 - SMP", 3: "3 - SMA", 4: "4 - Perguruan tinggi"},
    "Fedu": {0: "0 - Tidak sekolah", 1: "1 - SD", 2: "2 - SMP", 3: "3 - SMA", 4: "4 - Perguruan tinggi"},
    "studytime": {1: "1 - < 2 jam", 2: "2 - 2–5 jam", 3: "3 - 5–10 jam", 4: "4 - > 10 jam"}
}

def kartu_prediksi(prediction, probability):
    pct = max(0, min(100, int(round(probability * 100))))
    if prediction == 1:
        card_cls = "pred-card pred-card-pass"
        fill_cls = "prob-fill-pass"
        title = "✅ Prediksi: Lulus"
    else:
        card_cls = "pred-card pred-card-fail"
        fill_cls = "prob-fill-fail"
        title = "⚠️ Prediksi: Tidak Lulus"

    st.markdown(f"""
    <div class="{card_cls}">
        <div class="pred-card-title">{title}</div>
        <div class="pred-card-sub">Peluang kelulusan: {probability:.1%}</div>
        <div class="prob-track">
            <div class="{fill_cls}" style="width: {pct}%;"></div>
        </div>
    </div>
    """, unsafe_allow_html=True)

def buat_template_batch(kolom_fitur):
    df_sumber = load_dataset()
    if df_sumber is not None and all(c in df_sumber.columns for c in kolom_fitur):
        return df_sumber[kolom_fitur].head(5).copy()

    contoh_default = pd.DataFrame([
        {"age": 17, "Medu": 4, "Fedu": 4, "studytime": 3, "failures": 0, "absences": 2, "health": 4, "famrel": 4, "freetime": 3, "goout": 2, "Walc": 1, "sex": "F", "schoolsup": "no", "activities": "yes", "romantic": "no"},
        {"age": 18, "Medu": 2, "Fedu": 1, "studytime": 1, "failures": 2, "absences": 14, "health": 3, "famrel": 3, "freetime": 4, "goout": 5, "Walc": 4, "sex": "M", "schoolsup": "no", "activities": "no", "romantic": "yes"},
        {"age": 16, "Medu": 3, "Fedu": 3, "studytime": 2, "failures": 0, "absences": 4, "health": 5, "famrel": 5, "freetime": 3, "goout": 3, "Walc": 2, "sex": "F", "schoolsup": "yes", "activities": "yes", "romantic": "no"},
    ])
    return contoh_default[kolom_fitur]

FITUR_KATEGORIKAL_15 = ["sex", "schoolsup", "activities", "romantic"]

BATAS_NUMERIK = {
    "age": (15, 25),
    "Medu": (0, 4),
    "Fedu": (0, 4),
    "studytime": (1, 4),
    "failures": (0, 4),
    "absences": (0, 93),
    "health": (1, 5),
    "famrel": (1, 5),
    "freetime": (1, 5),
    "goout": (1, 5),
    "Walc": (1, 5),
}

NILAI_KATEGORI_VALID = {
    "sex": {"F", "M"},
    "schoolsup": {"yes", "no"},
    "activities": {"yes", "no"},
    "romantic": {"yes", "no"},
}

def baca_csv_fleksibel(file_bytes):
    """Membaca CSV dengan deteksi otomatis pemisah koma (,) atau titik koma (;)."""
    if not file_bytes or not file_bytes.strip():
        raise ValueError("File CSV kosong dan tidak berisi data.")

    df = None
    pemisah = ","
    last_err = None

    for enc in ("utf-8-sig", "latin-1"):
        try:
            df_coba = pd.read_csv(io.BytesIO(file_bytes), sep=",", encoding=enc)
            if len(df_coba.columns) == 1 and ";" in str(df_coba.columns[0]):
                df_coba = pd.read_csv(io.BytesIO(file_bytes), sep=";", encoding=enc)
                pemisah = ";"
            df = df_coba
            break
        except UnicodeDecodeError as e:
            last_err = e
            continue

    if df is None:
        raise ValueError(f"Encoding file CSV tidak dapat dibaca: {last_err}")

    df.columns = df.columns.astype(str).str.strip()
    return df, pemisah

def bersihkan_dan_validasi_batch(batch_df, kolom_wajib):
    """Menormalisasi data batch dan mengumpulkan catatan peringatan jika ada anomali."""
    X_clean = batch_df[kolom_wajib].copy()
    peringatan = []

    for col in kolom_wajib:
        if col in FITUR_NUMERIK_15:
            kosong_awal = int(X_clean[col].isna().sum())
            konversi = pd.to_numeric(X_clean[col], errors="coerce")
            rusak_teks = int(konversi.isna().sum()) - kosong_awal
            X_clean[col] = konversi

            if rusak_teks > 0:
                peringatan.append(
                    f"Kolom **{col}** memiliki {rusak_teks} nilai non-angka "
                    "(diubah menjadi kosong dan diisi otomatis oleh imputer model)."
                )
            if kosong_awal > 0:
                peringatan.append(
                    f"Kolom **{col}** memiliki {kosong_awal} data kosong "
                    "(diisi otomatis dengan median data latih)."
                )

            if col in BATAS_NUMERIK:
                b_min, b_max = BATAS_NUMERIK[col]
                valid_num = X_clean[col].dropna()
                di_luar = int(((valid_num < b_min) | (valid_num > b_max)).sum())
                if di_luar > 0:
                    peringatan.append(
                        f"Kolom **{col}** memiliki {di_luar} nilai di luar rentang wajar ({b_min}–{b_max})."
                    )

        elif col in FITUR_KATEGORIKAL_15:
            seri = X_clean[col].astype("object")
            mask_ada = seri.notna()
            if col == "sex":
                seri.loc[mask_ada] = seri.loc[mask_ada].astype(str).str.strip().str.upper()
            else:
                seri.loc[mask_ada] = seri.loc[mask_ada].astype(str).str.strip().str.lower()

            seri = seri.replace("", float("nan"))
            X_clean[col] = seri

            kosong_akhir = int(X_clean[col].isna().sum())
            if kosong_akhir > 0:
                peringatan.append(
                    f"Kolom **{col}** memiliki {kosong_akhir} data kosong "
                    "(diisi otomatis dengan kategori paling sering)."
                )

            if col in NILAI_KATEGORI_VALID:
                nilai_valid = NILAI_KATEGORI_VALID[col]
                tak_dikenal = sorted(set(X_clean[col].dropna().unique()) - nilai_valid)
                if tak_dikenal:
                    peringatan.append(
                        f"Kolom **{col}** mengandung nilai tidak standar: {tak_dikenal} "
                        f"(nilai standar: {sorted(nilai_valid)})."
                    )

    return X_clean, peringatan

# =========================
# HALAMAN 1: PREDIKSI TUNGGAL
# =========================
if menu == "🏠 Prediksi":
    st.markdown(f"""
    <div class="hero">
        <span class="hero-badge">🎓 Binary Classification • {n_features} Fitur Terpilih</span>
        <h1>AI Prediksi Kelulusan Siswa</h1>
        <p>
            Sistem prediksi berbasis Machine Learning ({model_name}) untuk
            membantu deteksi dini potensi kelulusan siswa secara cepat dan terukur.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # Ringkasan model
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Status Model", "Aktif")
    with col2:
        st.metric("Akurasi Pengujian", f"{accuracy:.2%}" if accuracy is not None else "Belum tersedia")
    with col3:
        st.metric("ROC-AUC", f"{roc_auc:.3f}" if roc_auc is not None else "—")
    with col4:
        st.metric("Fitur Input", f"{n_features} fitur")

    st.info(
        "Catatan: aplikasi ini merupakan proyek demonstrasi berbasis dataset siswa di Portugal. "
        "Hasil prediksi bukan keputusan kelulusan resmi."
    )

    st.markdown("## 📝 Formulir Data Siswa")
    st.write("Masukkan 15 informasi utama siswa hasil seleksi fitur, kemudian tekan tombol prediksi.")

    with st.form("form_prediksi"):
        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown("#### 👤 Profil & Keluarga")
            age = st.number_input("Umur siswa", min_value=15, max_value=25, value=17)
            sex = st.selectbox("Jenis kelamin", ["F", "M"],
                format_func=lambda x: "Perempuan" if x == "F" else "Laki-laki")
            medu = st.selectbox("Pendidikan ibu", [0, 1, 2, 3, 4],
                format_func=lambda x: {0: "Tidak sekolah", 1: "SD", 2: "SMP", 3: "SMA", 4: "Perguruan tinggi"}[x])
            fedu = st.selectbox("Pendidikan ayah", [0, 1, 2, 3, 4],
                format_func=lambda x: {0: "Tidak sekolah", 1: "SD", 2: "SMP", 3: "SMA", 4: "Perguruan tinggi"}[x])
            famrel = st.slider("Hubungan keluarga (1–5)", 1, 5, 4)

        with col2:
            st.markdown("#### 📚 Akademik & Dukungan")
            studytime = st.selectbox("Waktu belajar per minggu", [1, 2, 3, 4],
                format_func=lambda x: {1: "< 2 jam", 2: "2–5 jam", 3: "5–10 jam", 4: "> 10 jam"}[x])
            failures = st.number_input("Kegagalan kelas sebelumnya", min_value=0, max_value=4, value=0)
            absences = st.number_input("Jumlah ketidakhadiran", min_value=0, max_value=93, value=0)
            schoolsup = st.selectbox("Dukungan sekolah", ["yes", "no"],
                format_func=lambda x: "Ya" if x == "yes" else "Tidak")
            activities = st.selectbox("Kegiatan ekstrakurikuler", ["yes", "no"],
                format_func=lambda x: "Ya" if x == "yes" else "Tidak")

        with col3:
            st.markdown("#### 🔄 Gaya Hidup & Kesehatan")
            freetime = st.slider("Waktu luang (1–5)", 1, 5, 3)
            goout = st.slider("Frekuensi keluar bersama teman (1–5)", 1, 5, 3)
            Walc = st.slider("Konsumsi alkohol akhir pekan (1–5)", 1, 5, 1)
            health = st.slider("Kondisi kesehatan (1–5)", 1, 5, 3)
            romantic = st.selectbox("Hubungan romantik", ["yes", "no"],
                format_func=lambda x: "Ya" if x == "yes" else "Tidak")

        submit = st.form_submit_button("🔍 Prediksi Kelulusan", use_container_width=True)

    if submit:
        input_data = pd.DataFrame([{
            "age": age,
            "Medu": medu,
            "Fedu": fedu,
            "studytime": studytime,
            "failures": failures,
            "absences": absences,
            "health": health,
            "famrel": famrel,
            "freetime": freetime,
            "goout": goout,
            "Walc": Walc,
            "sex": sex,
            "schoolsup": schoolsup,
            "activities": activities,
            "romantic": romantic
        }])
        try:
            if hasattr(model, "feature_names_in_"):
                input_data = input_data[list(model.feature_names_in_)]
            prediction = int(model.predict(input_data)[0])
            idx_lulus = list(model.classes_).index(1) if hasattr(model, "classes_") else 1
            probability = float(model.predict_proba(input_data)[0][idx_lulus])
            st.markdown("---")

            with st.container(border=True):
                st.markdown("## 📊 Hasil Prediksi")

                result_col, detail_col = st.columns([1, 2])
                with result_col:
                    kartu_prediksi(prediction, probability)

                    prob_data = pd.DataFrame({
                        "Kelas": ["Tidak Lulus", "Lulus"],
                        "Peluang (%)": [round((1 - probability) * 100, 1), round(probability * 100, 1)]
                    }).set_index("Kelas")
                    st.bar_chart(prob_data)

                with detail_col:
                    st.markdown("#### Ringkasan Data Siswa yang Dianalisis")
                    display_data = input_data.rename(columns=KOLOM_INDO)
                    st.dataframe(display_data, use_container_width=True, hide_index=True)

                    st.caption(
                        "Prediksi dibuat berdasarkan pola pada dataset latihan. "
                        "Model memiliki keterbatasan dan tidak boleh digunakan "
                        "sebagai satu-satunya dasar keputusan pendidikan."
                    )

        except Exception as e:
            st.error(f"Prediksi gagal dilakukan: {e}")

# =========================
# HALAMAN 2: ANALISIS DATA (EDA)
# =========================
elif menu == "📈 Analisis Data":
    st.markdown("# 📈 Eksplorasi & Analisis Dataset")
    st.caption(
        "Sumber data: UCI Student Performance (student-mat.csv, Portugal) • "
        "Aturan kelulusan: nilai akhir G3 ≥ 10 = Lulus."
    )

    df_eda = load_dataset()
    if df_eda is None:
        st.error(f"Dataset tidak ditemukan di: {DATA_PATH}")
    else:
        total_siswa = len(df_eda)
        n_lulus = int((df_eda["target"] == 1).sum())
        n_tidak_lulus = total_siswa - n_lulus
        rata_g3 = float(df_eda["G3"].mean())

        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Total Siswa", f"{total_siswa} siswa")
        with col2:
            st.metric("Lulus (G3 ≥ 10)", f"{n_lulus} ({n_lulus / total_siswa:.1%})")
        with col3:
            st.metric("Tidak Lulus (G3 < 10)", f"{n_tidak_lulus} ({n_tidak_lulus / total_siswa:.1%})")
        with col4:
            st.metric("Rata-rata Nilai G3", f"{rata_g3:.2f} / 20")

        st.markdown("## 📊 Distribusi Kelulusan & Nilai Akhir (G3)")
        c_kiri, c_kanan = st.columns(2)
        with c_kiri:
            st.markdown("#### Proporsi Status Kelulusan")
            dist_status = (
                df_eda["Status Kelulusan"]
                .value_counts()
                .rename_axis("Status")
                .to_frame("Jumlah Siswa")
            )
            st.bar_chart(dist_status)

        with c_kanan:
            st.markdown("#### Sebaran Nilai Akhir (G3)")
            dist_g3 = (
                df_eda["G3"]
                .value_counts()
                .sort_index()
                .rename_axis("Nilai G3")
                .to_frame("Jumlah Siswa")
            )
            st.bar_chart(dist_g3)

        st.markdown("## 🔎 Hubungan 15 Fitur Terpilih dengan Kelulusan")
        fitur_pilih = st.selectbox(
            "Pilih faktor yang ingin dianalisis:",
            FITUR_TERPILIH_15,
            index=FITUR_TERPILIH_15.index("failures"),
            format_func=lambda x: f"{KOLOM_INDO.get(x, x)} ({x})"
        )

        if fitur_pilih == "absences":
            grup = pd.cut(
                df_eda["absences"],
                bins=[-1, 0, 5, 10, 20, float("inf")],
                labels=["0 kali", "1–5 kali", "6–10 kali", "11–20 kali", "> 20 kali"]
            )
            ringkas = df_eda.groupby(grup, observed=False)["target"].agg(
                Total="count",
                Lulus="sum"
            )
            ringkas.index.name = "Kelompok Ketidakhadiran"
        else:
            seri = df_eda[fitur_pilih]
            if fitur_pilih in LABEL_NILAI:
                seri = seri.map(lambda v: LABEL_NILAI[fitur_pilih].get(v, v))
            ringkas = df_eda.groupby(seri, observed=False)["target"].agg(
                Total="count",
                Lulus="sum"
            )
            ringkas.index.name = KOLOM_INDO.get(fitur_pilih, fitur_pilih)

        ringkas["Tidak Lulus"] = ringkas["Total"] - ringkas["Lulus"]
        ringkas["Tingkat Kelulusan (%)"] = (
            ringkas["Lulus"].div(ringkas["Total"]).mul(100).fillna(0).round(1)
        )

        g_col, t_col = st.columns([3, 2])
        with g_col:
            st.markdown(f"#### Tingkat Kelulusan (%) berdasarkan {KOLOM_INDO.get(fitur_pilih, fitur_pilih)}")
            st.bar_chart(ringkas[["Tingkat Kelulusan (%)"]])
        with t_col:
            st.markdown("#### Rincian Jumlah Siswa")
            st.dataframe(ringkas, use_container_width=True)

        st.markdown("## ⚖️ Perbandingan Rata-rata Fitur Numerik (Lulus vs Tidak Lulus)")
        perbandingan = df_eda.groupby("Status Kelulusan")[FITUR_NUMERIK_15].mean().T.round(2)
        perbandingan.index = [f"{KOLOM_INDO.get(c, c)} ({c})" for c in perbandingan.index]
        perbandingan.index.name = "Fitur Numerik"
        if "Lulus" in perbandingan.columns and "Tidak Lulus" in perbandingan.columns:
            perbandingan["Selisih (Lulus - Tidak Lulus)"] = (
                perbandingan["Lulus"] - perbandingan["Tidak Lulus"]
            ).round(2)
        st.dataframe(perbandingan, use_container_width=True)

        with st.expander("📋 Lihat Pratinjau Dataset & Statistik Deskriptif (15 Fitur + G3)"):
            kolom_tampil = FITUR_TERPILIH_15 + ["G3", "Status Kelulusan"]
            st.markdown("**10 Baris Pertama:**")
            st.dataframe(df_eda[kolom_tampil].head(10), use_container_width=True, hide_index=True)
            st.markdown("**Statistik Deskriptif Fitur Numerik & G3:**")
            st.dataframe(
                df_eda[FITUR_NUMERIK_15 + ["G3"]].describe().round(2).T,
                use_container_width=True
            )

# =========================
# HALAMAN 3: EVALUASI MODEL
# =========================
elif menu == "📊 Evaluasi Model":
    st.markdown("# 📊 Evaluasi Model")
    st.caption(f"Model: **{model_name}**" + (f" • Dilatih: {trained_at}" if trained_at else ""))

    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Akurasi Pengujian", f"{accuracy:.2%}" if accuracy is not None else "—")
    with col2:
        st.metric("F1-Score (macro)", f"{f1_macro:.2%}" if f1_macro is not None else "—")
    with col3:
        st.metric("ROC-AUC", f"{roc_auc:.3f}" if roc_auc is not None else "—")

    st.markdown("## 🔄 Hasil Cross-Validation")
    if cv_results:
        cv_df = pd.DataFrame(cv_results).T
        cv_df.index.name = "Model"
        rename_map = {
            "mean_accuracy": "Akurasi Rata-rata",
            "std_accuracy": "Std Akurasi",
            "mean_f1_macro": "Macro F1 Rata-rata",
            "std_f1_macro": "Std Macro F1"
        }
        cv_df = cv_df.rename(columns=rename_map)
        for col in rename_map.values():
            if col in cv_df.columns:
                cv_df[col] = cv_df[col].map("{:.2%}".format)
        st.dataframe(cv_df, use_container_width=True)
    else:
        st.info("Data cross-validation belum tersedia.")

    st.markdown("## ⭐ Feature Importance (Faktor Paling Berpengaruh)")
    if fi_method or fs_note:
        info_parts = []
        if fi_method:
            info_parts.append(f"Metode: **{fi_method}**")
        if fs_note:
            info_parts.append(fs_note)
        st.caption(" • ".join(info_parts))

    if FI_PATH.exists():
        try:
            fi_df = pd.read_csv(FI_PATH)
            if fi_df.empty or not {"feature", "importance_pct"}.issubset(fi_df.columns):
                st.warning("Format file feature_importance.csv tidak lengkap. Jalankan ulang train_model.py.")
            else:
                fi_df["Faktor"] = fi_df["feature"].map(lambda x: f"{KOLOM_INDO.get(x, x)} ({x})")

                chart_df = (
                    fi_df.sort_values("importance_pct", ascending=True)
                    .set_index("Faktor")[["importance_pct"]]
                    .rename(columns={"importance_pct": "Kontribusi (%)"})
                )
                try:
                    st.bar_chart(chart_df, horizontal=True)
                except TypeError:
                    st.bar_chart(chart_df)

                kolom_fi = ["Faktor", "importance_pct"]
                if "perm_importance_f1" in fi_df.columns:
                    kolom_fi.append("perm_importance_f1")

                fi_display = fi_df[kolom_fi].rename(columns={
                    "importance_pct": "Kontribusi Gini (%)",
                    "perm_importance_f1": "Permutation F1 (Data Uji)"
                })
                st.dataframe(fi_display, use_container_width=True, hide_index=True)
        except Exception as e:
            st.warning(f"Gagal membaca data feature importance: {e}")
    else:
        st.info("Data feature importance belum tersedia. Jalankan train_model.py terlebih dahulu.")

    st.markdown("## 📋 Classification Report")
    if clf_report:
        rows = [
            {
                "Kelas": k,
                "Precision": f"{v.get('precision', 0):.2%}",
                "Recall": f"{v.get('recall', 0):.2%}",
                "F1-Score": f"{v.get('f1-score', 0):.2%}",
                "Jumlah Data (Support)": int(v.get("support", 0))
            }
            for k, v in clf_report.items() if isinstance(v, dict)
        ]
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    else:
        st.info("Laporan klasifikasi belum tersedia.")

    st.markdown("## 🔢 Confusion Matrix")
    if CM_PATH.exists():
        try:
            cm_df = pd.read_csv(CM_PATH, index_col=0)
            if cm_df.shape == (2, 2):
                tn = int(cm_df.iloc[0, 0])
                fp = int(cm_df.iloc[0, 1])
                fn = int(cm_df.iloc[1, 0])
                tp = int(cm_df.iloc[1, 1])

                st.markdown(f"""
                <div class="cm-grid">
                    <div class="cm-cell cm-tn">
                        <div class="cm-label">True Negative (TN) • Tepat</div>
                        <div class="cm-val">{tn} siswa</div>
                        <div class="cm-desc">Aktual <b>Tidak Lulus</b> & diprediksi <b>Tidak Lulus</b></div>
                    </div>
                    <div class="cm-cell cm-fp">
                        <div class="cm-label">False Positive (FP) • Meleset</div>
                        <div class="cm-val">{fp} siswa</div>
                        <div class="cm-desc">Aktual <b>Tidak Lulus</b> tapi diprediksi <b>Lulus</b></div>
                    </div>
                    <div class="cm-cell cm-fn">
                        <div class="cm-label">False Negative (FN) • Meleset</div>
                        <div class="cm-val">{fn} siswa</div>
                        <div class="cm-desc">Aktual <b>Lulus</b> tapi diprediksi <b>Tidak Lulus</b></div>
                    </div>
                    <div class="cm-cell cm-tp">
                        <div class="cm-label">True Positive (TP) • Tepat</div>
                        <div class="cm-val">{tp} siswa</div>
                        <div class="cm-desc">Aktual <b>Lulus</b> & diprediksi <b>Lulus</b></div>
                    </div>
                </div>
                """, unsafe_allow_html=True)

            with st.expander("Lihat Tabel Matriks Mentah"):
                st.dataframe(cm_df, use_container_width=True)
        except Exception as e:
            st.warning(f"Gagal membaca confusion matrix: {e}")
    else:
        st.info("Confusion matrix belum tersedia.")

# =========================
# HALAMAN 3: PREDIKSI BATCH
# =========================
else:
    st.markdown("# 📄 Prediksi Batch")
    st.write(
        "Unggah file CSV (pemisah koma `,` atau titik koma `;`) berisi banyak siswa sekaligus, "
        "lalu unduh hasil prediksinya."
    )

    kolom_wajib = list(getattr(model, "feature_names_in_", FITUR_TERPILIH_15))
    template_df = buat_template_batch(kolom_wajib)
    tpl_buffer = io.BytesIO()
    template_df.to_csv(tpl_buffer, index=False)

    t_col1, t_col2 = st.columns([2, 1])
    with t_col1:
        st.caption(f"CSV wajib memuat **{len(kolom_wajib)} kolom**: " + ", ".join(kolom_wajib))
    with t_col2:
        st.download_button(
            "⬇️ Unduh Template CSV (Contoh)",
            tpl_buffer.getvalue(),
            file_name="template_prediksi_siswa.csv",
            mime="text/csv",
            use_container_width=True
        )

    uploaded = st.file_uploader("Unggah CSV data siswa", type=["csv"])

    if uploaded is not None:
        try:
            batch_df, pemisah = baca_csv_fleksibel(uploaded.getvalue())

            if batch_df.empty:
                st.warning("File CSV tidak memiliki baris data siswa untuk diprediksi.")
            else:
                missing = [c for c in kolom_wajib if c not in batch_df.columns]
                if missing:
                    st.error(
                        f"Kolom yang belum ada di CSV ({len(missing)} kolom): {', '.join(missing)}. "
                        "Gunakan tombol Unduh Template CSV di atas sebagai acuan."
                    )
                else:
                    X_batch, peringatan = bersihkan_dan_validasi_batch(batch_df, kolom_wajib)

                    label_sep = "titik koma (;)" if pemisah == ";" else "koma (,)"
                    st.caption(
                        f"File terbaca dengan pemisah **{label_sep}** • "
                        f"Total **{len(batch_df)} baris** siap diprediksi."
                    )

                    if peringatan:
                        with st.expander(f"⚠️ Catatan Validasi Data ({len(peringatan)} temuan)", expanded=True):
                            for pesan in peringatan:
                                st.markdown(f"- {pesan}")

                    preds = model.predict(X_batch)
                    idx_lulus = list(model.classes_).index(1) if hasattr(model, "classes_") else 1
                    probs = model.predict_proba(X_batch)[:, idx_lulus]

                    hasil = batch_df.copy()
                    hasil["Prediksi"] = ["Lulus" if p == 1 else "Tidak Lulus" for p in preds]
                    hasil["Peluang Lulus"] = [f"{p:.1%}" for p in probs]

                    st.markdown("## 📊 Hasil Prediksi")

                    n_total = len(hasil)
                    n_lulus = int((preds == 1).sum())
                    n_tidak_lulus = n_total - n_lulus

                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("Jumlah Siswa", f"{n_total} siswa")
                    with col2:
                        st.metric("Prediksi Lulus", f"{n_lulus} ({n_lulus / n_total:.0%})")
                    with col3:
                        st.metric("Prediksi Tidak Lulus", f"{n_tidak_lulus} ({n_tidak_lulus / n_total:.0%})")

                    st.dataframe(hasil, use_container_width=True, hide_index=True)

                    buffer = io.BytesIO()
                    hasil.to_csv(buffer, index=False)
                    st.download_button(
                        "⬇️ Unduh Hasil Prediksi (CSV)",
                        buffer.getvalue(),
                        file_name="hasil_prediksi.csv",
                        mime="text/csv"
                    )
        except Exception as e:
            st.error(f"Gagal memproses CSV: {e}")

# =========================
# FOOTER
# =========================
st.markdown("---")
st.caption(
    "AI Prediksi Kelulusan Siswa | Proyek pembelajaran "
    "Machine Learning dan Streamlit"
)
