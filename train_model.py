import numpy as np
import pandas as pd
import json
import joblib
import time
from pathlib import Path

from sklearn.model_selection import train_test_split, cross_validate, StratifiedKFold
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    roc_auc_score, f1_score
)


# Lokasi folder proyek
BASE_DIR = Path(__file__).resolve().parent

# Lokasi file dataset
DATA_PATH = BASE_DIR / "dataset" / "student-mat.csv"

# Lokasi penyimpanan model dan laporan
MODEL_PATH = BASE_DIR / "model_ai.pkl"
REPORT_DIR = BASE_DIR / "reports"


# Membaca dataset siswa
if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Dataset tidak ditemukan: {DATA_PATH}"
    )

df = pd.read_csv(DATA_PATH, sep=";")

# Menampilkan informasi dataset
print("Dataset berhasil dibaca!")
print("Jumlah baris dan kolom:", df.shape)
print("\nLima data pertama:")
print(df.head())

print("\nDaftar kolom:")
print(df.columns.tolist())


# Menentukan target kelulusan
df["target"] = (df["G3"] >= 10).astype(int)

# Mendefinisikan 15 fitur terpilih hasil Feature Selection (Gini >= 3.0%: 11 numerik + 4 kategorikal)
# 10 fitur yang dihapus: address, famsize, paid, famsup, Dalc, traveltime, higher, internet, school, Pstatus
numeric_features = [
    "age",
    "Medu",
    "Fedu",
    "studytime",
    "failures",
    "absences",
    "health",
    "famrel",
    "freetime",
    "goout",
    "Walc"
]

categorical_features = [
    "sex",
    "schoolsup",
    "activities",
    "romantic"
]

feature_columns = numeric_features + categorical_features

X = df[feature_columns]
y = df["target"]

print("\nJumlah data setiap kategori:")
print(y.value_counts().rename(index={
    0: "Tidak Lulus",
    1: "Lulus"
}))

print("\nJumlah fitur:", len(feature_columns))
print("Fitur angka:", numeric_features)
print("Fitur kategori:", categorical_features)
print("Data fitur:", X.shape)
print("Data target:", y.shape)


# Membagi data untuk pelatihan dan pengujian
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nPembagian data berhasil!")
print("Data pelatihan:", X_train.shape)
print("Data pengujian:", X_test.shape)


# Fungsi pembuat preprocessor agar tiap model memiliki instance preprocessing tersendiri
def buat_preprocessor():
    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])

    return ColumnTransformer(transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ])


print("\nFungsi pipeline pengolahan data siap digunakan!")

# =========================
# PERBANDINGAN BEBERAPA MODEL
# =========================
def buat_pipeline(classifier):
    return Pipeline(steps=[
        ("preprocessor", buat_preprocessor()),
        ("classifier", classifier)
    ])

kandidat_model = {
    "LogisticRegression": buat_pipeline(LogisticRegression(
        max_iter=1000,
        random_state=42
    )),
    "RandomForest": buat_pipeline(RandomForestClassifier(
        n_estimators=300,
        random_state=42
    )),
    "HistGradientBoosting": buat_pipeline(HistGradientBoostingClassifier(
        max_iter=100,
        learning_rate=0.1,
        random_state=42
    ))
}

# Cross-validation 5 fold untuk pembandingan yang adil (mencatat Accuracy & Macro F1)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scoring = {
    "accuracy": "accuracy",
    "f1_macro": "f1_macro"
}

print("\n=== PERBANDINGAN MODEL (5-Fold Cross-Validation) ===")
hasil_cv = {}
for nama, pipeline in kandidat_model.items():
    cv_scores = cross_validate(pipeline, X_train, y_train, cv=cv, scoring=scoring)
    hasil_cv[nama] = {
        "mean_accuracy": float(cv_scores["test_accuracy"].mean()),
        "std_accuracy": float(cv_scores["test_accuracy"].std()),
        "mean_f1_macro": float(cv_scores["test_f1_macro"].mean()),
        "std_f1_macro": float(cv_scores["test_f1_macro"].std()),
        "accuracy_scores": cv_scores["test_accuracy"].tolist(),
        "f1_macro_scores": cv_scores["test_f1_macro"].tolist()
    }
    print(
        f"{nama:22s} | Akurasi: {hasil_cv[nama]['mean_accuracy']:.2%} (+/- {hasil_cv[nama]['std_accuracy']:.2%}) "
        f"| Macro F1: {hasil_cv[nama]['mean_f1_macro']:.2%} (+/- {hasil_cv[nama]['std_f1_macro']:.2%})"
    )

# Memilih model terbaik berdasarkan rata-rata akurasi cross-validation
nama_terbaik = max(hasil_cv, key=lambda k: hasil_cv[k]["mean_accuracy"])
print(f"\nModel terbaik (berdasarkan rata-rata akurasi CV): {nama_terbaik}")

model = kandidat_model[nama_terbaik]

# Melatih model terbaik menggunakan data pelatihan
print("\nSedang melatih model AI...")

waktu_mulai = time.time()
model.fit(X_train, y_train)
waktu_latih = time.time() - waktu_mulai

print(f"Pelatihan model berhasil! ({waktu_latih:.1f} detik)")


# Menguji model pada data pengujian
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

# Menghitung metrik evaluasi
accuracy = accuracy_score(y_test, y_pred)

f1 = f1_score(
    y_test,
    y_pred,
    average="macro",
    zero_division=0
)

roc_auc = roc_auc_score(y_test, y_prob)

print("\n=== HASIL EVALUASI MODEL TERBAIK ===")
print(f"Model yang dipilih : {nama_terbaik}")
print(f"Akurasi model      : {accuracy:.2%}")
print(f"F1-score (macro)   : {f1:.2%}")
print(f"ROC-AUC            : {roc_auc:.3f}")

print("\nLaporan klasifikasi:")
print(classification_report(
    y_test,
    y_pred,
    labels=[0, 1],
    target_names=["Tidak Lulus", "Lulus"],
    zero_division=0
))

print("\nConfusion Matrix:")
cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
print(cm)


# Menghitung Feature Importance (Gini/Model + Permutation Importance Macro F1)
def hitung_feature_importance(model_pipeline, X_eval, y_eval, num_cols, cat_cols):
    preprocessor = model_pipeline.named_steps["preprocessor"]
    classifier = model_pipeline.named_steps["classifier"]

    # Memetakan kolom hasil One-Hot kembali ke 25 nama fitur asli
    onehot = preprocessor.named_transformers_["cat"].named_steps["onehot"]
    asal_fitur = list(num_cols)
    for col, kategori in zip(cat_cols, onehot.categories_):
        asal_fitur.extend([col] * len(kategori))

    if hasattr(classifier, "feature_importances_"):
        skor_mentah = classifier.feature_importances_
        metode = "Tree Feature Importance (Gini)"
        df_sementara = pd.DataFrame({
            "feature": asal_fitur,
            "importance": skor_mentah
        })
        fi_df = df_sementara.groupby("feature", as_index=False)["importance"].sum()
    elif hasattr(classifier, "coef_"):
        skor_mentah = np.abs(classifier.coef_[0])
        metode = "Absolute Logistic Coefficient"
        df_sementara = pd.DataFrame({
            "feature": asal_fitur,
            "importance": skor_mentah
        })
        fi_df = df_sementara.groupby("feature", as_index=False)["importance"].sum()
    else:
        perm_fallback = permutation_importance(
            model_pipeline,
            X_eval,
            y_eval,
            n_repeats=20,
            random_state=42,
            scoring="f1_macro"
        )
        metode = "Permutation Importance (Macro F1)"
        fi_df = pd.DataFrame({
            "feature": list(X_eval.columns),
            "importance": np.clip(perm_fallback.importances_mean, 0, None)
        })

    total = fi_df["importance"].sum()
    if total > 0:
        fi_df["importance"] = fi_df["importance"] / total

    fi_df["importance_pct"] = (fi_df["importance"] * 100).round(2)

    # Pembanding adil: seberapa besar Macro F1 turun saat fitur diacak di data uji
    perm = permutation_importance(
        model_pipeline,
        X_eval,
        y_eval,
        n_repeats=20,
        random_state=42,
        scoring="f1_macro"
    )
    perm_df = pd.DataFrame({
        "feature": list(X_eval.columns),
        "perm_importance_f1": perm.importances_mean.round(4)
    })

    fi_df = fi_df.merge(perm_df, on="feature", how="left")
    fi_df = fi_df.sort_values("importance", ascending=False).reset_index(drop=True)
    return fi_df, metode


fi_df, fi_method = hitung_feature_importance(
    model,
    X_test,
    y_test,
    numeric_features,
    categorical_features
)

print(f"\n=== PERINGKAT {len(feature_columns)} FITUR ({fi_method} & Permutation F1) ===")
for idx, row in fi_df.iterrows():
    print(
        f"{idx + 1:2d}. {row['feature']:12s} | Gini: {row['importance_pct']:5.2f}% "
        f"| Perm F1: {row['perm_importance_f1']:+.4f}"
    )


# Membuat folder laporan jika belum ada
REPORT_DIR.mkdir(parents=True, exist_ok=True)

# Menyimpan model AI
joblib.dump(model, MODEL_PATH)

# Menyimpan laporan evaluasi
evaluation = {
    "model_name": nama_terbaik,
    "trained_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    "n_features": len(feature_columns),
    "selected_features": feature_columns,
    "numeric_features": numeric_features,
    "categorical_features": categorical_features,
    "feature_selection_note": "Top 15 fitur terpilih berdasarkan ambang batas Gini Importance >= 3.0% dari 25 fitur awal",
    "accuracy": float(accuracy),
    "f1_macro": float(f1),
    "roc_auc": float(roc_auc),
    "feature_importance_method": fi_method,
    "cv_results": {
        nama: {
            "mean_accuracy": data["mean_accuracy"],
            "std_accuracy": data["std_accuracy"],
            "mean_f1_macro": data["mean_f1_macro"],
            "std_f1_macro": data["std_f1_macro"]
        }
        for nama, data in hasil_cv.items()
    },
    "classification_report": classification_report(
        y_test,
        y_pred,
        labels=[0, 1],
        target_names=["Tidak Lulus", "Lulus"],
        output_dict=True,
        zero_division=0
    )
}

with open(REPORT_DIR / "evaluation.json", "w", encoding="utf-8") as file:
    json.dump(evaluation, file, indent=4)

# Menyimpan confusion matrix ke CSV
cm_df = pd.DataFrame(
    cm,
    index=["Aktual Tidak Lulus", "Aktual Lulus"],
    columns=["Prediksi Tidak Lulus", "Prediksi Lulus"]
)

cm_df.to_csv(REPORT_DIR / "confusion_matrix.csv")

# Menyimpan feature importance ke CSV
fi_df.to_csv(REPORT_DIR / "feature_importance.csv", index=False)

print("\nModel berhasil disimpan di:", MODEL_PATH)
print("Laporan evaluasi berhasil disimpan di:", REPORT_DIR)
print("Feature importance berhasil disimpan di:", REPORT_DIR / "feature_importance.csv")