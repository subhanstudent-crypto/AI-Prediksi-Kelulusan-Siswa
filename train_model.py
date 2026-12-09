import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_val_predict,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

EARLY_RAW_FEATURES = [
    "failures",
    "absences",
    "studytime",
    "schoolsup",
    "age",
    "health",
    "sex",
    "goout",
    "Walc",
    "freetime",
    "romantic",
    "activities",
    "Medu",
    "Fedu",
    "famrel",
]

MIDTERM_RAW_FEATURES = EARLY_RAW_FEATURES + ["G1", "G2"]

CATEGORICAL_FEATURES = ["schoolsup", "sex", "romantic", "activities"]


def find_dataset_path() -> Path:
    candidates = [
        Path("dataset/student-mat.csv"),
        Path("student-mat.csv"),
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(
        "File 'student-mat.csv' tidak ditemukan di folder 'dataset/' maupun folder utama."
    )


def load_dataset() -> pd.DataFrame:
    path = find_dataset_path()
    df = pd.read_csv(path, sep=None, engine="python")
    df.columns = [c.strip() for c in df.columns]
    return df


def engineer_features(df: pd.DataFrame, include_grades: bool = False) -> pd.DataFrame:
    """Membuat fitur turunan berbasis domain pendidikan."""
    data = df.copy()
    num_cols = [
        "failures",
        "absences",
        "studytime",
        "age",
        "health",
        "goout",
        "Walc",
        "freetime",
        "Medu",
        "Fedu",
        "famrel",
    ]
    if include_grades:
        num_cols = num_cols + ["G1", "G2"]

    for col in num_cols:
        data[col] = pd.to_numeric(data[col], errors="coerce")

    for col in CATEGORICAL_FEATURES:
        if col in data.columns:
            data[col] = data[col].astype(str).str.strip()
            if col == "sex":
                data[col] = data[col].str.upper()
            else:
                data[col] = data[col].str.lower()

    # Feature engineering umum
    data["parent_edu"] = data["Medu"] + data["Fedu"]
    data["social_index"] = data["goout"] + data["Walc"]
    data["absence_per_study"] = (data["absences"] / (data["studytime"] + 1.0)).round(3)
    data["has_failure"] = (data["failures"] > 0).astype(int)

    # Feature engineering khusus mode tengah semester
    if include_grades:
        data["avg_grade"] = ((data["G1"] + data["G2"]) / 2.0).round(2)
        data["grade_trend"] = data["G2"] - data["G1"]

    return data


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    cat_cols = [c for c in CATEGORICAL_FEATURES if c in X.columns]
    num_cols = [c for c in X.columns if c not in cat_cols]

    num_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "ohe",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, num_cols),
            ("cat", cat_pipe, cat_cols),
        ]
    )


def tune_threshold_oof(
    pipeline: Pipeline, X_train: pd.DataFrame, y_train: pd.Series, cv: StratifiedKFold
) -> float:
    """Mencari threshold keputusan optimal hanya dari Out-of-Fold data latih (anti leakage)."""
    oof_proba = cross_val_predict(
        pipeline, X_train, y_train, cv=cv, method="predict_proba"
    )[:, 1]

    best_thresh = 0.50
    best_score = -1.0
    best_recall_fail = -1.0

    for thresh in np.arange(0.30, 0.71, 0.01):
        preds = (oof_proba >= thresh).astype(int)
        macro_f1 = f1_score(y_train, preds, average="macro", zero_division=0)
        recall_fail = recall_score(y_train, preds, pos_label=0, zero_division=0)

        # Prioritaskan Macro F1 terbaik; jika seri, pilih yang lebih sensitif menangkap risiko gagal
        if (macro_f1 > best_score + 1e-4) or (
            abs(macro_f1 - best_score) <= 1e-4 and recall_fail > best_recall_fail
        ):
            best_score = macro_f1
            best_recall_fail = recall_fail
            best_thresh = float(round(thresh, 2))

    return best_thresh


def train_single_mode(
    df: pd.DataFrame,
    y: pd.Series,
    raw_features: list[str],
    include_grades: bool,
    mode_meta: dict,
) -> dict:
    X_raw = df[raw_features].copy()
    X_feat = engineer_features(X_raw, include_grades=include_grades)

    X_train, X_test, y_train, y_test = train_test_split(
        X_feat, y, test_size=0.20, random_state=42, stratify=y
    )

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    preprocessor = build_preprocessor(X_train)

    # 1. Baseline DummyClassifier (tebak kelas mayoritas)
    dummy = DummyClassifier(strategy="most_frequent")
    dummy.fit(X_train, y_train)
    dummy_pred = dummy.predict(X_test)
    baseline_metrics = {
        "accuracy": float(accuracy_score(y_test, dummy_pred)),
        "macro_f1": float(f1_score(y_test, dummy_pred, average="macro", zero_division=0)),
        "recall_tidak_lulus": float(
            recall_score(y_test, dummy_pred, pos_label=0, zero_division=0)
        ),
        "recall_lulus": float(
            recall_score(y_test, dummy_pred, pos_label=1, zero_division=0)
        ),
    }

    # 2. Kandidat model dengan class_weight="balanced" + GridSearchCV
    candidates = {
        "LogisticRegression": (
            LogisticRegression(
                max_iter=1000, class_weight="balanced", random_state=42
            ),
            {"clf__C": [0.1, 0.5, 1.0, 2.0]},
        ),
        "RandomForest": (
            RandomForestClassifier(class_weight="balanced", random_state=42),
            {
                "clf__n_estimators": [150, 250],
                "clf__max_depth": [4, 6, 8, None],
                "clf__min_samples_leaf": [2, 4],
            },
        ),
        "HistGradientBoosting": (
            HistGradientBoostingClassifier(
                class_weight="balanced", random_state=42
            ),
            {
                "clf__max_depth": [3, 5],
                "clf__learning_rate": [0.05, 0.1],
                "clf__max_iter": [100, 150],
            },
        ),
    }

    cv_results = []
    best_model_name = ""
    best_estimator = None
    best_cv_f1 = -1.0
    best_params = {}

    for name, (clf, param_grid) in candidates.items():
        pipe = Pipeline(steps=[("prep", preprocessor), ("clf", clf)])
        search = GridSearchCV(
            estimator=pipe,
            param_grid=param_grid,
            scoring={"macro_f1": "f1_macro", "accuracy": "accuracy"},
            refit="macro_f1",
            cv=skf,
            n_jobs=-1,
        )
        search.fit(X_train, y_train)

        idx = search.best_index_
        mean_f1 = float(search.cv_results_["mean_test_macro_f1"][idx])
        std_f1 = float(search.cv_results_["std_test_macro_f1"][idx])
        mean_acc = float(search.cv_results_["mean_test_accuracy"][idx])

        cv_results.append(
            {
                "model": name,
                "cv_accuracy": round(mean_acc, 4),
                "cv_macro_f1": round(mean_f1, 4),
                "cv_macro_f1_std": round(std_f1, 4),
                "best_params": {
                    k.replace("clf__", ""): v for k, v in search.best_params_.items()
                },
            }
        )

        if mean_f1 > best_cv_f1:
            best_cv_f1 = mean_f1
            best_model_name = name
            best_estimator = search.best_estimator_
            best_params = {
                k.replace("clf__", ""): v for k, v in search.best_params_.items()
            }

    # 3. Threshold tuning via Out-of-Fold (hanya di X_train)
    best_threshold = tune_threshold_oof(best_estimator, X_train, y_train, skf)

    # 4. Evaluasi jujur di data uji (20% unseen data)
    y_proba = best_estimator.predict_proba(X_test)[:, 1]
    y_pred = (y_proba >= best_threshold).astype(int)
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])

    test_metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "macro_f1": float(f1_score(y_test, y_pred, average="macro", zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, y_proba)),
        "precision_tidak_lulus": float(
            precision_score(y_test, y_pred, pos_label=0, zero_division=0)
        ),
        "recall_tidak_lulus": float(
            recall_score(y_test, y_pred, pos_label=0, zero_division=0)
        ),
        "f1_tidak_lulus": float(
            f1_score(y_test, y_pred, pos_label=0, zero_division=0)
        ),
        "precision_lulus": float(
            precision_score(y_test, y_pred, pos_label=1, zero_division=0)
        ),
        "recall_lulus": float(
            recall_score(y_test, y_pred, pos_label=1, zero_division=0)
        ),
        "f1_lulus": float(f1_score(y_test, y_pred, pos_label=1, zero_division=0)),
    }

    # 5. Permutation Importance (konsisten untuk semua algoritma)
    perm = permutation_importance(
        best_estimator,
        X_train,
        y_train,
        n_repeats=15,
        random_state=42,
        scoring="f1_macro",
    )
    raw_imp = np.maximum(perm.importances_mean, 0.0)
    total_imp = float(raw_imp.sum())
    feature_importance = []
    for feat, val in zip(X_train.columns, raw_imp):
        pct = (float(val) / total_imp * 100.0) if total_imp > 0 else 0.0
        feature_importance.append(
            {"feature": feat, "importance_pct": round(pct, 2)}
        )
    feature_importance.sort(key=lambda x: x["importance_pct"], reverse=True)

    return {
        **mode_meta,
        "include_grades": include_grades,
        "raw_features": raw_features,
        "all_features": list(X_train.columns),
        "best_model_name": best_model_name,
        "best_params": best_params,
        "threshold": best_threshold,
        "pipeline": best_estimator,
        "cv_results": sorted(cv_results, key=lambda x: x["cv_macro_f1"], reverse=True),
        "baseline_metrics": baseline_metrics,
        "test_metrics": test_metrics,
        "confusion_matrix": cm.tolist(),  # [[TN, FP], [FN, TP]]
        "feature_importance": feature_importance,
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
    }


def main():
    df = load_dataset()
    y = (df["G3"] >= 10).astype(int)

    print("=" * 65)
    print("PELATIHAN MODEL AI PREDIKSI KELULUSAN SISWA (V2 — DUAL MODE)")
    print("=" * 65)
    print(f"Total data: {len(df)} siswa | Lulus: {int(y.sum())} | Tidak Lulus: {int((y == 0).sum())}\n")

    early_result = train_single_mode(
        df=df,
        y=y,
        raw_features=EARLY_RAW_FEATURES,
        include_grades=False,
        mode_meta={
            "key": "early",
            "name": "Deteksi Dini (Awal Semester)",
            "short_name": "Deteksi Dini",
            "description": (
                "Memprediksi risiko kelulusan sebelum nilai ujian keluar "
                "(15 fitur perilaku & latar belakang + 4 fitur rekayasa, bebas data leakage)."
            ),
        },
    )

    midterm_result = train_single_mode(
        df=df,
        y=y,
        raw_features=MIDTERM_RAW_FEATURES,
        include_grades=True,
        mode_meta={
            "key": "midterm",
            "name": "Monitoring Tengah Semester (+ G1 & G2)",
            "short_name": "Tengah Semester",
            "description": (
                "Memprediksi kelulusan akhir setelah nilai ujian periode 1 (G1) "
                "dan periode 2 (G2) tersedia untuk intervensi menjelang ujian akhir."
            ),
        },
    )

    bundle = {
        "version": "2.0",
        "dataset_summary": {
            "total_students": int(len(df)),
            "pass_count": int(y.sum()),
            "fail_count": int((y == 0).sum()),
            "pass_rate": round(float(y.mean() * 100), 2),
            "avg_g3": round(float(df["G3"].mean()), 2),
        },
        "modes": {
            "early": early_result,
            "midterm": midterm_result,
        },
    }

    joblib.dump(bundle, "model_ai.pkl")

    # Simpan ringkasan metrik ke JSON untuk laporan & dokumentasi
    Path("reports").mkdir(exist_ok=True)
    summary_json = {
        "version": bundle["version"],
        "dataset_summary": bundle["dataset_summary"],
        "modes": {
            k: {mk: mv for mk, mv in v.items() if mk != "pipeline"}
            for k, v in bundle["modes"].items()
        },
    }
    with open("reports/metrics_v2.json", "w", encoding="utf-8") as f:
        json.dump(summary_json, f, indent=2, ensure_ascii=False)

    # Cetak ringkasan hasil di terminal
    for key in ["early", "midterm"]:
        m = bundle["modes"][key]
        tm = m["test_metrics"]
        bm = m["baseline_metrics"]
        cm = m["confusion_matrix"]
        print(f"--- {m['name']} ---")
        print(f"Model Terbaik   : {m['best_model_name']} | Threshold OOF: {m['threshold']:.2f}")
        print(
            f"Baseline Dummy  : Acc {bm['accuracy']*100:.2f}% | "
            f"Macro F1 {bm['macro_f1']*100:.2f}% | Recall Tidak Lulus {bm['recall_tidak_lulus']*100:.2f}%"
        )
        print(
            f"Hasil Uji Model : Acc {tm['accuracy']*100:.2f}% | "
            f"Macro F1 {tm['macro_f1']*100:.2f}% | ROC-AUC {tm['roc_auc']:.3f}"
        )
        print(
            f"Deteksi Risiko  : Recall Tidak Lulus {tm['recall_tidak_lulus']*100:.2f}% | "
            f"Recall Lulus {tm['recall_lulus']*100:.2f}%"
        )
        print(
            f"Confusion Matrix: TN={cm[0][0]}, FP={cm[0][1]}, FN={cm[1][0]}, TP={cm[1][1]}\n"
        )

    print("Berhasil disimpan ke 'model_ai.pkl' dan 'reports/metrics_v2.json'!")


if __name__ == "__main__":
    main()