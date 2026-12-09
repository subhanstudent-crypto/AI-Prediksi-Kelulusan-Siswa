import io
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st


st.set_page_config(
    page_title="AI Prediksi Kelulusan Siswa",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="collapsed",
)


# Helper agar kompatibel di Streamlit versi lama maupun terbaru (>=1.50)
def _use_new_width() -> bool:
    try:
        parts = tuple(int(x) for x in st.__version__.split(".")[:2])
        return parts >= (1, 50)
    except Exception:
        return False


STRETCH_KW = {"width": "stretch"} if _use_new_width() else {"use_container_width": True}

CATEGORICAL_FEATURES = ["schoolsup", "sex", "romantic", "activities"]

FEATURE_LABELS = {
    "failures": "Riwayat Gagal Kelas",
    "absences": "Jumlah Absensi",
    "studytime": "Waktu Belajar Mingguan",
    "schoolsup": "Bimbingan Tambahan Sekolah",
    "age": "Usia Siswa",
    "health": "Kondisi Kesehatan",
    "sex": "Jenis Kelamin",
    "goout": "Frekuensi Keluar/Main",
    "Walc": "Konsumsi Alkohol Akhir Pekan",
    "freetime": "Waktu Luang",
    "romantic": "Status Berpacaran",
    "activities": "Ekstrakurikuler",
    "Medu": "Pendidikan Ibu",
    "Fedu": "Pendidikan Ayah",
    "famrel": "Keharmonisan Keluarga",
    "G1": "Nilai Ujian Periode 1 (G1)",
    "G2": "Nilai Ujian Periode 2 (G2)",
    "parent_edu": "Total Pendidikan Orang Tua (Rekayasa)",
    "social_index": "Indeks Gaya Hidup Sosial (Rekayasa)",
    "absence_per_study": "Rasio Absensi/Belajar (Rekayasa)",
    "has_failure": "Indikator Pernah Gagal (Rekayasa)",
    "avg_grade": "Rata-rata Nilai G1 & G2 (Rekayasa)",
    "grade_trend": "Tren Nilai G2 - G1 (Rekayasa)",
}

DEFAULT_INPUTS = {
    "failures": 0,
    "absences": 4,
    "studytime": 2,
    "schoolsup": "no",
    "age": 17,
    "health": 4,
    "sex": "F",
    "goout": 3,
    "Walc": 1,
    "freetime": 3,
    "romantic": "no",
    "activities": "yes",
    "Medu": 3,
    "Fedu": 3,
    "famrel": 4,
    "G1": 12,
    "G2": 13,
}

PRESET_AMAN = {
    "failures": 0,
    "absences": 2,
    "studytime": 3,
    "schoolsup": "no",
    "age": 16,
    "health": 4,
    "sex": "F",
    "goout": 2,
    "Walc": 1,
    "freetime": 3,
    "romantic": "no",
    "activities": "yes",
    "Medu": 4,
    "Fedu": 4,
    "famrel": 5,
    "G1": 15,
    "G2": 16,
}

PRESET_RISIKO = {
    "failures": 2,
    "absences": 18,
    "studytime": 1,
    "schoolsup": "yes",
    "age": 19,
    "health": 2,
    "sex": "M",
    "goout": 5,
    "Walc": 4,
    "freetime": 4,
    "romantic": "yes",
    "activities": "no",
    "Medu": 1,
    "Fedu": 1,
    "famrel": 2,
    "G1": 7,
    "G2": 6,
}

# Ikon SVG vektor tajam (adaptif mengikuti warna tema)
SVG_ICONS = {
    "grad": '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M22 10v6M2 10l10-5 10 5-10 5z"/><path d="M6 12v5c3 3 9 3 12 0v-5"/></svg>',
    "cpu": '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><rect x="4" y="4" width="16" height="16" rx="2"/><rect x="9" y="9" width="6" height="6"/><path d="M9 1v3M15 1v3M9 20v3M15 20v3M20 9h3M20 14h3M1 9h3M1 14h3"/></svg>',
    "target": '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><circle cx="12" cy="12" r="6"/><circle cx="12" cy="12" r="2"/></svg>',
    "shield": '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/><path d="m9 12 2 2 4-4"/></svg>',
    "trend": '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><polyline points="22 7 13.5 15.5 8.5 10.5 2 17"/><polyline points="16 7 22 7 22 13"/></svg>',
    "bulb": '<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M15 14c.2-1 .7-1.7 1.5-2.5 1-.9 1.5-2.2 1.5-3.5A6 6 0 0 0 6 8c0 1 .2 2.2 1.5 3.5.7.7 1.3 1.5 1.5 2.5"/><path d="M9 18h6"/><path d="M10 22h4"/></svg>',
    "table": '<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="3" width="18" height="18" rx="2"/><path d="M3 9h18M3 15h18M9 3v18"/></svg>',
    "chart": '<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><line x1="18" y1="20" x2="18" y2="10"/><line x1="12" y1="20" x2="12" y2="4"/><line x1="6" y1="20" x2="6" y2="14"/></svg>',
    "grid": '<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="3" width="7" height="7" rx="1"/><rect x="14" y="3" width="7" height="7" rx="1"/><rect x="14" y="14" width="7" height="7" rx="1"/><rect x="3" y="14" width="7" height="7" rx="1"/></svg>',
    "award": '<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="8" r="6"/><path d="M15.477 12.89 17 22l-5-3-5 3 1.523-9.11"/></svg>',
    "layers": '<svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><polygon points="12 2 2 7 12 12 22 7 12 2"/><polyline points="2 17 12 22 22 17"/><polyline points="2 12 12 17 22 12"/></svg>',
    "check": '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"><path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/><polyline points="22 4 12 14.01 9 11.01"/></svg>',
    "alert": '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"><path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3Z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>',
}


# ==================== STYLING ADAPTIF (LIGHT & DARK MODE) ====================
def inject_custom_css():
    st.markdown(
        """<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

:root {
    --bg-hero: linear-gradient(135deg, #ffffff 0%, #f1f5f9 100%);
    --bg-card: #ffffff;
    --bg-card-subtle: #f8fafc;
    --bg-tab-bar: #f1f5f9;
    --bg-pill: #ffffff;
    --bg-prob-track: #e2e8f0;
    --text-primary: #0f172a;
    --text-secondary: #334155;
    --text-muted: #64748b;
    --border-color: rgba(15, 23, 42, 0.12);
    --border-strong: rgba(37, 99, 235, 0.28);
    --shadow-card: 0 10px 26px -12px rgba(15, 23, 42, 0.14);
    --accent-blue: #2563eb;
    --accent-blue-soft: rgba(37, 99, 235, 0.1);
    --accent-blue-text: #1d4ed8;
    --accent-green-text: #059669;
    --accent-red-text: #e11d48;
    --accent-purple-text: #7c3aed;
    --accent-amber-text: #d97706;
    --pass-bg: linear-gradient(135deg, rgba(16, 185, 129, 0.12) 0%, #ffffff 100%);
    --fail-bg: linear-gradient(135deg, rgba(244, 63, 94, 0.11) 0%, #ffffff 100%);
    --risk-bg: rgba(244, 63, 94, 0.08);
    --risk-text: #9f1239;
    --good-bg: rgba(16, 185, 129, 0.09);
    --good-text: #065f46;
    --cm-good-bg: rgba(16, 185, 129, 0.09);
    --cm-bad-bg: rgba(244, 63, 94, 0.09);
    --cm-warn-bg: rgba(245, 158, 11, 0.1);
}

@media (prefers-color-scheme: dark) {
    :root {
        --bg-hero: linear-gradient(135deg, rgba(30, 41, 59, 0.94) 0%, rgba(15, 23, 42, 0.98) 100%);
        --bg-card: rgba(22, 32, 50, 0.88);
        --bg-card-subtle: rgba(15, 23, 42, 0.72);
        --bg-tab-bar: rgba(15, 23, 42, 0.78);
        --bg-pill: rgba(15, 23, 42, 0.85);
        --bg-prob-track: rgba(15, 23, 42, 0.9);
        --text-primary: #f8fafc;
        --text-secondary: #cbd5e1;
        --text-muted: #94a3b8;
        --border-color: rgba(148, 163, 184, 0.18);
        --border-strong: rgba(56, 189, 248, 0.32);
        --shadow-card: 0 14px 30px -12px rgba(0, 0, 0, 0.55);
        --accent-blue: #38bdf8;
        --accent-blue-soft: rgba(56, 189, 248, 0.14);
        --accent-blue-text: #7dd3fc;
        --accent-green-text: #34d399;
        --accent-red-text: #fb7185;
        --accent-purple-text: #c4b5fd;
        --accent-amber-text: #fbbf24;
        --pass-bg: linear-gradient(135deg, rgba(6, 78, 59, 0.52) 0%, rgba(15, 23, 42, 0.94) 100%);
        --fail-bg: linear-gradient(135deg, rgba(136, 19, 55, 0.48) 0%, rgba(15, 23, 42, 0.94) 100%);
        --risk-bg: rgba(244, 63, 94, 0.12);
        --risk-text: #fecdd3;
        --good-bg: rgba(16, 185, 129, 0.12);
        --good-text: #a7f3d0;
        --cm-good-bg: rgba(16, 185, 129, 0.14);
        --cm-bad-bg: rgba(244, 63, 94, 0.14);
        --cm-warn-bg: rgba(245, 158, 11, 0.14);
    }
}

html, body, [class*="css"], .stApp {
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
}

.block-container {
    padding-top: 1.75rem;
    padding-bottom: 3.5rem;
    max-width: 1180px;
}

/* Section Heading dengan ikon SVG berbingkai */
.section-title {
    font-size: 1.06rem;
    font-weight: 700;
    color: var(--text-primary);
    margin: 1.45rem 0 0.85rem 0;
    padding-bottom: 0.5rem;
    border-bottom: 1px solid var(--border-color);
    display: flex;
    align-items: center;
    gap: 0.55rem;
}

.icon-badge {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 28px;
    height: 28px;
    border-radius: 8px;
    background: var(--accent-blue-soft);
    color: var(--accent-blue-text);
    flex-shrink: 0;
}

/* Hero Banner */
.hero-card {
    background: var(--bg-hero);
    border: 1px solid var(--border-color);
    border-radius: 18px;
    padding: 1.65rem 1.9rem;
    margin-bottom: 1.35rem;
    box-shadow: var(--shadow-card);
    position: relative;
    overflow: hidden;
}

.hero-card::before {
    content: "";
    position: absolute;
    top: 0;
    left: 0;
    right: 0;
    height: 3.5px;
    background: linear-gradient(90deg, #2563eb 0%, #38bdf8 50%, #10b981 100%);
}

.hero-badge {
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    padding: 0.32rem 0.82rem;
    border-radius: 999px;
    font-size: 0.76rem;
    font-weight: 700;
    letter-spacing: 0.02em;
    background: var(--accent-blue-soft);
    color: var(--accent-blue-text);
    border: 1px solid var(--border-strong);
    margin-bottom: 0.8rem;
}

.hero-title {
    font-size: 1.72rem;
    font-weight: 800;
    color: var(--text-primary);
    letter-spacing: -0.025em;
    line-height: 1.2;
    margin-bottom: 0.4rem;
}

.hero-sub {
    font-size: 0.92rem;
    color: var(--text-muted);
    line-height: 1.55;
    max-width: 780px;
}

/* Navigasi Tabs */
.stTabs [data-baseweb="tab-list"] {
    gap: 0.45rem;
    background: var(--bg-tab-bar);
    border: 1px solid var(--border-color);
    border-radius: 14px;
    padding: 0.38rem;
    margin-bottom: 1.2rem;
}

.stTabs [data-baseweb="tab"] {
    border-radius: 10px;
    padding: 0.55rem 1.1rem;
    font-weight: 600;
    font-size: 0.9rem;
    color: var(--text-muted);
    border: none;
    background: transparent;
    transition: all 0.2s ease;
}

.stTabs [data-baseweb="tab"]:hover {
    color: var(--text-primary);
    background: var(--accent-blue-soft);
}

.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, #2563eb 0%, #3b82f6 100%) !important;
    color: #ffffff !important;
    box-shadow: 0 6px 16px -4px rgba(37, 99, 235, 0.45);
}

.stTabs [aria-selected="true"] p,
.stTabs [aria-selected="true"] span {
    color: #ffffff !important;
}

.stTabs [data-baseweb="tab-highlight"] {
    display: none;
}

/* Mode Info Banner */
.mode-banner {
    background: var(--bg-card-subtle);
    border: 1px solid var(--border-strong);
    border-left: 4px solid var(--accent-blue);
    border-radius: 12px;
    padding: 1rem 1.2rem;
    margin: 0.7rem 0 1.15rem 0;
}

.mode-banner-title {
    font-size: 0.95rem;
    font-weight: 700;
    color: var(--text-primary);
    margin-bottom: 0.25rem;
}

.mode-banner-desc {
    font-size: 0.85rem;
    color: var(--text-secondary);
    line-height: 1.5;
}

.mode-pills {
    display: flex;
    flex-wrap: wrap;
    gap: 0.45rem;
    margin-top: 0.68rem;
}

.mode-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.38rem;
    font-size: 0.76rem;
    font-weight: 600;
    padding: 0.26rem 0.7rem;
    border-radius: 999px;
    background: var(--bg-pill);
    border: 1px solid var(--border-color);
    color: var(--text-primary);
}

.mode-pill svg {
    color: var(--accent-blue-text);
}

/* KPI Grid & Cards */
.kpi-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(205px, 1fr));
    gap: 0.9rem;
    margin: 0.85rem 0 1.3rem 0;
}

.kpi-card {
    background: var(--bg-card);
    border: 1px solid var(--border-color);
    border-left: 4px solid var(--accent-blue);
    border-radius: 14px;
    padding: 1.05rem 1.2rem;
    box-shadow: var(--shadow-card);
    transition: transform 0.18s ease, border-color 0.18s ease;
}

.kpi-card:hover {
    transform: translateY(-2px);
}

.kpi-card.accent-blue   { border-left-color: #2563eb; }
.kpi-card.accent-green  { border-left-color: #10b981; }
.kpi-card.accent-red    { border-left-color: #f43f5e; }
.kpi-card.accent-purple { border-left-color: #8b5cf6; }
.kpi-card.accent-amber  { border-left-color: #f59e0b; }

.kpi-label {
    font-size: 0.72rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: var(--text-muted);
    margin-bottom: 0.35rem;
}

.kpi-value {
    font-size: 1.8rem;
    font-weight: 800;
    line-height: 1.15;
    color: var(--text-primary);
    margin-bottom: 0.3rem;
}

.kpi-card.accent-blue   .kpi-value { color: var(--accent-blue-text); }
.kpi-card.accent-green  .kpi-value { color: var(--accent-green-text); }
.kpi-card.accent-red    .kpi-value { color: var(--accent-red-text); }
.kpi-card.accent-purple .kpi-value { color: var(--accent-purple-text); }
.kpi-card.accent-amber  .kpi-value { color: var(--accent-amber-text); }

.kpi-note {
    font-size: 0.8rem;
    color: var(--text-muted);
    line-height: 1.35;
}

/* Result Card Prediksi */
.result-card {
    border-radius: 16px;
    padding: 1.35rem 1.5rem;
    margin: 0.4rem 0 1rem 0;
    border: 1px solid var(--border-color);
    box-shadow: var(--shadow-card);
}

.result-pass {
    background: var(--pass-bg);
    border-color: rgba(16, 185, 129, 0.42);
    border-left: 5px solid #10b981;
}

.result-fail {
    background: var(--fail-bg);
    border-color: rgba(244, 63, 94, 0.45);
    border-left: 5px solid #f43f5e;
}

.result-header {
    display: flex;
    align-items: center;
    gap: 0.6rem;
    margin-bottom: 0.35rem;
}

.result-icon {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 32px;
    height: 32px;
    border-radius: 10px;
    flex-shrink: 0;
}

.result-pass .result-icon {
    background: rgba(16, 185, 129, 0.16);
    color: var(--accent-green-text);
}

.result-fail .result-icon {
    background: rgba(244, 63, 94, 0.16);
    color: var(--accent-red-text);
}

.result-title {
    font-size: 1.22rem;
    font-weight: 800;
    color: var(--text-primary);
    line-height: 1.25;
}

.result-meta {
    font-size: 0.88rem;
    color: var(--text-secondary);
    margin-bottom: 0.95rem;
}

.prob-bar-wrap {
    width: 100%;
    height: 12px;
    background: var(--bg-prob-track);
    border-radius: 999px;
    overflow: hidden;
    border: 1px solid var(--border-color);
    margin-bottom: 0.6rem;
}

.prob-bar-fill {
    height: 100%;
    border-radius: 999px;
    transition: width 0.5s ease;
}

.prob-bar-fill.pass {
    background: linear-gradient(90deg, #059669 0%, #34d399 100%);
}

.prob-bar-fill.fail {
    background: linear-gradient(90deg, #e11d48 0%, #fb7185 100%);
}

.prob-labels {
    display: flex;
    justify-content: space-between;
    font-size: 0.84rem;
    font-weight: 700;
    color: var(--text-primary);
}

/* Rekomendasi & Faktor */
.factor-item {
    display: flex;
    align-items: flex-start;
    gap: 0.65rem;
    border-radius: 10px;
    padding: 0.75rem 0.95rem;
    margin-bottom: 0.52rem;
    font-size: 0.87rem;
    line-height: 1.5;
}

.factor-item svg {
    flex-shrink: 0;
    margin-top: 2px;
}

.risk-item {
    background: var(--risk-bg);
    border: 1px solid rgba(244, 63, 94, 0.25);
    border-left: 4px solid #f43f5e;
    color: var(--risk-text);
}

.good-item {
    background: var(--good-bg);
    border: 1px solid rgba(16, 185, 129, 0.25);
    border-left: 4px solid #10b981;
    color: var(--good-text);
}

/* Confusion Matrix 2x2 */
.cm-wrapper {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 0.85rem;
    margin: 0.8rem 0 1.35rem 0;
}

@media (max-width: 640px) {
    .cm-wrapper {
        grid-template-columns: 1fr;
    }
    .hero-title {
        font-size: 1.38rem;
    }
    .kpi-grid {
        grid-template-columns: repeat(2, minmax(0, 1fr));
        gap: 0.65rem;
    }
    .kpi-value {
        font-size: 1.45rem;
    }
}

.cm-cell {
    border-radius: 14px;
    padding: 1.1rem 1.25rem;
    border: 1px solid var(--border-color);
    background: var(--bg-card);
    box-shadow: var(--shadow-card);
}

.cm-good {
    background: var(--cm-good-bg);
    border-color: rgba(16, 185, 129, 0.35);
}

.cm-bad {
    background: var(--cm-bad-bg);
    border-color: rgba(244, 63, 94, 0.35);
}

.cm-warn {
    background: var(--cm-warn-bg);
    border-color: rgba(245, 158, 11, 0.35);
}

.cm-title {
    font-size: 0.76rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--text-secondary);
    margin-bottom: 0.3rem;
}

.cm-num {
    font-size: 1.95rem;
    font-weight: 800;
    line-height: 1.1;
    color: var(--text-primary);
    margin-bottom: 0.35rem;
}

.cm-good .cm-num { color: var(--accent-green-text); }
.cm-bad  .cm-num { color: var(--accent-red-text); }
.cm-warn .cm-num { color: var(--accent-amber-text); }

.cm-desc {
    font-size: 0.81rem;
    color: var(--text-muted);
    line-height: 1.4;
}

/* Tombol & Expander */
div[data-testid="stExpander"] {
    border-radius: 14px;
    margin-bottom: 0.7rem;
}

.stButton > button {
    border-radius: 11px;
    font-weight: 600;
    padding: 0.56rem 1rem;
    transition: all 0.18s ease;
}

.stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #2563eb 0%, #3b82f6 100%);
    border: none;
    color: #ffffff;
    box-shadow: 0 8px 20px -6px rgba(37, 99, 235, 0.5);
}

.stButton > button[kind="primary"]:hover {
    background: linear-gradient(135deg, #1d4ed8 0%, #2563eb 100%);
    box-shadow: 0 10px 24px -6px rgba(37, 99, 235, 0.65);
}

.stDownloadButton > button {
    border-radius: 11px;
    font-weight: 600;
}
</style>""",
        unsafe_allow_html=True,
    )


def style_altair_chart(chart: alt.Chart) -> alt.Chart:
    # Warna netral medium-slate agar kontras dan jelas baik di Light Mode maupun Dark Mode
    return (
        chart.configure(background="transparent")
        .configure_view(strokeWidth=0)
        .configure_axis(
            labelColor="#64748b",
            titleColor="#64748b",
            gridColor="rgba(148, 163, 184, 0.22)",
            domainColor="rgba(148, 163, 184, 0.35)",
            tickColor="rgba(148, 163, 184, 0.35)",
            labelFontSize=12,
            titleFontSize=12,
        )
        .configure_legend(
            labelColor="#64748b",
            titleColor="#64748b",
        )
    )


def render_section_title(icon_key: str, text: str):
    svg = SVG_ICONS.get(icon_key, "")
    st.markdown(
        f'<div class="section-title"><span class="icon-badge">{svg}</span><span>{text}</span></div>',
        unsafe_allow_html=True,
    )


def render_hero():
    html = (
        '<div class="hero-card">'
        f'<div class="hero-badge">{SVG_ICONS["grad"]}<span>Machine Learning V2 &bull; Dual-Mode &amp; Adaptive Theme</span></div>'
        '<div class="hero-title">AI Prediksi Kelulusan Siswa</div>'
        '<div class="hero-sub">'
        "Sistem peringatan dini &amp; monitoring kelulusan berbasis UCI Student Performance "
        "dengan penanganan class imbalance, OOF threshold tuning, dan analisis risiko otomatis."
        "</div>"
        "</div>"
    )
    st.markdown(html, unsafe_allow_html=True)


def render_mode_banner(mode_data: dict):
    tm = mode_data["test_metrics"]
    html = (
        '<div class="mode-banner">'
        f'<div class="mode-banner-title">{mode_data["name"]}</div>'
        f'<div class="mode-banner-desc">{mode_data["description"]}</div>'
        '<div class="mode-pills">'
        f'<span class="mode-pill">{SVG_ICONS["cpu"]}<span>Model: {mode_data["best_model_name"]}</span></span>'
        f'<span class="mode-pill">{SVG_ICONS["target"]}<span>Akurasi Uji: {tm["accuracy"]*100:.1f}%</span></span>'
        f'<span class="mode-pill">{SVG_ICONS["shield"]}<span>Recall Risiko: {tm["recall_tidak_lulus"]*100:.1f}%</span></span>'
        f'<span class="mode-pill">{SVG_ICONS["trend"]}<span>ROC-AUC: {tm["roc_auc"]:.3f}</span></span>'
        "</div>"
        "</div>"
    )
    st.markdown(html, unsafe_allow_html=True)


def render_kpi_grid(items: list[tuple]):
    accents_default = ["blue", "green", "amber", "purple"]
    cards = []
    for idx, item in enumerate(items):
        label, value, note = item[0], item[1], item[2]
        accent = item[3] if len(item) >= 4 else accents_default[idx % len(accents_default)]
        cards.append(
            f'<div class="kpi-card accent-{accent}">'
            f'<div class="kpi-label">{label}</div>'
            f'<div class="kpi-value">{value}</div>'
            f'<div class="kpi-note">{note}</div>'
            "</div>"
        )
    st.markdown(f'<div class="kpi-grid">{"".join(cards)}</div>', unsafe_allow_html=True)


def render_result_card(is_pass: bool, risk_level: str, thresh: float, prob_pass: float, prob_fail: float):
    card_cls = "result-pass" if is_pass else "result-fail"
    bar_cls = "pass" if is_pass else "fail"
    icon_svg = SVG_ICONS["check"] if is_pass else SVG_ICONS["alert"]
    status_text = (
        "DIPREDIKSI LULUS"
        if is_pass
        else "BERISIKO TIDAK LULUS (PERLU PENDAMPINGAN)"
    )
    html = (
        f'<div class="result-card {card_cls}">'
        '<div class="result-header">'
        f'<span class="result-icon">{icon_svg}</span>'
        f'<div class="result-title">{status_text}</div>'
        "</div>"
        f'<div class="result-meta">Tingkat Risiko: <strong>{risk_level}</strong> &bull; Ambang Keputusan Model: <strong>{thresh*100:.0f}%</strong></div>'
        '<div class="prob-bar-wrap">'
        f'<div class="prob-bar-fill {bar_cls}" style="width: {prob_pass*100:.1f}%;"></div>'
        "</div>"
        '<div class="prob-labels">'
        f'<span>Peluang Lulus: {prob_pass*100:.1f}%</span>'
        f'<span>Risiko Tidak Lulus: {prob_fail*100:.1f}%</span>'
        "</div>"
        "</div>"
    )
    st.markdown(html, unsafe_allow_html=True)


def render_confusion_matrix(cm):
    html = (
        '<div class="cm-wrapper">'
        '<div class="cm-cell cm-good">'
        '<div class="cm-title">True Negative (TN)</div>'
        f'<div class="cm-num">{cm[0][0]}</div>'
        '<div class="cm-desc">Asli Tidak Lulus &rarr; Terdeteksi Tidak Lulus</div>'
        "</div>"
        '<div class="cm-cell cm-bad">'
        '<div class="cm-title">False Positive (FP)</div>'
        f'<div class="cm-num">{cm[0][1]}</div>'
        '<div class="cm-desc">Asli Tidak Lulus &rarr; Luput (Ditebak Lulus)</div>'
        "</div>"
        '<div class="cm-cell cm-warn">'
        '<div class="cm-title">False Negative (FN)</div>'
        f'<div class="cm-num">{cm[1][0]}</div>'
        '<div class="cm-desc">Asli Lulus &rarr; Alarm Palsu (Ditebak Risiko)</div>'
        "</div>"
        '<div class="cm-cell cm-good">'
        '<div class="cm-title">True Positive (TP)</div>'
        f'<div class="cm-num">{cm[1][1]}</div>'
        '<div class="cm-desc">Asli Lulus &rarr; Terdeteksi Lulus</div>'
        "</div>"
        "</div>"
    )
    st.markdown(html, unsafe_allow_html=True)


# ==================== DATA & MODEL HELPERS ====================
@st.cache_resource
def load_bundle():
    model_path = Path("model_ai.pkl")
    if not model_path.exists():
        return None
    bundle = joblib.load(model_path)
    if not isinstance(bundle, dict) or bundle.get("version") != "2.0":
        return "OUTDATED"
    return bundle


@st.cache_data
def load_dataset():
    for path in [Path("dataset/student-mat.csv"), Path("student-mat.csv")]:
        if path.exists():
            df = pd.read_csv(path, sep=None, engine="python")
            df.columns = [c.strip() for c in df.columns]
            df["status_lulus"] = np.where(df["G3"] >= 10, "Lulus", "Tidak Lulus")
            df["lulus_bin"] = (df["G3"] >= 10).astype(int)
            return df
    return None


def engineer_features(df: pd.DataFrame, include_grades: bool = False) -> pd.DataFrame:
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

    data["parent_edu"] = data["Medu"] + data["Fedu"]
    data["social_index"] = data["goout"] + data["Walc"]
    data["absence_per_study"] = (data["absences"] / (data["studytime"] + 1.0)).round(3)
    data["has_failure"] = (data["failures"] > 0).astype(int)

    if include_grades:
        data["avg_grade"] = ((data["G1"] + data["G2"]) / 2.0).round(2)
        data["grade_trend"] = data["G2"] - data["G1"]

    return data


def format_analyzed_variables(raw_input: dict, engineered_row: pd.Series, include_grades: bool) -> pd.DataFrame:
    """Menyusun tabel ringkasan variabel yang dianalisis (fitur input + fitur rekayasa)."""
    edu_map = {
        0: "0 (Tidak Sekolah)",
        1: "1 (SD)",
        2: "2 (SMP)",
        3: "3 (SMA)",
        4: "4 (Perguruan Tinggi)",
    }
    study_map = {
        1: "1 (< 2 jam/minggu)",
        2: "2 (2–5 jam/minggu)",
        3: "3 (5–10 jam/minggu)",
        4: "4 (> 10 jam/minggu)",
    }

    def pretty_val(key: str, val):
        if key == "studytime":
            return study_map.get(int(val), str(val))
        if key in ("Medu", "Fedu"):
            return edu_map.get(int(val), str(val))
        if key == "failures":
            return f"{val} kali"
        if key == "absences":
            return f"{val} hari"
        if key == "age":
            return f"{val} tahun"
        if key == "sex":
            return "Perempuan (F)" if val == "F" else "Laki-laki (M)"
        if key in ("schoolsup", "romantic", "activities"):
            return "Ya" if str(val).lower() == "yes" else "Tidak"
        if key in ("health", "goout", "Walc", "freetime", "famrel"):
            return f"{val} / 5"
        if key in ("G1", "G2"):
            return f"{val} / 20"
        return str(val)

    rows = []
    for k, v in raw_input.items():
        rows.append(
            {
                "Variabel": f"{FEATURE_LABELS.get(k, k)} ({k})",
                "Nilai Dianalisis": pretty_val(k, v),
                "Sumber": "Input Utama",
            }
        )

    eng_keys = ["parent_edu", "social_index", "absence_per_study", "has_failure"]
    if include_grades:
        eng_keys += ["avg_grade", "grade_trend"]

    for ek in eng_keys:
        if ek in engineered_row:
            rows.append(
                {
                    "Variabel": f"{FEATURE_LABELS.get(ek, ek)} ({ek})",
                    "Nilai Dianalisis": str(engineered_row[ek]),
                    "Sumber": "Feature Engineering",
                }
            )

    return pd.DataFrame(rows)


def init_input_state():
    for k, v in DEFAULT_INPUTS.items():
        if f"in_{k}" not in st.session_state:
            st.session_state[f"in_{k}"] = v


def apply_preset(preset_dict: dict):
    for k, v in preset_dict.items():
        st.session_state[f"in_{k}"] = v


def read_uploaded_csv(uploaded_file) -> pd.DataFrame:
    raw_bytes = uploaded_file.getvalue()
    last_err = None
    for enc in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            text = raw_bytes.decode(enc)
            df = pd.read_csv(io.StringIO(text), sep=None, engine="python")
            df.columns = [c.strip() for c in df.columns]
            return df
        except Exception as err:
            last_err = err
    raise ValueError(f"File CSV tidak dapat dibaca: {last_err}")


def analyze_student_factors(inputs: dict, include_grades: bool) -> tuple[list[str], list[str]]:
    risks = []
    strengths = []

    if include_grades:
        if inputs["G2"] < 10 or inputs["G1"] < 10:
            risks.append(
                f"Nilai ujian awal masih di bawah batas lulus 10 (G1={inputs['G1']}, G2={inputs['G2']}). Prioritaskan remedial materi inti."
            )
        elif inputs["G2"] >= 13:
            strengths.append(
                f"Capaian nilai tengah semester kuat (G1={inputs['G1']}, G2={inputs['G2']})."
            )
        if inputs["G2"] < inputs["G1"] - 1:
            risks.append(
                f"Tren nilai menurun dari G1 ({inputs['G1']}) ke G2 ({inputs['G2']}). Perlu evaluasi kendala belajar terbaru."
            )

    if inputs["failures"] >= 1:
        risks.append(
            f"Riwayat gagal kelas ({inputs['failures']}x) merupakan indikator risiko terkuat dalam data historis."
        )
    else:
        strengths.append("Tidak memiliki riwayat gagal kelas sebelumnya.")

    if inputs["absences"] >= 10:
        risks.append(
            f"Ketidakhadiran tinggi ({inputs['absences']} hari) berpotensi membuat siswa tertinggal materi kelas."
        )
    elif inputs["absences"] <= 4:
        strengths.append(f"Tingkat kehadiran sangat baik ({inputs['absences']} hari absen).")

    if inputs["studytime"] == 1:
        risks.append("Jam belajar mingguan rendah (< 2 jam/minggu). Disarankan membuat jadwal belajar terstruktur.")
    elif inputs["studytime"] >= 3:
        strengths.append("Komitmen waktu belajar mingguan tergolong tinggi.")

    if inputs["goout"] >= 4 or inputs["Walc"] >= 4:
        risks.append(
            f"Aktivitas nongkrong/gaya hidup sosial tinggi (keluar={inputs['goout']}/5, alkohol akhir pekan={inputs['Walc']}/5)."
        )

    if inputs["Medu"] + inputs["Fedu"] <= 2:
        risks.append("Dukungan latar belakang pendidikan rumah relatif terbatas; bimbingan tambahan di sekolah sangat membantu.")

    if inputs["famrel"] <= 2:
        risks.append("Skor keharmonisan keluarga rendah; disarankan pendekatan konseling guru BK.")

    return risks, strengths


# ==================== MULAI RENDER APLIKASI ====================
inject_custom_css()
init_input_state()

bundle = load_bundle()
df_dataset = load_dataset()

render_hero()

if bundle is None or bundle == "OUTDATED":
    st.error(
        "File `model_ai.pkl` versi 2.0 belum ditemukan. "
        "Jalankan dulu perintah `python train_model.py` di terminal VS Code, lalu refresh halaman ini."
    )
    st.stop()

# Navigasi utama di bagian atas dengan Material Icons modern
tab_pred, tab_eda, tab_eval, tab_batch = st.tabs(
    [
        ":material/analytics: Prediksi",
        ":material/query_stats: Analisis Data",
        ":material/model_training: Evaluasi Model",
        ":material/upload_file: Batch CSV",
    ]
)

# ==============================================================================
# TAB 1: PREDIKSI TUNGGAL
# ==============================================================================
with tab_pred:
    mode_choice = st.radio(
        "Pilih Mode Prediksi:",
        options=["early", "midterm"],
        format_func=lambda k: (
            "Deteksi Dini (Awal Semester — 15 Fitur)"
            if k == "early"
            else "Monitoring Tengah Semester (+ G1 & G2)"
        ),
        horizontal=True,
    )
    mode_data = bundle["modes"][mode_choice]
    include_grades = mode_data["include_grades"]

    render_mode_banner(mode_data)

    # Tombol preset 1-klik untuk demo cepat di HP / depan dosen
    st.caption("Isi cepat profil contoh untuk uji coba / demo:")
    c_p1, c_p2, c_p3 = st.columns(3)
    with c_p1:
        st.button(
            ":material/verified_user: Profil Aman",
            on_click=apply_preset,
            args=(PRESET_AMAN,),
            **STRETCH_KW,
        )
    with c_p2:
        st.button(
            ":material/warning: Profil Berisiko",
            on_click=apply_preset,
            args=(PRESET_RISIKO,),
            **STRETCH_KW,
        )
    with c_p3:
        st.button(
            ":material/restart_alt: Reset Standar",
            on_click=apply_preset,
            args=(DEFAULT_INPUTS,),
            **STRETCH_KW,
        )

    st.write("")

    # Form terstruktur dalam kartu lipat (ringkas di layar HP)
    if include_grades:
        with st.expander(":material/grading: Nilai Ujian Awal (Khusus Mode Tengah Semester)", expanded=True):
            g1_col, g2_col = st.columns(2)
            with g1_col:
                st.slider("Nilai Periode 1 — G1 (0–20)", 0, 20, key="in_G1")
            with g2_col:
                st.slider("Nilai Periode 2 — G2 (0–20)", 0, 20, key="in_G2")

    with st.expander(":material/school: Akademik & Kebiasaan Belajar", expanded=True):
        a1, a2, a3 = st.columns(3)
        with a1:
            st.selectbox(
                "Riwayat Gagal Kelas (failures)",
                options=[0, 1, 2, 3],
                format_func=lambda x: f"{x} kali" if x < 3 else "3+ kali",
                key="in_failures",
            )
        with a2:
            st.selectbox(
                "Jam Belajar / Minggu (studytime)",
                options=[1, 2, 3, 4],
                format_func=lambda x: {
                    1: "1 (< 2 jam)",
                    2: "2 (2–5 jam)",
                    3: "3 (5–10 jam)",
                    4: "4 (> 10 jam)",
                }[x],
                key="in_studytime",
            )
        with a3:
            st.selectbox(
                "Bimbingan Tambahan (schoolsup)",
                options=["no", "yes"],
                format_func=lambda x: "Ya" if x == "yes" else "Tidak",
                key="in_schoolsup",
            )

    with st.expander(":material/schedule: Kedisiplinan & Profil Siswa", expanded=False):
        d1, d2 = st.columns(2)
        with d1:
            st.number_input("Jumlah Absensi (0–93 hari)", 0, 93, key="in_absences")
            st.slider("Usia Siswa (tahun)", 15, 22, key="in_age")
        with d2:
            st.slider("Kondisi Kesehatan (1=Buruk, 5=Sangat Baik)", 1, 5, key="in_health")
            st.selectbox(
                "Jenis Kelamin (sex)",
                options=["F", "M"],
                format_func=lambda x: "Perempuan (F)" if x == "F" else "Laki-laki (M)",
                key="in_sex",
            )

    with st.expander(":material/sports_esports: Gaya Hidup & Aktivitas Sosial", expanded=False):
        s1, s2 = st.columns(2)
        with s1:
            st.slider("Frekuensi Nongkrong/Keluar (1–5)", 1, 5, key="in_goout")
            st.slider("Konsumsi Alkohol Akhir Pekan (1–5)", 1, 5, key="in_Walc")
            st.slider("Waktu Luang Setelah Sekolah (1–5)", 1, 5, key="in_freetime")
        with s2:
            st.selectbox(
                "Sedang Berpacaran (romantic)",
                options=["no", "yes"],
                format_func=lambda x: "Ya" if x == "yes" else "Tidak",
                key="in_romantic",
            )
            st.selectbox(
                "Ikut Ekstrakurikuler (activities)",
                options=["yes", "no"],
                format_func=lambda x: "Ya" if x == "yes" else "Tidak",
                key="in_activities",
            )

    with st.expander(":material/family_restroom: Latar Belakang & Dukungan Keluarga", expanded=False):
        edu_map = {
            0: "0 (Tidak Sekolah)",
            1: "1 (SD)",
            2: "2 (SMP)",
            3: "3 (SMA)",
            4: "4 (Perguruan Tinggi)",
        }
        k1, k2, k3 = st.columns(3)
        with k1:
            st.selectbox(
                "Pendidikan Ibu (Medu)",
                options=[0, 1, 2, 3, 4],
                format_func=lambda x: edu_map[x],
                key="in_Medu",
            )
        with k2:
            st.selectbox(
                "Pendidikan Ayah (Fedu)",
                options=[0, 1, 2, 3, 4],
                format_func=lambda x: edu_map[x],
                key="in_Fedu",
            )
        with k3:
            st.slider("Keharmonisan Keluarga (1–5)", 1, 5, key="in_famrel")

    predict_clicked = st.button(
        ":material/psychology: Prediksi Kelulusan Sekarang", type="primary", **STRETCH_KW
    )

    if predict_clicked:
        raw_input = {f: st.session_state[f"in_{f}"] for f in mode_data["raw_features"]}
        df_in = pd.DataFrame([raw_input])
        X_in = engineer_features(df_in, include_grades=include_grades)

        prob_pass = float(mode_data["pipeline"].predict_proba(X_in)[0, 1])
        prob_fail = 1.0 - prob_pass
        thresh = float(mode_data["threshold"])
        is_pass = prob_pass >= thresh

        if prob_fail >= 0.55:
            risk_level = "Tinggi"
        elif prob_fail >= (1.0 - thresh):
            risk_level = "Sedang–Tinggi"
        elif prob_fail >= 0.30:
            risk_level = "Sedang (Perlu Pantauan)"
        else:
            risk_level = "Rendah"

        st.markdown("---")
        with st.container(border=True):
            render_section_title("chart", "Hasil Prediksi & Ringkasan Variabel Siswa")

            res_col, detail_col = st.columns([1.15, 1.35])

            with res_col:
                render_result_card(is_pass, risk_level, thresh, prob_pass, prob_fail)

                prob_df = pd.DataFrame(
                    {
                        "Status": ["Tidak Lulus", "Lulus"],
                        "Peluang (%)": [round(prob_fail * 100, 1), round(prob_pass * 100, 1)],
                    }
                )
                prob_chart = style_altair_chart(
                    alt.Chart(prob_df)
                    .mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6, size=48)
                    .encode(
                        x=alt.X("Status:N", title=None, axis=alt.Axis(labelAngle=0)),
                        y=alt.Y("Peluang (%):Q", scale=alt.Scale(domain=[0, 100]), title="Probabilitas (%)"),
                        color=alt.Color(
                            "Status:N",
                            scale=alt.Scale(
                                domain=["Tidak Lulus", "Lulus"],
                                range=["#f43f5e", "#10b981"],
                            ),
                            legend=None,
                        ),
                        tooltip=["Status:N", "Peluang (%):Q"],
                    )
                    .properties(height=210)
                )
                st.altair_chart(prob_chart, **STRETCH_KW)

            with detail_col:
                st.markdown("**Ringkasan Data Variabel yang Dianalisis**")
                summary_vars_df = format_analyzed_variables(raw_input, X_in.iloc[0], include_grades)
                st.dataframe(
                    summary_vars_df,
                    hide_index=True,
                    height=395,
                    **STRETCH_KW,
                )

        render_section_title("bulb", "Analisis Faktor & Rekomendasi Guru")
        risks, strengths = analyze_student_factors(raw_input, include_grades)
        if risks:
            for item in risks:
                st.markdown(
                    f'<div class="factor-item risk-item">{SVG_ICONS["alert"]}<span>{item}</span></div>',
                    unsafe_allow_html=True,
                )
        if strengths:
            for item in strengths:
                st.markdown(
                    f'<div class="factor-item good-item">{SVG_ICONS["check"]}<span>{item}</span></div>',
                    unsafe_allow_html=True,
                )

        st.caption(
            "Catatan etis: Prediksi AI berfungsi sebagai sistem peringatan dini untuk membantu pendampingan, "
            "bukan penentu keputusan kelulusan akademik resmi."
        )

# ==============================================================================
# TAB 2: ANALISIS DATA (EDA)
# ==============================================================================
with tab_eda:
    if df_dataset is None:
        st.warning("Dataset `dataset/student-mat.csv` tidak ditemukan.")
    else:
        ds = bundle["dataset_summary"]
        render_kpi_grid(
            [
                ("Total Siswa", f"{ds['total_students']}", "UCI Student Performance", "blue"),
                ("Siswa Lulus", f"{ds['pass_count']}", f"{ds['pass_rate']}% (G3 ≥ 10)", "green"),
                ("Tidak Lulus", f"{ds['fail_count']}", f"{100 - ds['pass_rate']:.2f}% (G3 < 10)", "red"),
                ("Rata-rata G3", f"{ds['avg_g3']}", "Skala nilai 0–20", "purple"),
            ]
        )

        render_section_title("chart", "Tingkat Kelulusan Berdasarkan Fitur")
        eda_options = [
            "failures",
            "studytime",
            "schoolsup",
            "goout",
            "Walc",
            "Medu",
            "Fedu",
            "famrel",
            "romantic",
            "activities",
            "sex",
        ]
        selected_feat = st.selectbox(
            "Pilih fitur yang ingin dilihat hubungannya dengan kelulusan:",
            options=eda_options,
            format_func=lambda f: f"{FEATURE_LABELS.get(f, f)} ({f})",
        )

        grouped = (
            df_dataset.groupby(selected_feat, as_index=False)
            .agg(
                jumlah_siswa=("lulus_bin", "count"),
                persen_lulus=("lulus_bin", lambda s: round(s.mean() * 100, 1)),
            )
        )
        grouped[selected_feat] = grouped[selected_feat].astype(str)

        bar_chart = style_altair_chart(
            alt.Chart(grouped)
            .mark_bar(cornerRadiusTopLeft=6, cornerRadiusTopRight=6, color="#2563eb")
            .encode(
                x=alt.X(f"{selected_feat}:N", title=FEATURE_LABELS.get(selected_feat, selected_feat)),
                y=alt.Y("persen_lulus:Q", title="Tingkat Kelulusan (%)", scale=alt.Scale(domain=[0, 100])),
                tooltip=[
                    alt.Tooltip(f"{selected_feat}:N", title="Kategori"),
                    alt.Tooltip("jumlah_siswa:Q", title="Jumlah Siswa"),
                    alt.Tooltip("persen_lulus:Q", title="Kelulusan (%)"),
                ],
            )
            .properties(height=290)
        )
        st.altair_chart(bar_chart, **STRETCH_KW)

        render_section_title("target", "Sebaran Nilai Akhir (G3)")
        g3_hist = style_altair_chart(
            alt.Chart(df_dataset)
            .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
            .encode(
                x=alt.X("G3:O", title="Nilai Akhir (G3)"),
                y=alt.Y("count():Q", title="Jumlah Siswa"),
                color=alt.Color(
                    "status_lulus:N",
                    scale=alt.Scale(domain=["Lulus", "Tidak Lulus"], range=["#10b981", "#f43f5e"]),
                    title="Status",
                ),
                tooltip=["G3:O", "status_lulus:N", "count():Q"],
            )
            .properties(height=270)
        )
        st.altair_chart(g3_hist, **STRETCH_KW)

        render_section_title("table", "Perbandingan Rata-rata Fitur Numerik (Lulus vs Tidak Lulus)")
        num_summary = (
            df_dataset.groupby("status_lulus")[
                ["failures", "absences", "studytime", "goout", "Walc", "G1", "G2", "G3"]
            ]
            .mean()
            .round(2)
            .T
        )
        num_summary.index = [FEATURE_LABELS.get(i, i) for i in num_summary.index]
        st.dataframe(num_summary, **STRETCH_KW)

# ==============================================================================
# TAB 3: EVALUASI MODEL (PERSPEKTIF AKADEMIS / DOSEN ML)
# ==============================================================================
with tab_eval:
    render_section_title("layers", "Perbandingan Benchmark: Baseline vs Mode 1 vs Mode 2")
    m_early = bundle["modes"]["early"]
    m_mid = bundle["modes"]["midterm"]
    base = m_early["baseline_metrics"]

    comp_df = pd.DataFrame(
        [
            {
                "Skenario": "Baseline (Tebak Lulus Terus)",
                "Algoritma": "DummyClassifier",
                "Akurasi Uji": f"{base['accuracy']*100:.2f}%",
                "Macro F1": f"{base['macro_f1']*100:.2f}%",
                "Recall Tidak Lulus": f"{base['recall_tidak_lulus']*100:.2f}%",
                "ROC-AUC": "-",
            },
            {
                "Skenario": "Mode 1: Deteksi Dini (Tanpa G1/G2)",
                "Algoritma": m_early["best_model_name"],
                "Akurasi Uji": f"{m_early['test_metrics']['accuracy']*100:.2f}%",
                "Macro F1": f"{m_early['test_metrics']['macro_f1']*100:.2f}%",
                "Recall Tidak Lulus": f"{m_early['test_metrics']['recall_tidak_lulus']*100:.2f}%",
                "ROC-AUC": f"{m_early['test_metrics']['roc_auc']:.3f}",
            },
            {
                "Skenario": "Mode 2: Tengah Semester (+ G1 & G2)",
                "Algoritma": m_mid["best_model_name"],
                "Akurasi Uji": f"{m_mid['test_metrics']['accuracy']*100:.2f}%",
                "Macro F1": f"{m_mid['test_metrics']['macro_f1']*100:.2f}%",
                "Recall Tidak Lulus": f"{m_mid['test_metrics']['recall_tidak_lulus']*100:.2f}%",
                "ROC-AUC": f"{m_mid['test_metrics']['roc_auc']:.3f}",
            },
        ]
    )
    st.dataframe(comp_df, hide_index=True, **STRETCH_KW)

    eval_mode = st.radio(
        "Lihat detail evaluasi untuk:",
        options=["early", "midterm"],
        format_func=lambda k: bundle["modes"][k]["name"],
        horizontal=True,
        key="eval_mode_radio",
    )
    em = bundle["modes"][eval_mode]
    etm = em["test_metrics"]
    cm = em["confusion_matrix"]  # [[TN, FP], [FN, TP]]

    render_kpi_grid(
        [
            ("Akurasi Uji", f"{etm['accuracy']*100:.1f}%", f"{em['n_test']} siswa uji", "blue"),
            ("Macro F1-Score", f"{etm['macro_f1']*100:.1f}%", "Metrik seimbang 2 kelas", "purple"),
            ("Recall Tidak Lulus", f"{etm['recall_tidak_lulus']*100:.1f}%", "Sensitivitas deteksi risiko", "amber"),
            ("ROC-AUC", f"{etm['roc_auc']:.3f}", f"Threshold OOF: {em['threshold']:.2f}", "green"),
        ]
    )

    render_section_title("grid", "Confusion Matrix Data Uji (2×2)")
    render_confusion_matrix(cm)

    render_section_title("award", "Perbandingan 3 Kandidat Model (5-Fold Stratified CV)")
    cv_df = pd.DataFrame(em["cv_results"])
    cv_display = pd.DataFrame(
        {
            "Algoritma": cv_df["model"],
            "CV Akurasi": (cv_df["cv_accuracy"] * 100).round(2).astype(str) + "%",
            "CV Macro F1": (cv_df["cv_macro_f1"] * 100).round(2).astype(str) + "%",
            "Std Macro F1": "±" + (cv_df["cv_macro_f1_std"] * 100).round(2).astype(str) + "%",
        }
    )
    st.dataframe(cv_display, hide_index=True, **STRETCH_KW)

    render_section_title("chart", "Top 10 Kontribusi Fitur (Permutation Importance)")
    imp_df = pd.DataFrame(em["feature_importance"]).head(10)
    imp_df["label"] = imp_df["feature"].map(lambda f: FEATURE_LABELS.get(f, f))

    imp_chart = style_altair_chart(
        alt.Chart(imp_df)
        .mark_bar(cornerRadiusTopRight=6, cornerRadiusBottomRight=6, color="#2563eb")
        .encode(
            x=alt.X("importance_pct:Q", title="Kontribusi Relatif (%)"),
            y=alt.Y("label:N", sort="-x", title=None),
            tooltip=[
                alt.Tooltip("label:N", title="Fitur"),
                alt.Tooltip("importance_pct:Q", title="Kontribusi (%)"),
            ],
        )
        .properties(height=310)
    )
    st.altair_chart(imp_chart, **STRETCH_KW)

    with st.expander(":material/menu_book: Metodologi Ilmiah V2 (Anti Data Leakage & Imbalance)"):
        st.markdown(
            """
1. **Pemisahan Skenario Anti Data Leakage:** Nilai `G1` dan `G2` dipisahkan dari Mode 1 (*Deteksi Dini*) agar model awal semester benar-benar belajar dari profil & perilaku siswa tanpa mengintip nilai rapor. Mode 2 disediakan terpisah untuk skenario monitoring tengah semester.
2. **Penanganan Class Imbalance:** Karena 67% siswa Lulus dan 33% Tidak Lulus, seluruh kandidat model dilatih menggunakan `class_weight="balanced"` dan diseleksi berdasarkan **Macro F1-Score** (bukan akurasi mentah).
3. **Out-of-Fold Threshold Tuning:** Ambang batas probabilitas dioptimasi hanya menggunakan prediksi *cross-validation* pada data latih (`X_train`) agar evaluasi pada 20% data uji tetap 100% objektif.
4. **Feature Engineering:** Menambahkan fitur rasio & komposit (`parent_edu`, `social_index`, `absence_per_study`, `has_failure`, serta `avg_grade` & `grade_trend` pada Mode 2).
"""
        )

# ==============================================================================
# TAB 4: PREDIKSI BATCH (CSV)
# ==============================================================================
with tab_batch:
    batch_mode = st.radio(
        "Pilih Mode untuk Prediksi Massal:",
        options=["early", "midterm"],
        format_func=lambda k: bundle["modes"][k]["name"],
        horizontal=True,
        key="batch_mode_radio",
    )
    bm = bundle["modes"][batch_mode]
    required_cols = bm["raw_features"]

    st.caption(
        f"Kolom wajib ({len(required_cols)} kolom): `{', '.join(required_cols)}`  \n"
        "Sistem otomatis mendukung pemisah koma (`,`) maupun titik koma (`;`)."
    )

    if df_dataset is not None:
        sample_csv = df_dataset[required_cols].head(15).to_csv(index=False).encode("utf-8")
        st.download_button(
            ":material/download: Unduh Contoh Template CSV (15 Siswa)",
            data=sample_csv,
            file_name=f"template_batch_{batch_mode}.csv",
            mime="text/csv",
            **STRETCH_KW,
        )

    uploaded = st.file_uploader("Unggah file CSV data siswa", type=["csv"])

    if uploaded is not None:
        try:
            df_up = read_uploaded_csv(uploaded)
            missing = [c for c in required_cols if c not in df_up.columns]
            if missing:
                st.error(
                    f"Kolom wajib berikut tidak ditemukan di CSV: **{', '.join(missing)}**"
                )
            elif len(df_up) == 0:
                st.warning("File CSV kosong (0 baris data).")
            else:
                X_batch = engineer_features(
                    df_up[required_cols], include_grades=bm["include_grades"]
                )
                probas = bm["pipeline"].predict_proba(X_batch)[:, 1]
                thresh = float(bm["threshold"])
                preds = (probas >= thresh).astype(int)

                result_df = df_up.copy()
                result_df["Peluang_Lulus_%"] = np.round(probas * 100, 1)
                result_df["Risiko_Tidak_Lulus_%"] = np.round((1.0 - probas) * 100, 1)
                result_df["Prediksi_Status"] = np.where(
                    preds == 1, "Lulus", "Berisiko Tidak Lulus"
                )

                n_total = len(result_df)
                n_pass = int((preds == 1).sum())
                n_fail = int((preds == 0).sum())
                pct_fail = (n_fail / n_total * 100) if n_total > 0 else 0.0

                render_kpi_grid(
                    [
                        ("Total Diproses", f"{n_total}", "Baris siswa", "blue"),
                        ("Diprediksi Lulus", f"{n_pass}", f"{100 - pct_fail:.1f}%", "green"),
                        ("Berisiko Tidak Lulus", f"{n_fail}", f"{pct_fail:.1f}%", "red"),
                        ("Mode Aktif", bm["short_name"], bm["best_model_name"], "purple"),
                    ]
                )

                only_risk = st.checkbox("Tampilkan hanya siswa Berisiko Tidak Lulus")
                view_df = (
                    result_df[result_df["Prediksi_Status"] == "Berisiko Tidak Lulus"]
                    if only_risk
                    else result_df
                )
                st.dataframe(view_df, **STRETCH_KW)

                out_csv = result_df.to_csv(index=False).encode("utf-8")
                st.download_button(
                    ":material/download: Unduh Hasil Prediksi (.csv)",
                    data=out_csv,
                    file_name=f"hasil_prediksi_{batch_mode}.csv",
                    mime="text/csv",
                    type="primary",
                    **STRETCH_KW,
                )
        except Exception as e:
            st.error(f"Terjadi kendala saat memproses file CSV: {e}")