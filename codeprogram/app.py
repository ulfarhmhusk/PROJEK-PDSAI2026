from __future__ import annotations

import html
import importlib.util
import inspect
import subprocess
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

APP_DIR = Path(__file__).resolve().parent
DEFAULT_LOCAL_EXTRACT_DIR = APP_DIR / "demo_kantuk_model"
ASSETS_DIR = APP_DIR / "assets"

st.set_page_config(
    page_title="Deteksi Kantuk Pengemudi | GA-CNN + ViT",
    page_icon="👀",
    layout="wide",
    initial_sidebar_state="collapsed",
)

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@500;700&family=Plus+Jakarta+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@600;700&display=swap');

:root {
    --bg-deep: #070B14;
    --bg-card: rgba(15, 23, 42, 0.72);
    --border-glass: rgba(148, 163, 184, 0.16);
    --border-glow: rgba(56, 189, 248, 0.35);
    --text-main: #F1F5F9;
    --text-muted: #94A3B8;
    --accent-sky: #38BDF8;
    --accent-indigo: #818CF8;
    --accent-teal: #2DD4BF;
    --ok-color: #10B981;
    --warn-color: #F59E0B;
    --danger-color: #F43F5E;
}

@keyframes auroraShift {
    0% {
        background-position: 0% 30%, 100% 70%, 50% 0%;
    }
    50% {
        background-position: 100% 20%, 0% 80%, 50% 100%;
    }
    100% {
        background-position: 0% 30%, 100% 70%, 50% 0%;
    }
}

@keyframes fadeInUp {
    from {
        opacity: 0;
        transform: translateY(14px);
    }
    to {
        opacity: 1;
        transform: translateY(0);
    }
}

@keyframes pulseDot {
    0%, 100% {
        transform: scale(1);
        opacity: 1;
    }
    50% {
        transform: scale(1.45);
        opacity: 0.45;
    }
}

@keyframes barGrow {
    from {
        width: 0%;
    }
}

@keyframes shimmerSweep {
    0% {
        transform: translateX(-100%);
    }
    100% {
        transform: translateX(100%);
    }
}

html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
    color: var(--text-main);
}

.stApp {
    background-color: var(--bg-deep);
    background-image:
        radial-gradient(circle at 15% 18%, rgba(56, 189, 248, 0.16) 0%, transparent 42%),
        radial-gradient(circle at 86% 24%, rgba(129, 140, 248, 0.16) 0%, transparent 44%),
        radial-gradient(circle at 50% 92%, rgba(45, 212, 191, 0.10) 0%, transparent 48%);
    background-size: 140% 140%;
    animation: auroraShift 18s ease-in-out infinite;
}

section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, rgba(11, 17, 32, 0.96) 0%, rgba(7, 11, 20, 0.98) 100%);
    border-right: 1px solid var(--border-glass);
}

h1, h2, h3, .hero-title {
    font-family: 'Space Grotesk', sans-serif !important;
    letter-spacing: -0.02em;
}

.mono {
    font-family: 'JetBrains Mono', monospace;
}

/* Hero Banner */
.hero-banner {
    position: relative;
    overflow: hidden;
    padding: 1.8rem 2rem;
    border-radius: 20px;
    background: linear-gradient(135deg, rgba(15, 23, 42, 0.90) 0%, rgba(30, 41, 59, 0.65) 100%);
    border: 1px solid var(--border-glow);
    box-shadow: 0 20px 50px rgba(2, 6, 23, 0.55), inset 0 1px 0 rgba(255, 255, 255, 0.08);
    backdrop-filter: blur(16px);
    margin-bottom: 1.5rem;
    animation: fadeInUp 0.55s ease-out both;
}

.hero-banner::after {
    content: "";
    position: absolute;
    top: 0;
    left: 0;
    width: 60%;
    height: 100%;
    background: linear-gradient(90deg, transparent, rgba(56, 189, 248, 0.06), transparent);
    animation: shimmerSweep 6s ease-in-out infinite;
    pointer-events: none;
}

.hero-badge {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    padding: 5px 14px;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
    color: #7DD3FC;
    background: rgba(56, 189, 248, 0.12);
    border: 1px solid rgba(56, 189, 248, 0.28);
    margin-bottom: 0.8rem;
}

.hero-title {
    font-size: clamp(1.65rem, 2.7vw, 2.35rem);
    font-weight: 700;
    line-height: 1.18;
    margin: 0;
    background: linear-gradient(90deg, #F8FAFC 0%, #7DD3FC 50%, #A5B4FC 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.hero-sub {
    color: #CBD5E1;
    font-size: 0.98rem;
    line-height: 1.55;
    margin: 0;
    max-width: 820px;
}

/* Glass Cards */
.glass-panel {
    background: var(--bg-card);
    border: 1px solid var(--border-glass);
    border-radius: 18px;
    padding: 1.15rem 1.25rem;
    backdrop-filter: blur(14px);
    box-shadow: 0 12px 32px rgba(2, 6, 23, 0.40);
    transition: transform 0.25s ease, border-color 0.25s ease, box-shadow 0.25s ease;
    animation: fadeInUp 0.5s ease-out both;
}

.glass-panel:hover {
    border-color: rgba(56, 189, 248, 0.34);
    transform: translateY(-2px);
    box-shadow: 0 18px 38px rgba(2, 6, 23, 0.52);
}

.section-label {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.08rem;
    font-weight: 700;
    color: #E2E8F0;
    margin-bottom: 0.7rem;
    display: flex;
    align-items: center;
    gap: 8px;
}

/* File Uploader Dropzone */
div[data-testid="stFileUploader"] section {
    border: 1.5px dashed rgba(56, 189, 248, 0.42);
    border-radius: 16px;
    background: rgba(15, 23, 42, 0.55);
    transition: border-color 0.25s ease, background 0.25s ease;
}

div[data-testid="stFileUploader"] section:hover {
    border-color: #38BDF8;
    background: rgba(30, 41, 59, 0.65);
}

/* Primary Button */
div.stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #0EA5E9 0%, #6366F1 100%);
    color: #FFFFFF;
    border: none;
    border-radius: 12px;
    padding: 0.68rem 1.2rem;
    font-weight: 700;
    font-family: 'Space Grotesk', sans-serif;
    letter-spacing: 0.01em;
    box-shadow: 0 8px 24px rgba(14, 165, 233, 0.30);
    transition: transform 0.2s ease, box-shadow 0.2s ease, filter 0.2s ease;
}

div.stButton > button[kind="primary"]:hover {
    transform: translateY(-2px);
    box-shadow: 0 12px 28px rgba(99, 102, 241, 0.42);
    filter: brightness(1.07);
}

/* Empty State */
.empty-preview {
    border: 1.5px dashed rgba(148, 163, 184, 0.25);
    border-radius: 18px;
    padding: 3.1rem 1.5rem;
    text-align: center;
    background: rgba(15, 23, 42, 0.42);
    animation: fadeInUp 0.45s ease-out both;
}

.empty-icon {
    font-size: 2.5rem;
    margin-bottom: 0.65rem;
}

@keyframes eyeBlink {
    0%, 42%, 48%, 92%, 98%, 100% {
        transform: scaleY(1);
    }
    45%, 95% {
        transform: scaleY(0.08);
    }
}

@keyframes pupilGlance {
    0%, 100% {
        transform: translate(0px, 0px);
    }
    25% {
        transform: translate(4px, -1px);
    }
    55% {
        transform: translate(-4px, 1px);
    }
    78% {
        transform: translate(2px, 2px);
    }
}

.eyes-stage {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    gap: 16px;
    margin-bottom: 1rem;
}

.eye-orb {
    position: relative;
    width: 48px;
    height: 30px;
    border-radius: 50% / 58%;
    background: radial-gradient(circle at 50% 45%, #E0F2FE 0%, #7DD3FC 55%, #0284C7 100%);
    border: 2px solid rgba(56, 189, 248, 0.75);
    box-shadow: 0 0 20px rgba(56, 189, 248, 0.45), inset 0 2px 6px rgba(2, 6, 23, 0.35);
    display: flex;
    align-items: center;
    justify-content: center;
    overflow: hidden;
    animation: eyeBlink 4.6s ease-in-out infinite;
}

.eye-pupil {
    width: 15px;
    height: 15px;
    border-radius: 50%;
    background: radial-gradient(circle at 35% 35%, #38BDF8 0%, #0F172A 45%, #020617 100%);
    box-shadow: 0 0 8px rgba(15, 23, 42, 0.8);
    position: relative;
    animation: pupilGlance 5.5s ease-in-out infinite;
}

.eye-pupil::after {
    content: "";
    position: absolute;
    top: 3px;
    left: 3px;
    width: 4px;
    height: 4px;
    border-radius: 50%;
    background: #FFFFFF;
}

.empty-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.12rem;
    font-weight: 700;
    color: #E2E8F0;
    margin-bottom: 0.35rem;
}

.empty-desc {
    color: #94A3B8;
    font-size: 0.9rem;
    max-width: 420px;
    margin: 0 auto;
    line-height: 1.5;
}

/* Verdict Banner */
.verdict-card {
    border-radius: 18px;
    padding: 1.25rem 1.45rem;
    margin: 1rem 0 1.2rem 0;
    backdrop-filter: blur(14px);
    animation: fadeInUp 0.45s ease-out both;
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 1rem;
}

.verdict-normal {
    background: linear-gradient(135deg, rgba(16, 185, 129, 0.16), rgba(15, 23, 42, 0.82));
    border: 1px solid rgba(16, 185, 129, 0.42);
}

.verdict-warn {
    background: linear-gradient(135deg, rgba(245, 158, 11, 0.18), rgba(15, 23, 42, 0.82));
    border: 1px solid rgba(245, 158, 11, 0.46);
}

.verdict-danger {
    background: linear-gradient(135deg, rgba(244, 63, 94, 0.20), rgba(15, 23, 42, 0.84));
    border: 1px solid rgba(244, 63, 94, 0.50);
}

.verdict-info {
    background: linear-gradient(135deg, rgba(56, 189, 248, 0.16), rgba(15, 23, 42, 0.82));
    border: 1px solid rgba(56, 189, 248, 0.42);
}

.verdict-pill {
    display: inline-flex;
    align-items: center;
    gap: 10px;
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.32rem;
    font-weight: 700;
}

.pulse-dot {
    width: 11px;
    height: 11px;
    border-radius: 50%;
    display: inline-block;
    animation: pulseDot 1.6s ease-in-out infinite;
}

.verdict-meta {
    display: flex;
    flex-wrap: wrap;
    gap: 0.85rem;
}

.meta-chip {
    background: rgba(15, 23, 42, 0.72);
    border: 1px solid rgba(148, 163, 184, 0.2);
    border-radius: 12px;
    padding: 0.45rem 0.8rem;
    font-size: 0.83rem;
    color: #CBD5E1;
}

.meta-chip strong {
    color: #F8FAFC;
    font-family: 'JetBrains Mono', monospace;
}

/* Score Cards */
.score-card {
    background: rgba(15, 23, 42, 0.78);
    border: 1px solid var(--border-glass);
    border-radius: 16px;
    padding: 1.05rem 1.15rem;
    backdrop-filter: blur(12px);
    transition: transform 0.25s ease, border-color 0.25s ease;
    animation: fadeInUp 0.55s ease-out both;
}

.score-card:hover {
    transform: translateY(-3px);
    border-color: rgba(56, 189, 248, 0.4);
}

.score-head {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
    margin-bottom: 0.55rem;
}

.score-name {
    font-family: 'Space Grotesk', sans-serif;
    font-weight: 700;
    font-size: 0.96rem;
    color: #E2E8F0;
}

.score-badge {
    font-size: 0.72rem;
    font-weight: 700;
    padding: 3px 9px;
    border-radius: 999px;
    letter-spacing: 0.03em;
}

.score-value {
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.65rem;
    font-weight: 700;
    color: #F8FAFC;
    line-height: 1.15;
}

.score-sub {
    font-size: 0.78rem;
    color: #94A3B8;
    margin-top: 2px;
    margin-bottom: 0.7rem;
}

.bar-track {
    position: relative;
    height: 10px;
    border-radius: 999px;
    background: rgba(148, 163, 184, 0.18);
    overflow: visible;
}

.bar-fill {
    height: 100%;
    border-radius: 999px;
    animation: barGrow 0.75s cubic-bezier(0.22, 1, 0.36, 1) both;
}

.bar-threshold {
    position: absolute;
    top: -4px;
    width: 2px;
    height: 18px;
    background: #F8FAFC;
    box-shadow: 0 0 8px rgba(248, 250, 252, 0.85);
    border-radius: 2px;
}

.sidebar-card {
    background: rgba(15, 23, 42, 0.75);
    border: 1px solid rgba(148, 163, 184, 0.18);
    border-radius: 14px;
    padding: 0.85rem 0.95rem;
    font-size: 0.84rem;
    line-height: 1.55;
    margin-top: 0.5rem;
}

.footer-note {
    margin-top: 1.4rem;
    padding: 0.85rem 1.1rem;
    border-radius: 12px;
    background: rgba(15, 23, 42, 0.55);
    border: 1px solid rgba(148, 163, 184, 0.14);
    color: #94A3B8;
    font-size: 0.82rem;
    line-height: 1.5;
}
</style>
"""


def _show_image(image: Any, caption: str | None = None) -> None:
    """Tampilkan gambar kompatibel dengan Streamlit 1.35 dan versi lebih baru."""
    params = inspect.signature(st.image).parameters
    kwargs: dict[str, Any] = {}
    if caption is not None:
        kwargs["caption"] = caption
    if "use_container_width" in params:
        kwargs["use_container_width"] = True
    elif "use_column_width" in params:
        kwargs["use_column_width"] = True
    st.image(image, **kwargs)


def _check_dependencies() -> list[str]:
    missing: list[str] = []
    for mod in ("torch", "timm", "cv2", "PIL"):
        if importlib.util.find_spec(mod) is None:
            missing.append(mod)
    return missing


def _pick_local_zip_dialog() -> str:
    """Buka dialog pemilih file Windows tanpa batas ukuran upload browser."""
    script = (
        "import tkinter as tk; from tkinter import filedialog; "
        "root = tk.Tk(); root.withdraw(); root.attributes('-topmost', True); "
        "path = filedialog.askopenfilename("
        "title='Pilih paket_model_untuk_demo.zip', "
        "filetypes=[('File ZIP Model', '*.zip'), ('Semua File', '*.*')]); "
        "root.destroy(); print(path or '')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=120,
    )
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.strip() or "Dialog pemilih file gagal dibuka.")
    return proc.stdout.strip()


@st.cache_resource(show_spinner="Memuat model GA-CNN dan ViT ke memori...")
def _load_engine(model_dir_str: str):
    from model_engine import DrowsinessEngine

    return DrowsinessEngine(Path(model_dir_str), ASSETS_DIR)


def _render_score_card(name: str, score: float, threshold: float, decision: str) -> str:
    if decision == "MENGANTUK":
        color = "#F43F5E"
        bg_badge = "rgba(244, 63, 94, 0.18)"
        grad = "linear-gradient(90deg, #FB7185, #F43F5E)"
    elif decision == "PERIKSA ULANG":
        color = "#F59E0B"
        bg_badge = "rgba(245, 158, 11, 0.18)"
        grad = "linear-gradient(90deg, #FBBF24, #F59E0B)"
    else:
        color = "#10B981"
        bg_badge = "rgba(16, 185, 129, 0.18)"
        grad = "linear-gradient(90deg, #34D399, #10B981)"

    score_pct = max(0.0, min(100.0, score * 100.0))
    thresh_pct = max(0.0, min(100.0, threshold * 100.0))
    display_name = "Fusi (Utama)" if name == "Fusi" else name

    return f"""
    <div class="score-card">
        <div class="score-head">
            <span class="score-name">{html.escape(display_name)}</span>
            <span class="score-badge" style="color:{color}; background:{bg_badge}; border:1px solid {color}55;">
                {html.escape(decision)}
            </span>
        </div>
        <div class="score-value">{score:.4f}</div>
        <div class="score-sub">Peluang mengantuk <span class="mono">({score_pct:.1f}%)</span> • Ambang <span class="mono">{threshold:.4f}</span></div>
        <div class="bar-track">
            <div class="bar-fill" style="width:{score_pct:.1f}%; background:{grad};"></div>
            <div class="bar-threshold" style="left:calc({thresh_pct:.1f}% - 1px);" title="Ambang: {threshold:.4f}"></div>
        </div>
    </div>
    """


def _render_verdict_banner(result: dict[str, Any]) -> str:
    status = result["status"]
    decision = result["keputusan_utama"]

    if status == "WAJAH TIDAK DITEMUKAN":
        card_cls = "verdict-warn"
        dot_color = "#F59E0B"
        title = "Wajah Tidak Terdeteksi"
        subtitle = (
            "Detektor tidak menemukan wajah pada foto. Coba unggah foto lebih terang/jelas "
            "atau centang 'Wajah sudah dipotong dekat (wajah saja)'."
        )
        chips = f'<div class="meta-chip">Detektor: <strong>{html.escape(result["detector_name"])}</strong></div>'
    elif status == "TUNDA KEPUTUSAN":
        card_cls = "verdict-info"
        dot_color = "#38BDF8"
        title = "Tunda Keputusan — Foto Terlalu Gelap"
        subtitle = "Rata-rata kecerahan wajah di bawah batas minimal (25.0). Gunakan foto dengan pencahayaan lebih baik."
        chips = (
            f'<div class="meta-chip">Kecerahan: <strong>{result["gray_mean"]}</strong></div>'
            f'<div class="meta-chip">Detektor: <strong>{html.escape(result["detector_name"])}</strong></div>'
        )
    else:
        if decision == "MENGANTUK":
            card_cls = "verdict-danger"
            dot_color = "#F43F5E"
            title = "TERINDIKASI MENGANTUK"
        elif decision == "PERIKSA ULANG":
            card_cls = "verdict-warn"
            dot_color = "#F59E0B"
            title = "PERIKSA ULANG (DEKAT AMBANG)"
        else:
            card_cls = "verdict-normal"
            dot_color = "#10B981"
            title = "TIDAK MENGANTUK (NORMAL)"

        subtitle = result["report_json"]["status"]
        fusi_score = result["scores"]["Fusi"]
        fusi_thresh = result["thresholds"]["Fusi"]
        conf_str = (
            f"{result['face_confidence']:.3f}"
            if result["face_confidence"] is not None
            else "-"
        )
        chips = (
            f'<div class="meta-chip">Skor Fusi: <strong>{fusi_score:.4f}</strong></div>'
            f'<div class="meta-chip">Ambang: <strong>{fusi_thresh:.4f}</strong></div>'
            f'<div class="meta-chip">Kecerahan: <strong>{result["gray_mean"]}</strong></div>'
            f'<div class="meta-chip">Detektor: <strong>{html.escape(result["detector_name"])}</strong> ({conf_str})</div>'
        )

    return f"""
    <div class="verdict-card {card_cls}">
        <div>
            <div class="verdict-pill" style="color:{dot_color};">
                <span class="pulse-dot" style="background:{dot_color};"></span>
                <span>{html.escape(title)}</span>
            </div>
            <div style="color:#CBD5E1; font-size:0.9rem; margin-top:0.35rem;">
                {html.escape(subtitle)}
            </div>
        </div>
        <div class="verdict-meta">{chips}</div>
    </div>
    """


def main() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    missing_deps = _check_dependencies()
    if missing_deps:
        st.error(
            "Paket Python berikut belum tersedia di environment ini: "
            + ", ".join(missing_deps)
        )
        st.code(
            "pip install --no-deps torchvision==0.20.1 timm==1.0.20",
            language="bash",
        )
        st.stop()

    from model_engine import (
        extract_model_zip,
        extract_model_zip_path,
        find_default_model_dir,
        validate_model_dir,
    )

    current_dir = st.session_state.get("active_model_dir", "")
    if not current_dir or not validate_model_dir(Path(current_dir))[0]:
        default_dir = find_default_model_dir(APP_DIR)
        st.session_state["active_model_dir"] = str(default_dir) if default_dir else ""

    active_dir_str = st.session_state.get("active_model_dir", "")
    engine = None
    load_error: str | None = None
    if active_dir_str and validate_model_dir(Path(active_dir_str))[0]:
        try:
            engine = _load_engine(active_dir_str)
        except Exception as exc:
            load_error = str(exc)
            engine = None

    if engine is not None:
        status_badge = '<span style="color:#10B981;">● Model Siap</span>'
    else:
        status_badge = '<span style="color:#F59E0B;">● Model Belum Dimuat</span>'

    st.markdown(
        f"""
        <div class="hero-banner">
            <div class="hero-badge">
                <span>⚡ GA-CNN Transfer</span>
                <span>•</span>
                <span>ViT CT-WGAP-ECPE</span>
                <span>•</span>
                <span>Model Fusi Lokal</span>
                <span>•</span>
                {status_badge}
            </div>
            <h1 class="hero-title">Deteksi Kantuk Pengemudi dari Foto</h1>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.markdown("### ⚙️ Paket Model & Tampilan")
        if engine is not None:
            st.markdown(
                f"""
                <div class="sidebar-card">
                    <div><strong>Status:</strong> <span style="color:#10B981;">● Model Siap</span></div>
                    <div><strong>Perangkat:</strong> <span class="mono">{html.escape(str(engine.device).upper())}</span></div>
                    <div><strong>Backbone ViT:</strong> <span class="mono">{html.escape(str(engine.vit_backbone))}</span></div>
                    <div><strong>Bobot Fusi GA-CNN:</strong> <span class="mono">{engine.fusion_weight:.3f}</span></div>
                    <div><strong>Ambang Fusi:</strong> <span class="mono">{float(engine.thresholds['Fusi']):.4f}</span></div>
                    <div><strong>Detektor Wajah:</strong> {html.escape(engine.face_detector.backend_name)}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        elif load_error:
            st.error(f"Gagal memuat model: {load_error}")
        else:
            st.info(
                "Belum ada paket model aktif. Unggah `paket_model_untuk_demo.zip` "
                "atau pilih folder hasil di bawah ini."
            )

        st.markdown("<div style='height:0.6rem'></div>", unsafe_allow_html=True)
        show_attention = st.toggle(
            "Tampilkan peta atensi ViT (WGAP)",
            value=True,
            help="Menampilkan area wajah yang paling diperhatikan oleh layer Weighted Global Average Pooling pada ViT.",
        )

        st.markdown("---")
        with st.expander("🔄 Ganti / Muat Ulang Paket Model", expanded=(engine is None)):
            if st.button(
                "📂 Pilih File ZIP dari Komputer (Tanpa Batas)",
                use_container_width=True,
                help="Memilih file paket_model_untuk_demo.zip langsung dari komputer tanpa terkena batas ukuran upload browser.",
            ):
                try:
                    picked_zip = _pick_local_zip_dialog()
                    if picked_zip:
                        with st.spinner("Mengekstrak paket model ZIP..."):
                            extracted = extract_model_zip_path(
                                Path(picked_zip), DEFAULT_LOCAL_EXTRACT_DIR
                            )
                        st.session_state["active_model_dir"] = str(extracted)
                        st.cache_resource.clear()
                        st.rerun()
                except Exception as exc:
                    st.error(f"Gagal memuat ZIP lokal: {exc}")

            current_limit = int(st.get_option("server.maxUploadSize") or 200)
            if current_limit < 1024:
                st.warning(
                    f"Server Streamlit saat ini masih memakai batas unggah {current_limit} MB. "
                    "Gunakan tombol **Pilih File ZIP dari Komputer (Tanpa Batas)** di atas, "
                    "atau tutup lalu jalankan ulang `Jalankan_Demo_Streamlit.bat` agar batas unggah menjadi 1 GB."
                )

            uploaded_zip = st.file_uploader(
                "Atau seret paket_model_untuk_demo.zip ke sini (sekali saja)",
                type=["zip"],
                key="model_zip_uploader",
                help="Berkas akan diekstrak ke folder demo_kantuk_model agar otomatis terbaca saat aplikasi dibuka lagi.",
            )
            if uploaded_zip is not None:
                zip_sig = (uploaded_zip.name, uploaded_zip.size)
                if st.session_state.get("last_zip_sig") != zip_sig:
                    try:
                        extracted = extract_model_zip(
                            uploaded_zip.getvalue(), DEFAULT_LOCAL_EXTRACT_DIR
                        )
                        st.session_state["active_model_dir"] = str(extracted)
                        st.session_state["last_zip_sig"] = zip_sig
                        st.cache_resource.clear()
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Gagal mengekstrak ZIP: {exc}")

            custom_path = st.text_input(
                "Atau isi lokasi folder model / file .zip",
                value=st.session_state.get("active_model_dir", ""),
                placeholder=r"D:\FINAL_PROJEK_KANTUK_HASIL",
            )
            if st.button("Muat dari Lokasi Ini", use_container_width=True):
                cleaned = custom_path.strip().strip('"')
                if not cleaned:
                    st.warning("Masukkan lokasi folder model atau file .zip terlebih dahulu.")
                else:
                    p = Path(cleaned).expanduser()
                    if p.is_file() and p.suffix.lower() == ".zip":
                        try:
                            with st.spinner("Mengekstrak paket model ZIP..."):
                                extracted = extract_model_zip_path(
                                    p, DEFAULT_LOCAL_EXTRACT_DIR
                                )
                            st.session_state["active_model_dir"] = str(extracted)
                            st.cache_resource.clear()
                            st.rerun()
                        except Exception as exc:
                            st.error(f"ZIP tidak valid: {exc}")
                    else:
                        ok, missing = validate_model_dir(p)
                        if ok:
                            st.session_state["active_model_dir"] = str(p.resolve())
                            st.cache_resource.clear()
                            st.rerun()
                        else:
                            st.error(
                                "Berkas wajib belum lengkap di folder tersebut: "
                                + ", ".join(missing)
                            )

    # Tata letak 2 kolom (Input kiri, Hasil kotak wajah kanan)
    col_left, col_right = st.columns([1.0, 1.2], gap="large")

    with col_left:
        st.markdown(
            '<div class="section-label">📤 Unggah Foto Wajah</div>',
            unsafe_allow_html=True,
        )
        uploaded_photo = st.file_uploader(
            "Unggah foto wajah (JPG / PNG / WEBP / BMP)",
            type=["jpg", "jpeg", "png", "webp", "bmp"],
            key="photo_uploader",
            help="Hanya menerima unggahan file gambar. Foto sebaiknya memperlihatkan satu wajah dengan jelas.",
        )

        already_cropped = st.checkbox(
            "Wajah sudah dipotong dekat (wajah saja)",
            value=False,
            help="Centang opsi ini jika gambar yang Anda unggah sudah berupa potongan wajah dari dekat.",
        )

        inspect_clicked = st.button(
            "🔍 Periksa Foto",
            type="primary",
            use_container_width=True,
            disabled=(uploaded_photo is None or engine is None),
        )

        if uploaded_photo is not None:
            with Image.open(uploaded_photo) as raw_img:
                preview_im = ImageOps.exif_transpose(raw_img).convert("RGB")
            st.caption(
                f"Berkas: **{uploaded_photo.name}** • Resolusi: `{preview_im.width} × {preview_im.height}` px"
            )
            _show_image(preview_im, caption="Foto asli yang diunggah")
        else:
            st.markdown(
                """
                <div class="glass-panel" style="margin-top:0.6rem;">
                    <div style="font-weight:600; color:#E2E8F0; margin-bottom:0.35rem;">Tips Foto Terbaik</div>
                    <div style="color:#94A3B8; font-size:0.87rem; line-height:1.55;">
                        • Gunakan foto dengan pencahayaan cukup dan wajah menghadap ke depan.<br>
                        • Jika foto sudah terpotong dekat sebatas wajah, aktifkan centang <strong>Wajah sudah dipotong dekat (wajah saja)</strong>.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    if inspect_clicked and uploaded_photo is not None and engine is not None:
        try:
            with Image.open(uploaded_photo) as raw_img:
                pil_photo = ImageOps.exif_transpose(raw_img).convert("RGB")
            with st.spinner("Mendeteksi wajah dan menjalankan GA-CNN + ViT..."):
                result = engine.predict(pil_photo, already_cropped=already_cropped)
            st.session_state["last_result"] = result
            st.session_state["last_photo_id"] = (
                uploaded_photo.name,
                uploaded_photo.size,
                already_cropped,
            )
        except Exception as exc:
            st.session_state["last_result"] = {"error": str(exc)}

    result_data = st.session_state.get("last_result")

    with col_right:
        st.markdown(
            '<div class="section-label">🖼️ Hasil Deteksi & Kotak Wajah</div>',
            unsafe_allow_html=True,
        )
        if not result_data:
            st.markdown(
                """
                <div class="empty-preview">
                    <div class="eyes-stage" aria-hidden="true">
                        <div class="eye-orb"><div class="eye-pupil"></div></div>
                        <div class="eye-orb"><div class="eye-pupil"></div></div>
                    </div>
                    <div class="empty-title">Belum Ada Foto yang Diperiksa</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        elif "error" in result_data:
            st.error(f"Gagal memeriksa foto: {result_data['error']}")
        else:
            _show_image(
                result_data["annotated_image"],
                caption="Foto dengan kotak wajah dan keputusan model Fusi",
            )
            if result_data.get("crop_gray_preview") is not None:
                sub_a, sub_b = st.columns(2, gap="medium")
                with sub_a:
                    _show_image(
                        result_data["crop_gray_preview"],
                        caption="Input GA-CNN (Grayscale 48×48)",
                    )
                with sub_b:
                    if show_attention and result_data.get("attention_overlay") is not None:
                        _show_image(
                            result_data["attention_overlay"],
                            caption="Peta Atensi ViT (WGAP 224×224)",
                        )
                    elif result_data.get("crop_rgb_preview") is not None:
                        _show_image(
                            result_data["crop_rgb_preview"],
                            caption="Input ViT (RGB 224×224)",
                        )

    if result_data and "error" not in result_data:
        st.markdown(_render_verdict_banner(result_data), unsafe_allow_html=True)

        if result_data.get("low_light_warning") and result_data["status"] == "OK":
            st.warning(
                f"Pencahayaan wajah tergolong redup (rata-rata kecerahan {result_data['gray_mean']}). "
                "Hasil tetap ditampilkan, namun periksa ulang bila ragu."
            )

        if result_data.get("scores"):
            st.markdown(
                '<div class="section-label" style="margin-top:0.4rem;">📊 Skor & Keputusan Tiap Model</div>',
                unsafe_allow_html=True,
            )
            card_cols = st.columns(3, gap="medium")
            for idx, model_name in enumerate(
                ("Fusi", "GA-CNN transfer", "ViT ct_wgap_ecpe")
            ):
                with card_cols[idx]:
                    st.markdown(
                        _render_score_card(
                            model_name,
                            result_data["scores"][model_name],
                            result_data["thresholds"][model_name],
                            result_data["decisions"][model_name],
                        ),
                        unsafe_allow_html=True,
                    )

            st.markdown("<div style='height:0.8rem'></div>", unsafe_allow_html=True)
            df_rows = pd.DataFrame(result_data["table_rows"])
            st.dataframe(df_rows, use_container_width=True, hide_index=True)

        with st.expander("🧾 Lihat Detail Laporan JSON"):
            st.json(result_data["report_json"])


if __name__ == "__main__":
    main()
