import base64
import os
import cv2
import numpy as np
import streamlit as st
import streamlit.components.v1 as components
from PIL import Image

from src.pipeline import (
    FilterConfig,
    apply_baseline_filter,
    apply_natural_face_filter,
    compute_no_reference_metrics,
    get_ablation_scenarios,
)

st.set_page_config(
    page_title="RAMM.py Studio",
    layout="wide",
    initial_sidebar_state="expanded",
)

STUDIO_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}
.stApp {
    background-image: radial-gradient(ellipse 80% 35% at 50% 0%, rgba(168, 85, 247, 0.10) 0%, transparent 70%);
}
section[data-testid="stSidebar"] {
    background-image: linear-gradient(180deg, rgba(243, 166, 131, 0.08) 0%, rgba(168, 85, 247, 0.11) 100%);
    border-right: 1px solid rgba(192, 132, 252, 0.22);
}
.hero-bar {
    background: linear-gradient(135deg, rgba(243, 166, 131, 0.11) 0%, rgba(168, 85, 247, 0.14) 100%);
    border: 1px solid rgba(192, 132, 252, 0.28);
    border-radius: 14px;
    padding: 20px 24px;
    margin-bottom: 20px;
    text-align: center;
}
.brand-wrap {
    display: flex;
    align-items: baseline;
    justify-content: center;
    gap: 10px;
}
.brand-main {
    font-size: 1.75rem;
    font-weight: 800;
    letter-spacing: -0.03em;
    color: var(--text-color);
}
.brand-accent {
    font-size: 1.75rem;
    font-weight: 800;
    letter-spacing: -0.03em;
    background: linear-gradient(90deg, #f3a683 0%, #d977a5 50%, #a855f7 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.brand-desc {
    font-size: 0.88rem;
    color: var(--text-color);
    opacity: 0.68;
    margin-top: 4px;
}
.stTabs [data-baseweb="tab-highlight"] {
    background: linear-gradient(90deg, #f3a683 0%, #a855f7 100%) !important;
}
.stDownloadButton > button {
    background: linear-gradient(90deg, rgba(243, 166, 131, 0.16) 0%, rgba(168, 85, 247, 0.18) 100%);
    border: 1px solid rgba(192, 132, 252, 0.45);
    color: var(--text-color);
    font-weight: 600;
    border-radius: 8px;
}
.stDownloadButton > button:hover {
    border-color: #c084fc;
    background: linear-gradient(90deg, rgba(243, 166, 131, 0.28) 0%, rgba(168, 85, 247, 0.30) 100%);
}
.img-caption {
    font-size: 0.85rem;
    font-weight: 600;
    color: var(--text-color);
    opacity: 0.85;
    margin-bottom: 6px;
}
.comp-card {
    background-color: var(--secondary-background-color);
    border: 1px solid rgba(128, 128, 128, 0.22);
    border-radius: 12px;
    padding: 10px;
    margin-bottom: 16px;
}
.comp-card-featured {
    padding: 2px;
    border-radius: 13px;
    background: linear-gradient(135deg, #f3a683 0%, #d977a5 50%, #a855f7 100%);
    margin-bottom: 16px;
    box-shadow: 0 8px 24px rgba(168, 85, 247, 0.18);
}
.comp-featured-inner {
    background-color: var(--secondary-background-color);
    border-radius: 11px;
    padding: 10px;
}
.comp-img {
    width: 100%;
    height: auto;
    border-radius: 8px;
    display: block;
}
.comp-footer {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-top: 10px;
    gap: 8px;
}
.comp-title {
    font-size: 0.85rem;
    font-weight: 600;
    color: var(--text-color);
}
.comp-time {
    font-size: 0.75rem;
    color: var(--text-color);
    opacity: 0.6;
}
.comp-badge {
    font-size: 0.68rem;
    font-weight: 600;
    padding: 2px 8px;
    border-radius: 999px;
    background: linear-gradient(90deg, #f3a683 0%, #a855f7 100%);
    color: #ffffff;
}
.stat-meta {
    background: linear-gradient(135deg, rgba(243, 166, 131, 0.08) 0%, rgba(168, 85, 247, 0.08) 100%);
    border: 1px solid rgba(192, 132, 252, 0.22);
    border-radius: 10px;
    padding: 10px 16px;
    font-size: 0.84rem;
    color: var(--text-color);
    margin-bottom: 18px;
    display: flex;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 12px;
}
</style>
"""
st.markdown(STUDIO_CSS, unsafe_allow_html=True)

st.markdown("""
<div class="hero-bar">
    <div class="brand-wrap">
        <span class="brand-main">RAMM.py</span>
        <span class="brand-accent">Studio</span>
    </div>
    <div class="brand-desc">Natural Portrait Retouching & Tone Enhancement</div>
</div>
""", unsafe_allow_html=True)

def encode_img_b64(img_bgr, quality=90):
    ok, buf = cv2.imencode(".jpg", img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        return ""
    return base64.b64encode(buf.tobytes()).decode("utf-8")

def render_split_slider(before_bgr, after_bgr):
    b64_before = encode_img_b64(before_bgr, 92)
    b64_after = encode_img_b64(after_bgr, 92)
    h, w = before_bgr.shape[:2]
    max_w = 540
    frame_h = int(max_w * (h / max(1, w))) + 18

    html_code = f"""
    <style>
        * {{ box-sizing: border-box; margin: 0; padding: 0; }}
        body {{
            background: transparent;
            display: flex;
            justify-content: center;
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
        }}
        .frame-border {{
            width: 100%;
            max-width: {max_w}px;
            padding: 2px;
            border-radius: 16px;
            background: linear-gradient(135deg, #f3a683 0%, #c084fc 100%);
            box-shadow: 0 12px 32px rgba(0, 0, 0, 0.25);
        }}
        .compare-box {{
            position: relative;
            width: 100%;
            overflow: hidden;
            border-radius: 14px;
            cursor: ew-resize;
            user-select: none;
            background: #111;
        }}
        .img-base {{
            display: block;
            width: 100%;
            height: auto;
            pointer-events: none;
        }}
        .img-overlay {{
            position: absolute;
            top: 0;
            left: 0;
            width: 50%;
            height: 100%;
            overflow: hidden;
            pointer-events: none;
        }}
        .img-overlay img {{
            display: block;
            height: 100%;
            max-width: none;
            pointer-events: none;
        }}
        .pill {{
            position: absolute;
            top: 14px;
            padding: 5px 12px;
            border-radius: 999px;
            font-size: 12px;
            font-weight: 600;
            backdrop-filter: blur(8px);
            pointer-events: none;
        }}
        .pill-before {{
            left: 14px;
            background: rgba(15, 15, 20, 0.65);
            color: #f8fafc;
            border: 1px solid rgba(255, 255, 255, 0.2);
        }}
        .pill-after {{
            right: 14px;
            background: linear-gradient(90deg, rgba(243, 166, 131, 0.92), rgba(168, 85, 247, 0.92));
            color: #ffffff;
        }}
        .divider {{
            position: absolute;
            top: 0;
            left: 50%;
            width: 2px;
            height: 100%;
            background: rgba(255, 255, 255, 0.92);
            transform: translateX(-50%);
            pointer-events: none;
        }}
        .handle {{
            position: absolute;
            top: 50%;
            left: 50%;
            transform: translate(-50%, -50%);
            width: 38px;
            height: 38px;
            border-radius: 50%;
            background: #ffffff;
            color: #18181b;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 13px;
            font-weight: 700;
            box-shadow: 0 4px 14px rgba(0, 0, 0, 0.4);
        }}
    </style>

    <div class="frame-border">
        <div class="compare-box" id="cbox">
            <img src="data:image/jpeg;base64,{b64_after}" class="img-base" id="imgAfter" />
            <div class="img-overlay" id="overlay">
                <img src="data:image/jpeg;base64,{b64_before}" id="imgBefore" />
            </div>
            <span class="pill pill-before">Sebelum</span>
            <span class="pill pill-after">Sesudah</span>
            <div class="divider" id="divider">
                <div class="handle">&lsaquo;&rsaquo;</div>
            </div>
        </div>
    </div>

    <script>
        const box = document.getElementById("cbox");
        const overlay = document.getElementById("overlay");
        const divider = document.getElementById("divider");
        const imgBefore = document.getElementById("imgBefore");

        function syncWidth() {{
            imgBefore.style.width = box.offsetWidth + "px";
        }}
        window.addEventListener("load", syncWidth);
        new ResizeObserver(syncWidth).observe(box);

        let dragging = false;
        function updatePos(clientX) {{
            const rect = box.getBoundingClientRect();
            let pct = ((clientX - rect.left) / rect.width) * 100;
            pct = Math.max(0, Math.min(100, pct));
            overlay.style.width = pct + "%";
            divider.style.left = pct + "%";
        }}

        box.addEventListener("mousedown", (e) => {{ dragging = true; updatePos(e.clientX); }});
        window.addEventListener("mousemove", (e) => {{ if (dragging) updatePos(e.clientX); }});
        window.addEventListener("mouseup", () => {{ dragging = false; }});

        box.addEventListener("touchstart", (e) => {{ dragging = true; updatePos(e.touches[0].clientX); }});
        window.addEventListener("touchmove", (e) => {{ if (dragging) updatePos(e.touches[0].clientX); }});
        window.addEventListener("touchend", () => {{ dragging = false; }});
    </script>
    """
    components.html(html_code, height=frame_h)

st.sidebar.subheader("Sumber Foto")
source_mode = st.sidebar.radio(
    "Pilih sumber foto",
    ["Galeri Sampel", "Unggah Foto", "Kamera"],
    label_visibility="collapsed",
)

img_bgr = None
img_name = "hasil_filter.png"

if source_mode == "Unggah Foto":
    uploaded = st.sidebar.file_uploader("Pilih gambar (JPG/PNG)", type=["jpg", "jpeg", "png"])
    if uploaded is not None:
        pil_im = Image.open(uploaded).convert("RGB")
        img_bgr = cv2.cvtColor(np.array(pil_im), cv2.COLOR_RGB2BGR)
        img_name = f"edited_{os.path.splitext(uploaded.name)[0]}.png"

elif source_mode == "Kamera":
    camera_photo = st.camera_input("Ambil Foto")
    if camera_photo is not None:
        pil_im = Image.open(camera_photo).convert("RGB")
        img_bgr = cv2.cvtColor(np.array(pil_im), cv2.COLOR_RGB2BGR)
        img_name = "edited_camera.png"

else:
    sample_dir = "data/samples"
    sample_files = (
        sorted([f for f in os.listdir(sample_dir) if f.lower().endswith((".jpg", ".jpeg", ".png"))])
        if os.path.exists(sample_dir)
        else []
    )
    if sample_files:
        chosen = st.sidebar.selectbox("Pilih sampel", sample_files)
        img_bgr = cv2.imread(os.path.join(sample_dir, chosen))
        img_name = f"edited_{os.path.splitext(chosen)[0]}.png"
    else:
        st.sidebar.info("Folder data/samples kosong.")

st.sidebar.divider()
st.sidebar.subheader("Penyesuaian Filter")

default_cfg = FilterConfig()

with st.sidebar.expander("Pencahayaan & Kontras", expanded=True):
    enable_gamma = st.checkbox("Koreksi Gamma Otomatis", value=default_cfg.enable_gamma)
    enable_clahe = st.checkbox("Perataan Kontras (CLAHE)", value=default_cfg.enable_clahe)
    clip_limit = st.slider("Intensitas Kontras", 1.0, 4.0, float(default_cfg.clahe_clip_limit), 0.1)

with st.sidebar.expander("Penghalusan Kulit", expanded=True):
    enable_bilateral = st.checkbox("Aktifkan Penghalusan (Bilateral)", value=default_cfg.enable_bilateral)
    bilateral_d = st.slider("Radius Filter", 3, 15, int(default_cfg.bilateral_d), 2)
    sigma_color = st.slider("Tingkat Kehalusan", 15, 120, int(default_cfg.bilateral_sigma_color), 5)

with st.sidebar.expander("Ketajaman Detail", expanded=True):
    enable_unsharp = st.checkbox("Pertajam Mata & Bibir", value=default_cfg.enable_unsharp)
    unsharp_amount = st.slider("Tingkat Ketajaman", 0.0, 1.5, float(default_cfg.unsharp_amount), 0.05)

with st.sidebar.expander("Segmentasi Kulit", expanded=False):
    enable_skin_mask = st.checkbox("Isolasi Area Kulit (YCbCr)", value=default_cfg.enable_skin_mask)
    enable_face_roi = st.checkbox("Batasi Area Wajah (Face ROI)", value=default_cfg.enable_face_roi)

active_cfg = FilterConfig(
    enable_gamma=enable_gamma,
    enable_clahe=enable_clahe,
    enable_skin_mask=enable_skin_mask,
    enable_face_roi=enable_face_roi,
    enable_bilateral=enable_bilateral,
    enable_unsharp=enable_unsharp,
    clahe_clip_limit=clip_limit,
    bilateral_d=bilateral_d,
    bilateral_sigma_color=float(sigma_color),
    bilateral_sigma_space=float(sigma_color),
    unsharp_amount=unsharp_amount,
)

if img_bgr is not None:
    h_orig, w_orig = img_bgr.shape[:2]
    if max(h_orig, w_orig) > 1024:
        scale = 1024.0 / max(h_orig, w_orig)
        img_bgr = cv2.resize(img_bgr, (int(w_orig * scale), int(h_orig * scale)), interpolation=cv2.INTER_AREA)

    H, W = img_bgr.shape[:2]

    out = apply_natural_face_filter(img_bgr, active_cfg)
    final_bgr = out["result_bgr"]
    metrics = compute_no_reference_metrics(img_bgr, final_bgr, out["mask_biner"])

    tab_editor, tab_masks, tab_stats, tab_compare = st.tabs([
        "Editor",
        "Layer Mask",
        "Statistik",
        "Perbandingan",
    ])

    with tab_editor:
        ed_c1, ed_c2 = st.columns([3, 1])
        with ed_c1:
            view_mode = st.radio(
                "Mode Pratinjau",
                ["Berdampingan", "Split Slider"],
                horizontal=True,
                label_visibility="collapsed",
            )
        with ed_c2:
            ok_enc, buf_png = cv2.imencode(".png", final_bgr)
            if ok_enc:
                st.download_button(
                    label="Simpan Hasil (PNG)",
                    data=buf_png.tobytes(),
                    file_name=img_name,
                    mime="image/png",
                )

        if view_mode == "Berdampingan":
            col_before, col_after = st.columns(2)
            with col_before:
                st.markdown('<div class="img-caption">Sebelum</div>', unsafe_allow_html=True)
                st.image(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB), width="stretch")
            with col_after:
                st.markdown('<div class="img-caption">Sesudah</div>', unsafe_allow_html=True)
                st.image(cv2.cvtColor(final_bgr, cv2.COLOR_BGR2RGB), width="stretch")
        else:
            render_split_slider(img_bgr, final_bgr)

    with tab_masks:
        c1, c2, c3 = st.columns(3)
        with c1:
            st.caption("Mask Biner Kulit")
            st.image(out["mask_biner"], width="stretch")
        with c2:
            st.caption("Mask Transisi Halus")
            st.image((out["mask_halus"] * 255).astype(np.uint8), width="stretch")
        with c3:
            st.caption("Mask Penajaman Detail")
            if out["mask_sharp"] is not None:
                st.image((out["mask_sharp"] * 255).astype(np.uint8), width="stretch")
            else:
                st.info("Masking kulit tidak aktif.")

    with tab_stats:
        st.markdown(
            f"""
            <div class="stat-meta">
                <div>Resolusi: <b>{W} x {H} px</b></div>
                <div>Kondisi Pencahayaan: <b>{out['gamma_status']}</b></div>
                <div>Waktu Proses: <b>{out['elapsed_ms']:.1f} ms</b></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        delta_mean = metrics["mean_y_after"] - metrics["mean_y_before"]
        delta_std = metrics["std_y_after"] - metrics["std_y_before"]
        delta_skin = metrics["lapvar_skin_after"] - metrics["lapvar_skin_before"]
        delta_feat = metrics["lapvar_nonskin_after"] - metrics["lapvar_nonskin_before"]

        s1, s2, s3, s4 = st.columns(4)
        s1.metric("Kecerahan Rata-Rata", f"{metrics['mean_y_after']:.1f}", f"{delta_mean:+.1f}")
        s2.metric("Rentang Kontras", f"{metrics['std_y_after']:.1f}", f"{delta_std:+.1f}")
        s3.metric("Tekstur Kulit", f"{metrics['lapvar_skin_after']:.1f}", f"{delta_skin:+.1f}", delta_color="inverse")
        s4.metric("Ketajaman Fitur", f"{metrics['lapvar_nonskin_after']:.1f}", f"{delta_feat:+.1f}")

    with tab_compare:
        scenarios = get_ablation_scenarios(active_cfg)
        label_map = {
            "Baseline": "Baseline (HistEq + Gaussian)",
            "Metode_Usulan": "Filter Penuh",
            "Ablasi_1_Tanpa_CLAHE": "Tanpa CLAHE & Gamma",
            "Ablasi_2_Tanpa_Segmentasi": "Tanpa Segmentasi Kulit",
            "Ablasi_3_Tanpa_Unsharp": "Tanpa Penajaman Detail",
            "Ablasi_4_Ruang_RGB": "Pemrosesan Ruang RGB",
        }
        cols_top = st.columns(3)
        cols_bot = st.columns(3)
        all_cols = cols_top + cols_bot

        for col, (scen_name, scen_cfg) in zip(all_cols, scenarios.items()):
            with col:
                if scen_name == "Baseline":
                    res = apply_baseline_filter(img_bgr)
                else:
                    res = apply_natural_face_filter(img_bgr, scen_cfg)

                b64_res = encode_img_b64(res["result_bgr"], 88)
                title = label_map.get(scen_name, scen_name)
                ms = res["elapsed_ms"]

                if scen_name == "Metode_Usulan":
                    st.markdown(
                        f"""
                        <div class="comp-card-featured">
                            <div class="comp-featured-inner">
                                <img src="data:image/jpeg;base64,{b64_res}" class="comp-img" />
                                <div class="comp-footer">
                                    <span class="comp-title">{title}</span>
                                    <span class="comp-badge">Rekomendasi</span>
                                </div>
                                <div class="comp-time">{ms:.1f} ms</div>
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown(
                        f"""
                        <div class="comp-card">
                            <img src="data:image/jpeg;base64,{b64_res}" class="comp-img" />
                            <div class="comp-footer">
                                <span class="comp-title">{title}</span>
                            </div>
                            <div class="comp-time">{ms:.1f} ms</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

else:
    st.info("Pilih foto dari galeri sampel, unggah foto, atau gunakan kamera untuk memulai.")