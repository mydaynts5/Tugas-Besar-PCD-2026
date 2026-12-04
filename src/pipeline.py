"""
core_filter.py (v2.1 - Full File, Hybrid Face ROI + Adaptive Fallback + Cored Unsharp Masking)
Modul inti Computer Vision untuk Filter Wajah Alami berbasis:
YCbCr Skin Segmentation (Face ROI Guided) + Adaptive Gamma + CLAHE + Bilateral Filter + Cored Unsharp Masking.
Kelompok RAMM.py - Pengolahan Citra Digital (IF25-40410)
"""

from dataclasses import dataclass
from typing import Dict, Optional, Tuple
import time
import cv2
import numpy as np


def _load_cascades():
    """Memuat Haar Cascade secara aman; kembalikan None jika modul objdetect tidak tersedia."""
    if not hasattr(cv2, "CascadeClassifier") or not hasattr(cv2, "data"):
        return None, None, None
    try:
        base = cv2.data.haarcascades
        c1 = cv2.CascadeClassifier(base + "haarcascade_frontalface_default.xml")
        c2 = cv2.CascadeClassifier(base + "haarcascade_frontalface_alt2.xml")
        c3 = cv2.CascadeClassifier(base + "haarcascade_profileface.xml")
        return (
            None if c1.empty() else c1,
            None if c2.empty() else c2,
            None if c3.empty() else c3,
        )
    except Exception:
        return None, None, None


_CASCADE_FRONTAL, _CASCADE_ALT2, _CASCADE_PROFILE = _load_cascades()
HAS_HAAR_CASCADE = _CASCADE_FRONTAL is not None


@dataclass
class FilterConfig:
    """Konfigurasi final (Opsi B: Parameter terbaik best_params.json + penguatan Mask_Sharp)."""
    # --- Kontrol Checkbox (UI & Ablasi) ---
    enable_gamma: bool = True         # Tahap 3: Gamma Correction otomatis jika gelap/silau
    enable_clahe: bool = True         # Tahap 4: Perbaikan pencahayaan lokal pada kanal Y
    enable_skin_mask: bool = True     # Tahap 5-6: Segmentasi kulit YCbCr + Morfologi + Feathering
    enable_face_roi: bool = True      # Pembatasan Face ROI agar latar belakang/leher tidak ikut
    enable_bilateral: bool = True     # Tahap 7-8: Penghalusan edge-preserving + Alpha Blending
    enable_unsharp: bool = True       # Tahap 9: Penajaman selektif khusus area non-kulit
    use_ycbcr: bool = True            # True = ruang warna YCbCr; False = ruang RGB (Ablasi 4)

    # --- Parameter Pencahayaan (kalibrasi dari metadata.csv) ---
    dark_y_thresh: float = 95.0
    glare_y_thresh: float = 190.0
    gamma_dark: float = 0.78
    gamma_glare: float = 1.20

    clahe_clip_limit: float = 2.0
    clahe_clip_limit_dark: float = 1.5
    clahe_tile_grid: Tuple[int, int] = (8, 8)

    # --- Parameter Segmentasi Kulit YCbCr + Geometri Elips (dikunci dari best_params.json) ---
    cb_min: int = 65
    cb_max: int = 140
    cr_min: int = 128
    cr_max: int = 185

    roi_w_scale: float = 0.92
    roi_h_scale: float = 1.28
    roi_y_shift: float = -0.05
    roi_chin_cut: float = 1.02
    adaptive_fallback_ratio: float = 0.25

    morph_kernel_size: int = 5
    feather_kernel_size: int = 15

    # --- Parameter Bilateral Filter ---
    bilateral_d: int = 9
    bilateral_sigma_color: float = 75.0
    bilateral_sigma_space: float = 75.0

    # --- Parameter Cored Unsharp Masking (Opsi B) ---
    unsharp_sigma: float = 1.5
    unsharp_amount: float = 0.95        # dinaikkan dari 0.60
    unsharp_coring_thresh: float = 3.0  # diturunkan dari 6.0


def _apply_gamma_lut(channel_u8: np.ndarray, gamma: float) -> np.ndarray:
    """Menerapkan Gamma Correction cepat menggunakan Lookup Table (LUT) 256 entri."""
    table = np.array(
        [np.clip(((i / 255.0) ** gamma) * 255.0, 0, 255) for i in range(256)],
        dtype=np.uint8,
    )
    return cv2.LUT(channel_u8, table)


def _detect_face_bbox_classical(
    y_channel: np.ndarray,
    cb_channel: Optional[np.ndarray] = None,
    cr_channel: Optional[np.ndarray] = None,
) -> Tuple[int, int, int, int]:
    """
    Fallback Face ROI murni PCD klasik (tanpa CascadeClassifier):
    Menghilangkan latar seragam via Fixed-Range FloodFill lalu mencari blob kulit utama
    terbobot prior pusat potret.
    """
    h, w = y_channel.shape[:2]
    if cb_channel is None or cr_channel is None:
        fw, fh = int(w * 0.52), int(h * 0.54)
        return (int((w - fw) * 0.5), int(h * 0.24), fw, fh)

    sw, sh = 128, 128
    y_s = cv2.resize(y_channel, (sw, sh), interpolation=cv2.INTER_AREA)
    cb_s = cv2.resize(cb_channel, (sw, sh), interpolation=cv2.INTER_AREA)
    cr_s = cv2.resize(cr_channel, (sw, sh), interpolation=cv2.INTER_AREA)

    raw_skin = (
        (cb_s >= 75) & (cb_s <= 132) &
        (cr_s >= 131) & (cr_s <= 178) &
        (y_s >= 25)
    ).astype(np.uint8) * 255

    ycrcb_s = cv2.merge([y_s, cr_s, cb_s])
    bg_mask = np.zeros((sh + 2, sw + 2), dtype=np.uint8)
    for sx, sy in [(0, 0), (sw - 1, 0), (0, sh // 3), (sw - 1, sh // 3)]:
        if raw_skin[sy, sx] > 0:
            cv2.floodFill(
                ycrcb_s.copy(), bg_mask, (sx, sy), (0, 0, 0),
                loDiff=(10, 6, 6), upDiff=(10, 6, 6),
                flags=cv2.FLOODFILL_MASK_ONLY | cv2.FLOODFILL_FIXED_RANGE | (255 << 8) | 4,
            )
    bg_region = bg_mask[1:-1, 1:-1] > 0
    if bg_region[sh // 4 : 3 * sh // 4, sw // 4 : 3 * sw // 4].mean() < 0.60:
        raw_skin[bg_region] = 0

    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    raw_skin = cv2.morphologyEx(raw_skin, cv2.MORPH_OPEN, k)
    raw_skin = cv2.morphologyEx(raw_skin, cv2.MORPH_CLOSE, k)

    yy, xx = np.mgrid[0:sh, 0:sw].astype(np.float32)
    gauss_prior = np.exp(
        -(((xx - sw * 0.50) ** 2) / (2.0 * (sw * 0.25) ** 2) +
          ((yy - sh * 0.48) ** 2) / (2.0 * (sh * 0.28) ** 2))
    )

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(raw_skin, connectivity=8)
    best_comp = None
    best_score = -1.0
    for lbl in range(1, num_labels):
        if stats[lbl, cv2.CC_STAT_AREA] < (sw * sh * 0.02):
            continue
        comp = (labels == lbl)
        border_touch = (comp[0, :].mean() + comp[:, 0].mean() + comp[:, -1].mean()) / 3.0
        score = float(gauss_prior[comp].sum()) * (1.0 - 0.8 * border_touch)
        if score > best_score:
            best_score = score
            best_comp = comp

    if best_comp is not None:
        w_map = gauss_prior * best_comp.astype(np.float32)
        total_w = float(w_map.sum())
        if total_w > 1e-3:
            cx_s = float((xx * w_map).sum() / total_w)
            cy_s = float((yy * w_map).sum() / total_w)
            ys_c, _ = np.where(best_comp)
            y_top, y_bot = int(ys_c.min()), int(ys_c.max())
            band = best_comp[y_top : min(sh, y_top + int((y_bot - y_top) * 0.65) + 1), :]
            band_xs = np.where(band)[1]
            est_w = (
                float(np.percentile(band_xs, 97) - np.percentile(band_xs, 3))
                if band_xs.size > 10 else sw * 0.48
            )
            fw = int(np.clip((est_w / sw) * w, w * 0.34, w * 0.68))
            fh = int(np.clip(fw * 1.02, h * 0.34, h * 0.68))
            fx = int(np.clip((cx_s / sw) * w - fw * 0.5, 0, w - fw))
            fy = int(np.clip((cy_s / sh) * h - fh * 0.48, 0, h - fh))
            return (fx, fy, fw, fh)

    fw, fh = int(w * 0.52), int(h * 0.54)
    return (int((w - fw) * 0.5), int(h * 0.24), fw, fh)


def detect_face_bbox(
    y_channel: np.ndarray,
    cb_channel: Optional[np.ndarray] = None,
    cr_channel: Optional[np.ndarray] = None,
) -> Optional[Tuple[int, int, int, int]]:
    """
    Mendeteksi bounding box wajah (x, y, w, h):
    - Jika cv2.CascadeClassifier tersedia -> gunakan Haar Cascade.
    - Jika tidak tersedia -> otomatis fallback ke metode PCD klasik.
    """
    if not HAS_HAAR_CASCADE:
        return _detect_face_bbox_classical(y_channel, cb_channel, cr_channel)

    h, w = y_channel.shape[:2]
    scale = min(1.0, 256 / max(h, w))
    small_y = cv2.resize(
        y_channel,
        (max(1, int(w * scale)), max(1, int(h * scale))),
        interpolation=cv2.INTER_AREA,
    )
    small_eq = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(small_y)
    min_sz = (
        max(30, int(small_eq.shape[1] * 0.18)),
        max(30, int(small_eq.shape[0] * 0.18)),
    )

    faces = _CASCADE_FRONTAL.detectMultiScale(small_eq, 1.08, 4, minSize=min_sz)
    if len(faces) == 0 and _CASCADE_ALT2 is not None:
        faces = _CASCADE_ALT2.detectMultiScale(small_eq, 1.08, 3, minSize=min_sz)
    if len(faces) == 0 and _CASCADE_PROFILE is not None:
        faces = _CASCADE_PROFILE.detectMultiScale(small_eq, 1.08, 3, minSize=min_sz)
    if len(faces) == 0 and _CASCADE_PROFILE is not None:
        p_faces = _CASCADE_PROFILE.detectMultiScale(cv2.flip(small_eq, 1), 1.08, 3, minSize=min_sz)
        if len(p_faces) > 0:
            sw = small_eq.shape[1]
            faces = np.array([[sw - x - fw, y, fw, fh] for (x, y, fw, fh) in p_faces])

    if len(faces) == 0:
        return _detect_face_bbox_classical(y_channel, cb_channel, cr_channel)

    fx, fy, fw, fh = max(faces, key=lambda b: int(b[2]) * int(b[3]))
    return (
        int(round(fx / scale)),
        int(round(fy / scale)),
        int(round(fw / scale)),
        int(round(fh / scale)),
    )


def build_face_roi_mask(
    shape_hw: Tuple[int, int],
    bbox: Tuple[int, int, int, int],
    cfg: FilterConfig,
) -> np.ndarray:
    """Membentuk mask elips ROI wajah dan memotong area leher di bawah dagu."""
    h, w = shape_hw
    fx, fy, fw, fh = bbox
    cx = int(fx + fw * 0.5)
    cy = int(fy + fh * (0.5 + cfg.roi_y_shift))
    ax = max(1, int(fw * 0.5 * cfg.roi_w_scale))
    ay = max(1, int(fh * 0.5 * cfg.roi_h_scale))

    roi_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.ellipse(roi_mask, (cx, cy), (ax, ay), 0, 0, 360, 255, -1)
    chin_cut = min(h, max(0, int(fy + fh * cfg.roi_chin_cut)))
    roi_mask[chin_cut:, :] = 0
    return roi_mask


def _keep_largest_component(mask_u8: np.ndarray) -> np.ndarray:
    """Mempertahankan hanya satu wilayah kulit terhubung terbesar untuk membuang bercak latar."""
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)
    if num_labels <= 1:
        return mask_u8
    largest_label = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    out = np.zeros_like(mask_u8)
    out[labels == largest_label] = 255
    return out


def segment_skin_ycbcr(
    y_orig: np.ndarray,
    cb_orig: np.ndarray,
    cr_orig: np.ndarray,
    cfg: FilterConfig,
    precomputed_bbox: Optional[Tuple[int, int, int, int]] = None,
    bbox_checked: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Tahap 5 & 6 Diagram Alir (v2):
    Thresholding Cb-Cr asli + Pembatasan Face ROI + Fallback Adaptif
    + Operasi Morfologi (Open/Close) + Largest Component + Gaussian Feathering.
    """
    h, w = y_orig.shape[:2]

    skin_bool = (
        (cb_orig >= cfg.cb_min) & (cb_orig <= cfg.cb_max) &
        (cr_orig >= cfg.cr_min) & (cr_orig <= cfg.cr_max)
    )

    bbox = precomputed_bbox
    if cfg.enable_face_roi and not bbox_checked:
        bbox = detect_face_bbox(y_orig, cb_orig, cr_orig)

    if cfg.enable_face_roi and bbox is not None:
        roi_mask = build_face_roi_mask((h, w), bbox, cfg)
        roi_bool = roi_mask > 0
        roi_area = int(roi_bool.sum())

        skin_in_roi = skin_bool & roi_bool
        coverage = float(skin_in_roi.sum()) / max(1, roi_area)

        if coverage < cfg.adaptive_fallback_ratio:
            fx, fy, fw, fh = bbox
            x1 = max(0, int(fx + fw * 0.25))
            x2 = min(w, int(fx + fw * 0.75))
            y1 = max(0, int(fy + fh * 0.35))
            y2 = min(h, int(fy + fh * 0.72))
            if x2 > x1 and y2 > y1:
                patch_cb = cb_orig[y1:y2, x1:x2]
                patch_cr = cr_orig[y1:y2, x1:x2]
                patch_y = y_orig[y1:y2, x1:x2]

                med_cb, std_cb = float(np.median(patch_cb)), max(8.0, float(np.std(patch_cb)))
                med_cr, std_cr = float(np.median(patch_cr)), max(8.0, float(np.std(patch_cr)))
                y_floor = max(18.0, float(np.percentile(patch_y, 12)) * 0.75)

                adaptive_bool = (
                    (np.abs(cb_orig.astype(np.float32) - med_cb) <= 2.2 * std_cb) &
                    (np.abs(cr_orig.astype(np.float32) - med_cr) <= 2.2 * std_cr) &
                    (y_orig >= y_floor) &
                    roi_bool
                )
                skin_bool = skin_in_roi | adaptive_bool
            else:
                skin_bool = skin_in_roi
        else:
            y_roi_vals = y_orig[roi_bool]
            y_dark_cut = max(20.0, float(np.percentile(y_roi_vals, 15)) * 0.70)
            skin_bool = skin_in_roi & (y_orig >= y_dark_cut)

    mask_biner = (skin_bool.astype(np.uint8)) * 255

    k_morph = cfg.morph_kernel_size
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_morph, k_morph))
    mask_biner = cv2.morphologyEx(mask_biner, cv2.MORPH_OPEN, kernel)
    mask_biner = cv2.morphologyEx(mask_biner, cv2.MORPH_CLOSE, kernel)

    if cfg.enable_face_roi:
        mask_biner = _keep_largest_component(mask_biner)

    k_blur = cfg.feather_kernel_size if cfg.feather_kernel_size % 2 == 1 else cfg.feather_kernel_size + 1
    mask_halus = cv2.GaussianBlur(mask_biner.astype(np.float32) / 255.0, (k_blur, k_blur), 0)
    mask_halus = np.clip(mask_halus, 0.0, 1.0)
    return mask_biner, mask_halus


def build_sharpen_mask(
    y_orig: np.ndarray,
    cb_orig: np.ndarray,
    cr_orig: np.ndarray,
    mask_halus: np.ndarray,
    cfg: FilterConfig,
) -> np.ndarray:
    """
    Membentuk Mask_Sharp khusus Tahap 9 (Unsharp Masking) untuk mencegah kebocoran
    penajaman ke piksel kulit yang terpotong batas elips Face ROI:
        Mask_Sharp = (1 - Mask_Halus) * (1 - Raw_Skin_Smooth)
    Piksel sangat gelap (mata, pupil, bulu mata, alis gelap) dikecualikan dari raw_skin
    agar fitur utama wajah tetap mendapat penajaman penuh.
    """
    y_eye_guard = max(25.0, float(np.percentile(y_orig, 15)) * 0.75)
    raw_skin = (
        (cb_orig >= cfg.cb_min) & (cb_orig <= cfg.cb_max) &
        (cr_orig >= cfg.cr_min) & (cr_orig <= cfg.cr_max) &
        (y_orig >= y_eye_guard)
    ).astype(np.uint8) * 255

    k_blur = cfg.feather_kernel_size if cfg.feather_kernel_size % 2 == 1 else cfg.feather_kernel_size + 1
    raw_skin_smooth = cv2.GaussianBlur(raw_skin.astype(np.float32) / 255.0, (k_blur, k_blur), 0)
    raw_skin_smooth = np.clip(raw_skin_smooth, 0.0, 1.0)

    mask_sharp = (1.0 - mask_halus) * (1.0 - raw_skin_smooth)
    return np.clip(mask_sharp, 0.0, 1.0)


def _process_single_channel(
    ch_u8: np.ndarray,
    mask_halus: Optional[np.ndarray],
    cfg: FilterConfig,
    mask_sharp: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, str]:
    """Memproses 1 kanal intensitas (Y pada YCbCr, atau masing-masing B/G/R pada Ablasi 4)."""
    work = ch_u8.copy()
    gamma_status = "Normal (tanpa gamma)"

    mean_val = float(np.mean(work))
    is_dark = mean_val < cfg.dark_y_thresh

    # Tahap 3: Percabangan kondisi citra sangat gelap atau silau
    if cfg.enable_gamma:
        if is_dark:
            work = _apply_gamma_lut(work, cfg.gamma_dark)
            gamma_status = f"Gelap (gamma={cfg.gamma_dark})"
        elif mean_val > cfg.glare_y_thresh:
            work = _apply_gamma_lut(work, cfg.gamma_glare)
            gamma_status = f"Silau (gamma={cfg.gamma_glare})"

    # Tahap 4: CLAHE -> Y_Baru (clipLimit lebih rendah pada foto gelap agar noise terkendali)
    if cfg.enable_clahe:
        clip_lim = cfg.clahe_clip_limit_dark if is_dark else cfg.clahe_clip_limit
        clahe = cv2.createCLAHE(
            clipLimit=clip_lim,
            tileGridSize=cfg.clahe_tile_grid,
        )
        y_baru = clahe.apply(work)
    else:
        y_baru = work

    # Tahap 7 & 8: Bilateral Filter + Alpha Blending
    if cfg.enable_bilateral:
        y_halus = cv2.bilateralFilter(
            y_baru,
            d=cfg.bilateral_d,
            sigmaColor=cfg.bilateral_sigma_color,
            sigmaSpace=cfg.bilateral_sigma_space,
        )
        if cfg.enable_skin_mask and mask_halus is not None:
            y_final = (
                mask_halus * y_halus.astype(np.float32)
                + (1.0 - mask_halus) * y_baru.astype(np.float32)
            )
        else:
            y_final = y_halus.astype(np.float32)
    else:
        y_final = y_baru.astype(np.float32)

    # Tahap 9: Cored (Soft-Thresholded) Unsharp Masking menggunakan Mask_Sharp terpisah
    if cfg.enable_unsharp:
        blur = cv2.GaussianBlur(y_final, (0, 0), sigmaX=cfg.unsharp_sigma)
        detail = y_final - blur
        if cfg.unsharp_coring_thresh > 0.0:
            detail = np.sign(detail) * np.maximum(np.abs(detail) - cfg.unsharp_coring_thresh, 0.0)

        if cfg.enable_skin_mask and mask_halus is not None:
            active_sharp = mask_sharp if mask_sharp is not None else (1.0 - mask_halus)
            y_akhir = y_final + (active_sharp * cfg.unsharp_amount * detail)
        else:
            y_akhir = y_final + (cfg.unsharp_amount * detail)
    else:
        y_akhir = y_final

    return np.clip(y_akhir, 0, 255).astype(np.uint8), gamma_status


def apply_natural_face_filter(
    img_bgr: np.ndarray,
    cfg: Optional[FilterConfig] = None,
    precomputed_bbox: Optional[Tuple[int, int, int, int]] = None,
    bbox_checked: bool = False,
) -> Dict[str, object]:
    """
    Pipeline utama Filter Wajah Alami (Tahap 1 - 11 Proposal).
    Input: img_bgr (numpy.ndarray BGR uint8 dari OpenCV).
    """
    if cfg is None:
        cfg = FilterConfig()

    t0 = time.perf_counter()

    # Tahap 1 & 2: Konversi BGR -> YCrCb dan pisahkan kanal (OpenCV: Y, Cr, Cb)
    ycrcb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2YCrCb)
    y_orig, cr_orig, cb_orig = cv2.split(ycrcb)

    # Tahap 5 & 6: Segmentasi kulit dari Y, Cb, Cr asli
    mask_biner, mask_halus = segment_skin_ycbcr(
        y_orig,
        cb_orig,
        cr_orig,
        cfg,
        precomputed_bbox=precomputed_bbox,
        bbox_checked=bbox_checked,
    )
    active_mask = mask_halus if cfg.enable_skin_mask else None
    mask_sharp = (
        build_sharpen_mask(y_orig, cb_orig, cr_orig, mask_halus, cfg)
        if cfg.enable_skin_mask else None
    )

    if cfg.use_ycbcr:
        y_akhir, gamma_status = _process_single_channel(
            y_orig, active_mask, cfg, mask_sharp=mask_sharp
        )
        out_ycrcb = cv2.merge([y_akhir, cr_orig, cb_orig])
        out_bgr = cv2.cvtColor(out_ycrcb, cv2.COLOR_YCrCb2BGR)
    else:
        b_ch, g_ch, r_ch = cv2.split(img_bgr)
        b_out, gamma_status = _process_single_channel(b_ch, active_mask, cfg, mask_sharp=mask_sharp)
        g_out, _ = _process_single_channel(g_ch, active_mask, cfg, mask_sharp=mask_sharp)
        r_out, _ = _process_single_channel(r_ch, active_mask, cfg, mask_sharp=mask_sharp)
        out_bgr = cv2.merge([b_out, g_out, r_out])

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "result_bgr": out_bgr,
        "mask_biner": mask_biner,
        "mask_halus": mask_halus,
        "mask_sharp": mask_sharp,
        "gamma_status": gamma_status,
        "elapsed_ms": elapsed_ms,
    }


def apply_baseline_filter(
    img_bgr: np.ndarray,
    blur_ksize: int = 9,
) -> Dict[str, object]:
    """Skenario Baseline: Gaussian Blur + Histogram Equalization global (RGB)."""
    t0 = time.perf_counter()
    k = blur_ksize if blur_ksize % 2 == 1 else blur_ksize + 1

    b_ch, g_ch, r_ch = cv2.split(img_bgr)
    eq_bgr = cv2.merge([
        cv2.equalizeHist(b_ch),
        cv2.equalizeHist(g_ch),
        cv2.equalizeHist(r_ch),
    ])
    out_bgr = cv2.GaussianBlur(eq_bgr, (k, k), 0)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "result_bgr": out_bgr,
        "mask_biner": None,
        "mask_halus": None,
        "gamma_status": "Baseline Global HE + Gaussian",
        "elapsed_ms": elapsed_ms,
    }


def get_ablation_scenarios(base_cfg: Optional[FilterConfig] = None) -> Dict[str, Optional[FilterConfig]]:
    """Mengembalikan 6 skenario eksperimen sesuai Tabel 5.4 Proposal."""
    base = base_cfg if base_cfg is not None else FilterConfig()
    d = base.__dict__
    return {
        "Baseline": None,
        "Metode_Usulan": FilterConfig(**d),
        "Ablasi_1_Tanpa_CLAHE": FilterConfig(**{**d, "enable_clahe": False, "enable_gamma": False}),
        "Ablasi_2_Tanpa_Segmentasi": FilterConfig(**{**d, "enable_skin_mask": False}),
        "Ablasi_3_Tanpa_Unsharp": FilterConfig(**{**d, "enable_unsharp": False}),
        "Ablasi_4_Ruang_RGB": FilterConfig(**{**d, "use_ycbcr": False}),
    }


def compute_no_reference_metrics(
    orig_bgr: np.ndarray,
    proc_bgr: np.ndarray,
    skin_mask_biner: np.ndarray,
) -> Dict[str, float]:
    """Metrik kualitas objektif tanpa ground truth untuk aplikasi demo Data Primer."""
    y_orig = cv2.cvtColor(orig_bgr, cv2.COLOR_BGR2YCrCb)[:, :, 0]
    y_proc = cv2.cvtColor(proc_bgr, cv2.COLOR_BGR2YCrCb)[:, :, 0]

    skin_bool = skin_mask_biner > 0
    nonskin_bool = ~skin_bool

    lap_orig = cv2.Laplacian(y_orig, cv2.CV_64F)
    lap_proc = cv2.Laplacian(y_proc, cv2.CV_64F)

    def _safe_var(arr: np.ndarray, m: np.ndarray) -> float:
        vals = arr[m]
        return float(np.var(vals)) if vals.size > 0 else 0.0

    return {
        "mean_y_before": float(np.mean(y_orig)),
        "mean_y_after": float(np.mean(y_proc)),
        "std_y_before": float(np.std(y_orig)),
        "std_y_after": float(np.std(y_proc)),
        "lapvar_skin_before": _safe_var(lap_orig, skin_bool),
        "lapvar_skin_after": _safe_var(lap_proc, skin_bool),
        "lapvar_nonskin_before": _safe_var(lap_orig, nonskin_bool),
        "lapvar_nonskin_after": _safe_var(lap_proc, nonskin_bool),
    }