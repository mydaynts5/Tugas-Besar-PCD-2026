import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Tuple
import cv2
import numpy as np
import pandas as pd

from src.pipeline import (
    FilterConfig,
    apply_baseline_filter,
    apply_natural_face_filter,
    detect_face_bbox,
    get_ablation_scenarios,
    segment_skin_ycbcr,
)

TARGET_SIZE = (512, 512)
FEATURE_PARTS = ["l_eye", "r_eye", "l_brow", "r_brow", "u_lip", "l_lip"]
SKIN_PARTS = ["skin", "nose"]


def index_mask_files(mask_root: Path) -> Dict[str, Path]:
    return {p.name: p for p in mask_root.rglob("*.png")}


def load_gt_masks(
    mask_prefix: str,
    mask_index: Dict[str, Path],
    size: Tuple[int, int] = TARGET_SIZE,
) -> Tuple[np.ndarray, np.ndarray]:
    h, w = size[1], size[0]
    gt_skin = np.zeros((h, w), dtype=bool)
    gt_features = np.zeros((h, w), dtype=bool)

    for part in FEATURE_PARTS:
        fname = f"{mask_prefix}_{part}.png"
        if fname in mask_index:
            m = cv2.imread(str(mask_index[fname]), cv2.IMREAD_GRAYSCALE)
            if m is not None:
                if (m.shape[1], m.shape[0]) != size:
                    m = cv2.resize(m, size, interpolation=cv2.INTER_NEAREST)
                gt_features |= (m > 0)

    for part in SKIN_PARTS:
        fname = f"{mask_prefix}_{part}.png"
        if fname in mask_index:
            m = cv2.imread(str(mask_index[fname]), cv2.IMREAD_GRAYSCALE)
            if m is not None:
                if (m.shape[1], m.shape[0]) != size:
                    m = cv2.resize(m, size, interpolation=cv2.INTER_NEAREST)
                gt_skin |= (m > 0)

    gt_skin = gt_skin & (~gt_features)
    return gt_skin, gt_features


def compute_iou_dice(pred_bool: np.ndarray, gt_bool: np.ndarray) -> Tuple[float, float]:
    inter = np.logical_and(pred_bool, gt_bool).sum()
    union = np.logical_or(pred_bool, gt_bool).sum()
    denom_dice = pred_bool.sum() + gt_bool.sum()

    iou = float(inter / union) if union > 0 else 0.0
    dice = float((2.0 * inter) / denom_dice) if denom_dice > 0 else 0.0
    return iou, dice


def masked_laplacian_var(y_channel: np.ndarray, mask_bool: np.ndarray) -> float:
    lap = cv2.Laplacian(y_channel, cv2.CV_64F)
    vals = lap[mask_bool]
    return float(np.var(vals)) if vals.size > 0 else 0.0


def run_skin_threshold_tuning(
    df_tuning: pd.DataFrame,
    img_dir: Path,
    mask_index: Dict[str, Path],
) -> FilterConfig:
    print(f"[TUNING] Memuat & mendeteksi Face ROI pada {len(df_tuning)} citra tuning...")
    cache = []
    detected_cnt = 0

    for _, row in df_tuning.iterrows():
        img_path = img_dir / row["image_id"]
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        img_512 = cv2.resize(img, TARGET_SIZE, interpolation=cv2.INTER_AREA)
        ycrcb = cv2.cvtColor(img_512, cv2.COLOR_BGR2YCrCb)
        y_ch, cr_ch, cb_ch = cv2.split(ycrcb)
        gt_skin, _ = load_gt_masks(row["mask_prefix"], mask_index)
        if gt_skin.sum() > 0:
            bbox = detect_face_bbox(y_ch, cb_ch, cr_ch)
            if bbox is not None:
                detected_cnt += 1
            cache.append((y_ch, cb_ch, cr_ch, bbox, gt_skin))

    if not cache:
        raise FileNotFoundError(
            "Tidak ada pasangan citra & mask yang berhasil dimuat. Cek argumen --img-dir dan --mask-dir."
        )

    print(f"[TUNING] Wajah terdeteksi Haar Cascade: {detected_cnt}/{len(cache)} citra ({detected_cnt/len(cache)*100:.1f}%)")

    cbcr_candidates = [
        (77, 127, 133, 173),
        (75, 132, 131, 178),
        (70, 135, 130, 180),
        (65, 140, 128, 185),
    ]

    roi_candidates = [
        (0.92, 1.28, -0.05, 1.02),
        (0.96, 1.32, -0.06, 1.04),
        (1.02, 1.38, -0.08, 1.06),
        (1.06, 1.44, -0.08, 1.08),
    ]

    best_iou = -1.0
    best_cfg = FilterConfig()

    for cb_min, cb_max, cr_min, cr_max in cbcr_candidates:
        for w_sc, h_sc, y_sh, c_cut in roi_candidates:
            cfg = FilterConfig(
                cb_min=cb_min,
                cb_max=cb_max,
                cr_min=cr_min,
                cr_max=cr_max,
                roi_w_scale=w_sc,
                roi_h_scale=h_sc,
                roi_y_shift=y_sh,
                roi_chin_cut=c_cut,
            )
            ious = []
            for y_ch, cb_ch, cr_ch, bbox, gt_skin in cache:
                pred_u8, _ = segment_skin_ycbcr(
                    y_ch, cb_ch, cr_ch, cfg, precomputed_bbox=bbox, bbox_checked=True
                )
                iou, _ = compute_iou_dice(pred_u8 > 0, gt_skin)
                ious.append(iou)
            mean_iou = float(np.mean(ious))
            print(
                f"  Cb[{cb_min},{cb_max}] Cr[{cr_min},{cr_max}] "
                f"ROI(w={w_sc}, h={h_sc}, sh={y_sh}, chin={c_cut}) -> Mean IoU = {mean_iou:.4f}"
            )
            if mean_iou > best_iou:
                best_iou = mean_iou
                best_cfg = cfg

    print(
        f"[TUNING SELESAI] Terbaik: Cb[{best_cfg.cb_min},{best_cfg.cb_max}], "
        f"Cr[{best_cfg.cr_min},{best_cfg.cr_max}], "
        f"ROI(w={best_cfg.roi_w_scale}, h={best_cfg.roi_h_scale}, "
        f"sh={best_cfg.roi_y_shift}, chin={best_cfg.roi_chin_cut}) "
        f"-> Mean IoU = {best_iou:.4f}"
    )
    return best_cfg


def run_evaluation(
    df_test: pd.DataFrame,
    img_dir: Path,
    mask_index: Dict[str, Path],
    tuned_cfg: FilterConfig,
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(output_dir / "best_params.json", "w", encoding="utf-8") as fp:
        json.dump(asdict(tuned_cfg), fp, indent=2)

    scenarios = get_ablation_scenarios(tuned_cfg)
    records: List[Dict[str, object]] = []

    print(f"\n[EVALUASI] Menjalankan 6 skenario pada {len(df_test)} citra uji...")
    for idx, (_, row) in enumerate(df_test.iterrows(), start=1):
        img_path = img_dir / row["image_id"]
        img = cv2.imread(str(img_path))
        if img is None:
            continue

        img_512 = cv2.resize(img, TARGET_SIZE, interpolation=cv2.INTER_AREA)
        y_orig = cv2.cvtColor(img_512, cv2.COLOR_BGR2YCrCb)[:, :, 0]
        gt_skin, gt_features = load_gt_masks(row["mask_prefix"], mask_index)

        mean_y_orig = float(np.mean(y_orig))
        std_y_orig = float(np.std(y_orig))
        lap_skin_orig = masked_laplacian_var(y_orig, gt_skin)
        lap_feat_orig = masked_laplacian_var(y_orig, gt_features)

        for scen_name, cfg in scenarios.items():
            if scen_name == "Baseline":
                out = apply_baseline_filter(img_512)
                iou, dice = np.nan, np.nan
            else:
                out = apply_natural_face_filter(img_512, cfg)
                pred_bool = out["mask_biner"] > 0
                iou, dice = compute_iou_dice(pred_bool, gt_skin)

            y_proc = cv2.cvtColor(out["result_bgr"], cv2.COLOR_BGR2YCrCb)[:, :, 0]

            records.append({
                "image_id": row["image_id"],
                "mask_prefix": row["mask_prefix"],
                "kondisi_cahaya": row["kondisi_cahaya"],
                "tekstur_kulit": row["tekstur_kulit"],
                "skenario": scen_name,
                "iou_kulit": iou,
                "dice_kulit": dice,
                "mean_y_asli": mean_y_orig,
                "mean_y_hasil": float(np.mean(y_proc)),
                "std_y_asli": std_y_orig,
                "std_y_hasil": float(np.std(y_proc)),
                "delta_std_y": float(np.std(y_proc)) - std_y_orig,
                "lapvar_kulit_asli": lap_skin_orig,
                "lapvar_kulit_hasil": masked_laplacian_var(y_proc, gt_skin),
                "lapvar_fitur_asli": lap_feat_orig,
                "lapvar_fitur_hasil": masked_laplacian_var(y_proc, gt_features),
                "waktu_ms": out["elapsed_ms"],
            })

        if idx % 100 == 0 or idx == len(df_test):
            print(f"  Progres: {idx}/{len(df_test)} citra selesai...")

    df_detail = pd.DataFrame(records)
    df_detail.to_csv(output_dir / "hasil_detail_uji.csv", index=False)

    agg_cols = [
        "iou_kulit", "dice_kulit",
        "mean_y_asli", "mean_y_hasil",
        "std_y_asli", "std_y_hasil", "delta_std_y",
        "lapvar_kulit_asli", "lapvar_kulit_hasil",
        "lapvar_fitur_asli", "lapvar_fitur_hasil",
        "waktu_ms",
    ]
    df_summary_all = df_detail.groupby("skenario")[agg_cols].mean().round(4)
    df_summary_light = df_detail.groupby(["skenario", "kondisi_cahaya"])[agg_cols].mean().round(4)

    df_summary_all.to_csv(output_dir / "ringkasan_per_skenario.csv")
    df_summary_light.to_csv(output_dir / "ringkasan_per_cahaya.csv")

    print("\n=== RINGKASAN RATA-RATA PER SKENARIO (800 CITRA UJI) ===")
    print(df_summary_all.to_string())
    print(f"\nFile hasil & best_params.json tersimpan di: {output_dir.resolve()}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluasi Pipeline Filter Wajah Alami v2 (CelebAMask-HQ)")
    parser.add_argument("--metadata", type=Path, default=Path("metadata.csv"), help="Path file metadata.csv")
    parser.add_argument("--img-dir", type=Path, required=True, help="Folder citra CelebA-HQ-img (.jpg)")
    parser.add_argument("--mask-dir", type=Path, required=True, help="Folder CelebAMask-HQ-mask-anno (.png)")
    parser.add_argument("--out-dir", type=Path, default=Path("output_evaluasi_v2"), help="Folder output CSV v2")
    parser.add_argument("--skip-tuning", action="store_true", help="Lewati tuning dan pakai parameter default")
    args = parser.parse_args()

    df = pd.read_csv(args.metadata, dtype={"image_id": str, "mask_prefix": str})
    df_tuning = df[df["pembagian_data"] == "tuning"].reset_index(drop=True)
    df_test = df[df["pembagian_data"] == "uji"].reset_index(drop=True)

    print("Mengindeks file ground truth mask...")
    mask_index = index_mask_files(args.mask_dir)
    print(f"Total file mask PNG terindeks: {len(mask_index)}")

    if args.skip_tuning:
        tuned_cfg = FilterConfig()
    else:
        tuned_cfg = run_skin_threshold_tuning(df_tuning, args.img_dir, mask_index)

    run_evaluation(df_test, args.img_dir, mask_index, tuned_cfg, args.out_dir)


if __name__ == "__main__":
    main()