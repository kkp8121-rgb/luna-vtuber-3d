"""Prepare ALL 7 1:1 Clay-Guided Anime Overpainted Views for 4K Cycles OptiX Baking!
Key Know-How:
  - ZERO non-rigid warping (preserves razor-sharp anime linework & features!)
  - Automatic raw IoU check vs rigid uniform scale+shift (uses whichever has higher IoU)
  - Strips 2px anti-aliased gray background fringe and dilates pure foreground RGB outward 24px
    so 3D silhouette rims NEVER pull gray background halos!
  - Outputs paint_final/painted_{view}.png (RGBA) + 7-panel overlay audit strip `_audit_all_7_views.png`.

Usage:
  python scripts/prep_7views_for_bake.py \
      --guide-dir work/paint_guides \
      --raw-paint-dir work/paint_raw \
      --out-dir work/paint_final
"""
import os
import glob
import argparse
from pathlib import Path
import cv2
import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
VIEW_NAMES = ("front", "back", "left", "right", "front_l45", "front_r45", "face")


def find_painted_file(raw_dir: Path, view_name: str) -> Path | None:
    """Matches painted_{view}.png, painted_{view}.jpg, or timestamped painted_{view}_*.jpg!"""
    for pat in (f"painted_{view_name}.png", f"painted_{view_name}.jpg", f"painted_{view_name}_*.png", f"painted_{view_name}_*.jpg"):
        hits = sorted(raw_dir.glob(pat))
        if hits:
            return hits[-1]  # newest if multiple attempts exist
    return None


def get_fg_mask(rgb, thresh=16.0):
    bg = np.median(np.concatenate([rgb[:8, :8].reshape(-1, 3), rgb[:8, -8:].reshape(-1, 3)], axis=0), axis=0)
    dist = np.abs(rgb.astype(np.float32) - bg[None, None, :]).sum(axis=2)
    H, W = dist.shape
    ff = (dist <= thresh).astype(np.uint8)
    mask_ff = np.zeros((H + 2, W + 2), dtype=np.uint8)
    for sy, sx in ((0, 0), (0, W - 1), (H - 1, 0), (H - 1, W - 1)):
        if ff[sy, sx] == 1:
            cv2.floodFill(ff, mask_ff, (sx, sy), 2)
    return (ff != 2).astype(np.uint8) * 255


def dilate_rgb_outward(rgb, fg_mask, iters=24):
    out = rgb.astype(np.float32).copy()
    known = fg_mask > 128
    for _ in range(iters):
        border = ~known
        acc = np.zeros_like(out)
        cnt = np.zeros(known.shape, dtype=np.float32)
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            sk = np.roll(np.roll(known, dy, axis=0), dx, axis=1)
            sc = np.roll(np.roll(out, dy, axis=0), dx, axis=1)
            m = sk & border
            acc[m] += sc[m]
            cnt[m] += 1.0
        fill = border & (cnt > 0)
        if not np.any(fill):
            break
        out[fill] = acc[fill] / cnt[fill, None]
        known[fill] = True
    return np.clip(out, 0, 255).astype(np.uint8)


def bbox_align_if_better(p_rgb, pm, gm):
    iou_raw = np.logical_and(gm > 128, pm > 128).sum() / max(1, np.logical_or(gm > 128, pm > 128).sum())
    gy, gx = np.where(gm > 128)
    py, px = np.where(pm > 128)
    if len(gy) < 100 or len(py) < 100:
        return p_rgb, pm, iou_raw, iou_raw, "RAW"

    gy0, gy1, gx0, gx1 = gy.min(), gy.max(), gx.min(), gx.max()
    py0, py1, px0, px1 = py.min(), py.max(), px.min(), px.max()
    H, W = gm.shape
    if gy0 < 5 or gy1 > H - 6 or py0 < 5 or py1 > H - 6:
        return p_rgb, pm, iou_raw, iou_raw, "RAW_BORDER"

    sy = (gy1 - gy0) / max(1, (py1 - py0))
    sx = (gx1 - gx0) / max(1, (px1 - px0))
    sc = 0.5 * (sx + sy)
    if abs(sc - 1.0) > 0.12:
        return p_rgb, pm, iou_raw, iou_raw, "RAW_CAP"

    cx_g, cy_g = 0.5 * (gx0 + gx1), 0.5 * (gy0 + gy1)
    cx_p, cy_p = 0.5 * (px0 + px1), 0.5 * (py0 + py1)
    M = np.array([[sc, 0.0, cx_g - sc * cx_p], [0.0, sc, cy_g - sc * cy_p]], dtype=np.float32)
    p_bled = dilate_rgb_outward(p_rgb, cv2.erode(pm, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))), iters=8)
    w_rgb = cv2.warpAffine(p_bled, M, (W, H), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE)
    w_m = (cv2.warpAffine(pm, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 128).astype(np.uint8) * 255
    iou_new = np.logical_and(gm > 128, w_m > 128).sum() / max(1, np.logical_or(gm > 128, w_m > 128).sum())
    if iou_new > iou_raw + 0.005:
        return w_rgb, w_m, iou_raw, iou_new, f"SHIFT_SC({sc:.3f})"
    return p_rgb, pm, iou_raw, iou_raw, "RAW"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--guide-dir", type=Path, default=REPO_ROOT / "work" / "paint_guides")
    ap.add_argument("--raw-paint-dir", type=Path, default=REPO_ROOT / "work" / "paint_raw")
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "work" / "paint_final")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    overlays = []
    for name in VIEW_NAMES:
        src = find_painted_file(args.raw_paint_dir, name)
        if not src:
            print(f"[SKIP] Missing painted_{name} in {args.raw_paint_dir}")
            continue
        g = np.array(Image.open(args.guide_dir / f"guide_{name}.png").convert("RGB"))
        H, W = g.shape[:2]
        gm = get_fg_mask(g, thresh=14.0)

        p = np.array(Image.open(src).convert("RGB").resize((W, H), Image.LANCZOS))
        pm = get_fg_mask(p, thresh=18.0)

        p_use, pm_use, iou0, iou1, mode = bbox_align_if_better(p, pm, gm)
        print(f"{name:10s} | IoU: {iou0:.4f} -> {iou1:.4f} | mode={mode} | src={src.name}")

        pm_inner = cv2.erode(pm_use, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        rgb_clean = dilate_rgb_outward(p_use, pm_inner, iters=24)

        safe_alpha = cv2.dilate(gm, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
        Image.fromarray(np.dstack([rgb_clean, safe_alpha])).save(args.out_dir / f"painted_{name}.png")

        m_f = (gm[:, :, None] > 128).astype(np.float32)
        bg = np.full_like(g, 180, dtype=np.float32)
        vis = rgb_clean.astype(np.float32) * m_f + bg * (1.0 - m_f)
        ov = (g.astype(np.float32) * 0.42 + vis * 0.58).astype(np.uint8)
        overlays.append(cv2.resize(ov, (384, 384)))

    if overlays:
        audit_p = args.out_dir / "_audit_all_7_views.png"
        Image.fromarray(np.concatenate(overlays, axis=1)).save(audit_p)
        print("AUDIT_STRIP_SAVED:", audit_p)


if __name__ == "__main__":
    main()
