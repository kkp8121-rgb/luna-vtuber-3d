"""Prepare ALL 7 Nano Banana 1:1 geometry-aligned anime albedo views for 4K Cycles OptiX baking:
- Zero non-rigid warping (preserves 100% crisp anime linework & features!)
- Checks raw IoU vs pure bbox micro-alignment (uses whichever has higher IoU!)
- Strips 2px gray background fringe and dilates pure foreground RGB outward by 14px so silhouette edges
  NEVER bleed gray background onto hair tips, bangs, fingers, or boots!
- Outputs paint_final/painted_{name}.png (RGBA) + paint_final/_audit_all_7_views.png!
"""
import os
import cv2
import numpy as np
from PIL import Image

V4 = r"C:\Users\gustj\Documents\blender-showcase\vtuber_v4"
GUIDE_DIR = os.path.join(V4, "paint_guides")
BRAIN_DIR = r"C:\Users\gustj\.gemini\antigravity-cli\brain\50d868e7-edc5-42a8-905e-a6cc0729f7b8"
OUT_DIR = os.path.join(V4, "paint_final")
os.makedirs(OUT_DIR, exist_ok=True)

VIEWS = {
    "front":     os.path.join(BRAIN_DIR, "painted_front_1797499571691.jpg"),
    "back":      os.path.join(BRAIN_DIR, "painted_back_1797499507524.jpg"),
    "left":      os.path.join(BRAIN_DIR, "painted_left_1797499649094.jpg"),
    "right":     os.path.join(BRAIN_DIR, "painted_right_1797499755414.jpg"),
    "front_l45": os.path.join(BRAIN_DIR, "painted_front_l45_1797499222044.jpg"),
    "front_r45": os.path.join(BRAIN_DIR, "painted_front_r45_1797499312948.jpg"),
    "face":      os.path.join(BRAIN_DIR, "painted_face_1797499106252.jpg"),
}


def get_fg_mask(rgb, thresh=16.0):
    bg = np.median(np.concatenate([rgb[:8, :8].reshape(-1, 3), rgb[:8, -8:].reshape(-1, 3)], axis=0), axis=0)
    dist = np.abs(rgb.astype(np.float32) - bg[None, None, :]).sum(axis=2)
    m = (dist > thresh).astype(np.uint8) * 255
    # Flood-fill from corners so interior medium-gray shadows inside the character are NEVER treated as background!
    H, W = m.shape
    bg_flood = (dist <= thresh).astype(np.uint8)
    ff = bg_flood.copy()
    mask_ff = np.zeros((H + 2, W + 2), dtype=np.uint8)
    for sy, sx in ((0, 0), (0, W - 1), (H - 1, 0), (H - 1, W - 1)):
        if ff[sy, sx] == 1:
            cv2.floodFill(ff, mask_ff, (sx, sy), 2)
    fg = (ff != 2).astype(np.uint8) * 255
    return fg


def dilate_rgb_outward(rgb, fg_mask, iters=18):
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
    """Test pure rigid bbox scale+shift; keep ONLY if it improves IoU cleanly without shrinking/stretching!"""
    iou_raw = np.logical_and(gm > 128, pm > 128).sum() / max(1, np.logical_or(gm > 128, pm > 128).sum())
    gy, gx = np.where(gm > 128)
    py, px = np.where(pm > 128)
    if len(gy) < 100 or len(py) < 100:
        return p_rgb, pm, iou_raw, iou_raw, "RAW"

    gy0, gy1, gx0, gx1 = gy.min(), gy.max(), gx.min(), gx.max()
    py0, py1, px0, px1 = py.min(), py.max(), px.min(), px.max()
    # Skip bbox rescale for 'face' where subject touches image borders!
    if gy0 < 5 or gy1 > 1018 or py0 < 5 or py1 > 1018:
        return p_rgb, pm, iou_raw, iou_raw, "RAW_BORDER"

    sy = (gy1 - gy0) / max(1, (py1 - py0))
    sx = (gx1 - gx0) / max(1, (px1 - px0))
    # Uniform scale = average of sx, sy (prevents aspect distortion!)
    sc = 0.5 * (sx + sy)
    if abs(sc - 1.0) > 0.12:
        return p_rgb, pm, iou_raw, iou_raw, "RAW_CAP"

    H, W = gm.shape
    cx_g, cy_g = 0.5 * (gx0 + gx1), 0.5 * (gy0 + gy1)
    cx_p, cy_p = 0.5 * (px0 + px1), 0.5 * (py0 + py1)
    M = np.array([
        [sc, 0.0, cx_g - sc * cx_p],
        [0.0, sc, cy_g - sc * cy_p],
    ], dtype=np.float32)
    # Pre-dilate RGB slightly before warp so edges never pull gray
    p_bled = dilate_rgb_outward(p_rgb, cv2.erode(pm, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))), iters=8)
    w_rgb = cv2.warpAffine(p_bled, M, (W, H), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE)
    w_m = cv2.warpAffine(pm, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    w_m = (w_m > 128).astype(np.uint8) * 255
    iou_new = np.logical_and(gm > 128, w_m > 128).sum() / max(1, np.logical_or(gm > 128, w_m > 128).sum())
    if iou_new > iou_raw + 0.005:
        return w_rgb, w_m, iou_raw, iou_new, f"SHIFT_SC({sc:.3f})"
    return p_rgb, pm, iou_raw, iou_raw, "RAW"


def main():
    overlays = []
    for name, src in VIEWS.items():
        g = np.array(Image.open(os.path.join(GUIDE_DIR, f"guide_{name}.png")).convert("RGB"))
        gm = get_fg_mask(g, thresh=14.0)

        p = np.array(Image.open(src).convert("RGB").resize((1024, 1024), Image.LANCZOS))
        pm = get_fg_mask(p, thresh=18.0)

        p_use, pm_use, iou0, iou1, mode = bbox_align_if_better(p, pm, gm)
        print(f"{name:10s} | IoU: {iou0:.4f} -> {iou1:.4f} | mode={mode}")

        # Erode 2px from painted fg mask to strip any anti-aliased gray halo, then bleed pure RGB outward 22px!
        pm_inner = cv2.erode(pm_use, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        rgb_clean = dilate_rgb_outward(p_use, pm_inner, iters=24)

        # Alpha = dilated guide mask (+5px) so 100% of mesh silhouette is covered by clean foreground color!
        safe_alpha = cv2.dilate(gm, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
        out_rgba = np.dstack([rgb_clean, safe_alpha])
        Image.fromarray(out_rgba).save(os.path.join(OUT_DIR, f"painted_{name}.png"))

        # Diagnostic 50/50 overlay with clay guide!
        m_f = (gm[:, :, None] > 128).astype(np.float32)
        bg = np.full_like(g, 180, dtype=np.float32)
        vis = rgb_clean.astype(np.float32) * m_f + bg * (1.0 - m_f)
        ov = (g.astype(np.float32) * 0.42 + vis * 0.58).astype(np.uint8)
        overlays.append(cv2.resize(ov, (384, 384)))

    # 7-panel strip
    strip = np.concatenate(overlays, axis=1)
    audit_p = os.path.join(OUT_DIR, "_audit_all_7_views.png")
    Image.fromarray(strip).save(audit_p)
    print("ALL_7_READY:", audit_p)


if __name__ == "__main__":
    main()
