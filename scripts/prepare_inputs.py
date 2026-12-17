"""Prepare clean isolated RGBA cutouts (Front A-Pose, Back A-Pose, Left, Right, optional Idol Front)
from 2D character concept sheets using border-connected flood-fill background removal
(preserves interior pure-white clothing, hair & sclera!).

Usage:
  python scripts/prepare_inputs.py --concept assets/references/00_luna_concept_sheet.jpg \
      --side-sheet path/to/side_turnaround.jpg --front-apose path/to/front_apose.jpg \
      --out-dir work/inputs
"""
import os
import argparse
from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage

REPO_ROOT = Path(__file__).resolve().parent.parent


def clean_cutout_from_crop(pil_rgb, bg_thresh=24, keep_largest_cc=True, pad_frac=0.06, out_size=1024):
    """Flood-fill background removal from outer border + largest connected component isolation."""
    arr = np.array(pil_rgb.convert("RGB"), dtype=np.float32)
    h, w, _ = arr.shape
    corners = np.concatenate([
        arr[:8, :8].reshape(-1, 3),
        arr[:8, -8:].reshape(-1, 3),
        arr[-8:, :8].reshape(-1, 3),
        arr[-8:, -8:].reshape(-1, 3),
    ], axis=0)
    bg = np.median(corners, axis=0)

    dist = np.abs(arr - bg[None, None, :]).sum(axis=2)
    bg_cand = dist < bg_thresh

    border_seed = np.zeros((h, w), dtype=bool)
    border_seed[0, :] = bg_cand[0, :]
    border_seed[-1, :] = bg_cand[-1, :]
    border_seed[:, 0] = bg_cand[:, 0]
    border_seed[:, -1] = bg_cand[:, -1]

    bg_mask = ndimage.binary_propagation(border_seed, mask=bg_cand)
    fg = ~bg_mask

    # Remove enclosed interior background pockets (e.g., between arm & torso or between legs)
    inner_bg = bg_cand & fg & (dist < 15)
    lbl_in, n_in = ndimage.label(inner_bg)
    for idx in range(1, n_in + 1):
        comp = (lbl_in == idx)
        if comp.sum() > 80:
            mean_col = arr[comp].mean(axis=0)
            if np.abs(mean_col - bg).sum() < 14:
                fg[comp] = False

    if keep_largest_cc:
        fg_dil = ndimage.binary_dilation(fg, iterations=5)
        lbl, n_cc = ndimage.label(fg_dil)
        if n_cc > 1:
            sizes = [(lbl == i).sum() for i in range(1, n_cc + 1)]
            best = 1 + int(np.argmax(sizes))
            fg = fg & (lbl == best)

    alpha = fg.astype(np.float32)
    alpha_er = ndimage.binary_erosion(fg, iterations=1).astype(np.float32)
    edge = fg & (~alpha_er.astype(bool))
    alpha[edge] = np.clip((dist[edge] - 10.0) / 35.0, 0.0, 1.0)

    ys, xs = np.where(alpha > 0.1)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    crop_rgb = np.array(pil_rgb.convert("RGB"))[y0:y1, x0:x1]
    crop_a = (alpha[y0:y1, x0:x1] * 255).astype(np.uint8)
    pil_fg = Image.fromarray(np.dstack([crop_rgb, crop_a]), mode="RGBA")

    ch, cw = crop_rgb.shape[:2]
    target = int(out_size * (1.0 - 2.0 * pad_frac))
    sc = min(target / float(cw), target / float(ch))
    nw, nh = max(1, int(round(cw * sc))), max(1, int(round(ch * sc)))
    pil_res = pil_fg.resize((nw, nh), Image.Resampling.LANCZOS)

    canvas = Image.new("RGBA", (out_size, out_size), (0, 0, 0, 0))
    canvas.paste(pil_res, ((out_size - nw) // 2, (out_size - nh) // 2), pil_res)
    return canvas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--concept", type=Path, default=REPO_ROOT / "assets" / "references" / "00_luna_concept_sheet.jpg")
    ap.add_argument("--side-sheet", type=Path, default=None, help="2-panel Left|Right side turnaround image")
    ap.add_argument("--front-apose", type=Path, default=None, help="Clean symmetric Front A-Pose image")
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "work" / "inputs")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.concept and args.concept.exists():
        c_img = Image.open(args.concept).convert("RGB")
        W, H = c_img.size
        clean_cutout_from_crop(c_img.crop((0, 0, W // 2, H))).save(args.out_dir / "front_idol.png")
        clean_cutout_from_crop(c_img.crop((W // 2, 0, W, H))).save(args.out_dir / "back_apose.png")

    if args.side_sheet and args.side_sheet.exists():
        s_img = Image.open(args.side_sheet).convert("RGB")
        SW, SH = s_img.size
        clean_cutout_from_crop(s_img.crop((0, 0, SW // 2, SH))).save(args.out_dir / "left_apose.png")
        clean_cutout_from_crop(s_img.crop((SW // 2, 0, SW, SH))).save(args.out_dir / "right_apose.png")

    if args.front_apose and args.front_apose.exists():
        af_img = Image.open(args.front_apose).convert("RGB")
        clean_cutout_from_crop(af_img).save(args.out_dir / "front_apose.png")

    print("PREPARE_INPUTS_OK:", sorted(p.name for p in args.out_dir.glob("*.png")))


if __name__ == "__main__":
    main()
