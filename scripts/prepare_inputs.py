"""Prepare ultra-clean isolated RGBA cutouts of Luna (Idol Front, A-Pose Front, Back, Left, Right) and Poko!"""
import os
import numpy as np
from PIL import Image
from scipy import ndimage

V4_DIR = r"C:\Users\gustj\Documents\blender-showcase\vtuber_v4"
IN_DIR = os.path.join(V4_DIR, "inputs")
os.makedirs(IN_DIR, exist_ok=True)

CONCEPT = r"C:\Users\gustj\Documents\blender-showcase\vtuber\00_luna_concept_sheet.jpg"
SIDE_SHEET = r"C:\Users\gustj\.gemini\antigravity-cli\brain\50d868e7-edc5-42a8-905e-a6cc0729f7b8\luna_side_turnaround_v2_1797495434963.jpg"


def clean_cutout_from_crop(pil_rgb, bg_thresh=22, keep_largest_cc=True, pad_frac=0.07, out_size=1024):
    """Flood-fill background removal from image border (preserves pure-white clothing & sclera interior!)
    + optional largest-connected-component filter (cleanly removes floating Poko from Luna Front!).
    """
    arr = np.array(pil_rgb.convert("RGB"), dtype=np.float32)
    h, w, _ = arr.shape
    # Sample median background color from the 4 corners
    corners = np.concatenate([
        arr[:8, :8].reshape(-1, 3),
        arr[:8, -8:].reshape(-1, 3),
        arr[-8:, :8].reshape(-1, 3),
        arr[-8:, -8:].reshape(-1, 3),
    ], axis=0)
    bg = np.median(corners, axis=0)

    # Distance from background RGB
    dist = np.abs(arr - bg[None, None, :]).sum(axis=2)
    bg_cand = dist < bg_thresh

    # Flood-fill ONLY pixels connected to image outer border -> preserves white shirt/boots/eyes inside character!
    border_seed = np.zeros((h, w), dtype=bool)
    border_seed[0, :] = bg_cand[0, :]
    border_seed[-1, :] = bg_cand[-1, :]
    border_seed[:, 0] = bg_cand[:, 0]
    border_seed[:, -1] = bg_cand[:, -1]

    bg_mask = ndimage.binary_propagation(border_seed, mask=bg_cand)
    # Also remove tiny enclosed interior background holes (e.g., gap between arm and torso, between legs!)
    # Detect enclosed light-gray regions matching exact bg color (> 150 pixels)
    fg = ~bg_mask
    # Check interior bg_cand holes that closely match bg color (dist < 16)
    inner_bg = bg_cand & fg & (dist < 15)
    lbl_in, n_in = ndimage.label(inner_bg)
    for idx in range(1, n_in + 1):
        comp = (lbl_in == idx)
        if comp.sum() > 80:
            # Verify it's not pure bright white (blouse/collar has luminance > bg+12)
            mean_col = arr[comp].mean(axis=0)
            if np.abs(mean_col - bg).sum() < 14:
                fg[comp] = False

    if keep_largest_cc:
        # Keep ONLY the main character connected component (automatically drops floating Poko & sparkles!)
        # Dilate slightly first so dangling gold stars / chains stay attached to main character!
        fg_dil = ndimage.binary_dilation(fg, iterations=5)
        lbl, n_cc = ndimage.label(fg_dil)
        if n_cc > 1:
            sizes = [(lbl == i).sum() for i in range(1, n_cc + 1)]
            best = 1 + int(np.argmax(sizes))
            fg = fg & (lbl == best)

    # Anti-aliased soft alpha edge (1px feather)
    alpha = fg.astype(np.float32)
    alpha_er = ndimage.binary_erosion(fg, iterations=1).astype(np.float32)
    edge = (fg & (~alpha_er.astype(bool)))
    alpha[edge] = np.clip((dist[edge] - 10.0) / 35.0, 0.0, 1.0)

    ys, xs = np.where(alpha > 0.1)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    crop_rgb = np.array(pil_rgb.convert("RGB"))[y0:y1, x0:x1]
    crop_a = (alpha[y0:y1, x0:x1] * 255).astype(np.uint8)
    rgba = np.dstack([crop_rgb, crop_a])
    pil_fg = Image.fromarray(rgba, mode="RGBA")

    # Fit centered into square out_size x out_size with clean margin
    ch, cw = crop_rgb.shape[:2]
    target = int(out_size * (1.0 - 2.0 * pad_frac))
    sc = min(target / float(cw), target / float(ch))
    nw, nh = max(1, int(round(cw * sc))), max(1, int(round(ch * sc)))
    pil_res = pil_fg.resize((nw, nh), Image.Resampling.LANCZOS)

    canvas = Image.new("RGBA", (out_size, out_size), (0, 0, 0, 0))
    canvas.paste(pil_res, ((out_size - nw) // 2, (out_size - nh) // 2), pil_res)
    return canvas


def main(apose_front_path=None):
    c_img = Image.open(CONCEPT).convert("RGB")
    W, H = c_img.size
    # 1. Luna Idol Front (left half of concept sheet — largest CC removes Poko cleanly!)
    front_crop = c_img.crop((0, 0, W // 2, H))
    luna_idol = clean_cutout_from_crop(front_crop, bg_thresh=24, keep_largest_cc=True, pad_frac=0.06, out_size=1024)
    luna_idol.save(os.path.join(IN_DIR, "luna_front_idol.png"))

    # 2. Poko Front (isolate Poko region right of Luna's head in concept sheet!)
    poko_crop = c_img.crop((int(W * 0.37), int(H * 0.12), int(W * 0.48), int(H * 0.34)))
    poko_rgba = clean_cutout_from_crop(poko_crop, bg_thresh=20, keep_largest_cc=True, pad_frac=0.12, out_size=768)
    poko_rgba.save(os.path.join(IN_DIR, "poko_front.png"))

    # 3. Luna Back A-Pose (right half of concept sheet!)
    back_crop = c_img.crop((W // 2, 0, W, H))
    luna_back = clean_cutout_from_crop(back_crop, bg_thresh=24, keep_largest_cc=True, pad_frac=0.06, out_size=1024)
    luna_back.save(os.path.join(IN_DIR, "luna_back_apose.png"))

    # 4. Luna Left & Right Side Profiles from Nano Banana side turnaround!
    if os.path.exists(SIDE_SHEET):
        s_img = Image.open(SIDE_SHEET).convert("RGB")
        SW, SH = s_img.size
        left_crop = s_img.crop((0, 0, SW // 2, SH))
        right_crop = s_img.crop((SW // 2, 0, SW, SH))
        clean_cutout_from_crop(left_crop, bg_thresh=24, keep_largest_cc=True, pad_frac=0.06, out_size=1024).save(os.path.join(IN_DIR, "luna_left_apose.png"))
        clean_cutout_from_crop(right_crop, bg_thresh=24, keep_largest_cc=True, pad_frac=0.06, out_size=1024).save(os.path.join(IN_DIR, "luna_right_apose.png"))

    # 5. Luna Front A-Pose (if provided!)
    if apose_front_path and os.path.exists(apose_front_path):
        af_img = Image.open(apose_front_path).convert("RGB")
        clean_cutout_from_crop(af_img, bg_thresh=24, keep_largest_cc=True, pad_frac=0.06, out_size=1024).save(os.path.join(IN_DIR, "luna_front_apose.png"))

    print("PREPARE_INPUTS_OK:", os.listdir(IN_DIR))


if __name__ == "__main__":
    import sys
    main(sys.argv[1] if len(sys.argv) > 1 else None)
