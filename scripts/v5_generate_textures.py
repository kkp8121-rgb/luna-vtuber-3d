"""Generate custom high-resolution (2048px) Luna V5 studio anime textures mapped 1:1 onto the
CC0 Sendagaya_Shino.vrm quad UV layouts (ZERO projection artifacts, ZERO inner-leg Voronoi bleed!).
"""
import argparse
import math
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

REPO_ROOT = Path(__file__).resolve().parent.parent
V5_DIR = REPO_ROOT / "work" / "v5"
SRC_TEX = V5_DIR / "base" / "extracted_textures"
OUT_TEX = V5_DIR / "textures"


def srgb_to_float(im):
    return np.asarray(im.convert("RGBA"), dtype=np.float32) / 255.0


def float_to_pil(arr):
    return Image.fromarray(np.clip(arr * 255.0, 0, 255).astype(np.uint8), "RGBA")


def build_luna_iris():
    """2048x1024 Starry Purple-to-Cyan Anime Galaxy Irises aligned 1:1 with VRoid EyeIris UV!"""
    base = Image.open(SRC_TEX / "F00_000_EyeIris_00.png").convert("RGBA").resize((2048, 1024), Image.LANCZOS)
    arr = srgb_to_float(base)
    alpha = arr[:, :, 3]

    # Locate the exact bounding centers of BOTH left and right iris masks from alpha!
    H, W = alpha.shape
    out = np.zeros((H, W, 4), dtype=np.float32)

    for half_idx, (x0, x1) in enumerate([(0, W // 2), (W // 2, W)]):
        sub_a = alpha[:, x0:x1]
        ys, xs = np.where(sub_a > 0.15)
        cy = float(ys.mean())
        cx = float(xs.mean()) + x0
        ry = float(ys.max() - ys.min()) * 0.50
        rx = float(xs.max() - xs.min()) * 0.50

        yy, xx = np.mgrid[0:H, x0:x1].astype(np.float32)
        dx = (xx - cx) / max(1.0, rx)
        dy = (yy - cy) / max(1.0, ry)  # -1 = top of iris, +1 = bottom of iris
        r = np.sqrt(dx * dx + dy * dy)
        theta = np.arctan2(dy, dx)

        # Base rich anime vertical gradient: deep indigo top -> vivid amethyst mid -> radiant cyan bottom!
        t_v = np.clip((dy + 0.85) / 1.70, 0.0, 1.0)
        c_top = np.array([0.14, 0.09, 0.36], dtype=np.float32)      # Deep starry indigo
        c_mid = np.array([0.42, 0.25, 0.86], dtype=np.float32)      # Luminous amethyst violet
        c_low = np.array([0.24, 0.86, 1.00], dtype=np.float32)      # Radiant aqua cyan
        c_bot = np.array([0.74, 0.98, 1.00], dtype=np.float32)      # Bright crystal cyan glow

        col = np.zeros((H, x1 - x0, 3), dtype=np.float32)
        for ch in range(3):
            col[:, :, ch] = np.interp(t_v, [0.0, 0.42, 0.74, 1.0], [c_top[ch], c_mid[ch], c_low[ch], c_bot[ch]])

        # Fine radial anime iris fiber striations!
        fibers = 0.5 + 0.5 * np.sin(theta * 36.0 + 0.4 * np.sin(theta * 11.0))
        fib_mask = np.clip((r - 0.30) / 0.45, 0.0, 1.0) * np.clip((0.92 - r) / 0.25, 0.0, 1.0)
        col *= (0.91 + 0.16 * fibers[:, :, None] * fib_mask[:, :, None])

        # Luminous lower crescent glow (classic Hololive/Genshin eye jewel!)
        cres = np.exp(-((dx / 0.62) ** 2 + ((dy - 0.48) / 0.30) ** 2))
        col += cres[:, :, None] * np.array([0.18, 0.36, 0.42], dtype=np.float32)

        # Subtle orchid-magenta inner ring around pupil
        ring = np.exp(-((r - 0.44) / 0.11) ** 2) * np.clip(0.8 - dy * 0.5, 0.2, 1.0)
        col += ring[:, :, None] * np.array([0.26, 0.08, 0.34], dtype=np.float32)

        # Deep crisp plum-indigo oval pupil in center
        rp = np.sqrt((dx / 0.33) ** 2 + ((dy + 0.04) / 0.42) ** 2)
        pupil_w = np.clip((1.0 - rp) * 6.0, 0.0, 1.0)
        pupil_col = np.array([0.11, 0.07, 0.26], dtype=np.float32)
        col = col * (1.0 - pupil_w[:, :, None]) + pupil_col * pupil_w[:, :, None]

        # Upper-eyelid dark shadow crescent for 3D depth
        top_sh = np.clip((-dy - 0.22) / 0.65, 0.0, 1.0) ** 1.4
        col *= (1.0 - 0.52 * top_sh[:, :, None])

        # Crisp dark violet outer limbal ring
        rim = np.clip((r - 0.78) / 0.22, 0.0, 1.0) ** 1.6
        rim_col = np.array([0.12, 0.08, 0.28], dtype=np.float32)
        col = col * (1.0 - 0.85 * rim[:, :, None]) + rim_col * (0.85 * rim[:, :, None])

        # Cute crisp starlight catchlight sparkles baked subtly inside lower iris!
        sp1 = np.exp(-(((dx + 0.32) / 0.10) ** 2 + ((dy - 0.36) / 0.10) ** 2))
        sp2 = np.exp(-(((dx - 0.34) / 0.07) ** 2 + ((dy - 0.44) / 0.07) ** 2))
        sp3 = np.exp(-(((dx + 0.02) / 0.05) ** 2 + ((dy - 0.62) / 0.05) ** 2))
        col += (0.85 * sp1 + 0.75 * sp2 + 0.65 * sp3)[:, :, None] * np.array([0.85, 0.98, 1.0], dtype=np.float32)

        out[:, x0:x1, :3] = np.clip(col, 0.0, 1.0)
        out[:, x0:x1, 3] = sub_a

    float_to_pil(out).save(OUT_TEX / "luna_v5_iris.png")
    print("WROTE luna_v5_iris.png")


def build_luna_eye_highlight():
    """2048x1024 Crisp glossy anime white catchlights + sparkle dots!"""
    base = Image.open(SRC_TEX / "F00_000_EyeHighlight_00.png").convert("RGBA").resize((2048, 1024), Image.LANCZOS)
    arr = srgb_to_float(base)
    H, W, _ = arr.shape
    out = Image.new("RGBA", (W, H), (255, 255, 255, 0))
    draw = ImageDraw.Draw(out)

    # Locate centers of original highlights to align identically
    for x0, x1 in [(0, W // 2), (W // 2, W)]:
        sub_a = arr[:, x0:x1, 3]
        ys, xs = np.where(sub_a > 0.20)
        cy = int(ys.mean())
        cx = int(xs.mean()) + x0
        # Main crisp glossy upper-left anime oval catchlight
        draw.ellipse((cx - 72, cy - 52, cx + 72, cy + 52), fill=(255, 255, 255, 252))
        # Cute secondary lower-right sparkle dot!
        draw.ellipse((cx + 150, cy + 125, cx + 198, cy + 173), fill=(235, 252, 255, 235))
        # Tiny top-right accent dot
        draw.ellipse((cx + 108, cy - 34, cx + 136, cy - 6), fill=(255, 255, 255, 210))

    out = out.filter(ImageFilter.GaussianBlur(radius=1.5))
    out.save(OUT_TEX / "luna_v5_eye_highlight.png")
    print("WROTE luna_v5_eye_highlight.png")


def build_luna_eyelines_and_brows():
    """Soft deep plum-indigo eyelashes/eyelines + cool silver-lavender eyebrows!"""
    for src_name, dst_name, tint in [
        ("F00_000_FaceEyeline_00.png", "luna_v5_eyeline.png", (0.17, 0.13, 0.28)),
        ("F00_000_FaceEyelash_00.png", "luna_v5_eyelash.png", (0.19, 0.14, 0.30)),
        ("F00_000_FaceBrow_00.png", "luna_v5_eyebrow.png", (0.54, 0.51, 0.68)),
    ]:
        im = Image.open(SRC_TEX / src_name).convert("RGBA").resize((2048, 512), Image.LANCZOS)
        arr = srgb_to_float(im)
        # Preserve original tonal alpha & shading density, shift hue cleanly to Luna's palette
        lum = 0.30 * arr[:, :, 0] + 0.59 * arr[:, :, 1] + 0.11 * arr[:, :, 2]
        for ch in range(3):
            arr[:, :, ch] = np.clip(tint[ch] * (0.65 + 0.70 * lum), 0.0, 1.0)
        float_to_pil(arr).save(OUT_TEX / dst_name)
        print(f"WROTE {dst_name}")


def build_luna_face_and_body():
    """2048x2048 Porcelain-peach anime Face + matching Body with crisp twin-cyan-striped charcoal thigh-highs!"""
    # --- 1. FACE ---
    face_im = Image.open(SRC_TEX / "F00_000_Face_00.png").convert("RGBA").resize((2048, 2048), Image.LANCZOS)
    farr = srgb_to_float(face_im)
    # Brighten & clean into luminous Japanese VTuber porcelain-peach skin (matching Luna concept!)
    f_rgb = farr[:, :, :3]
    f_rgb = np.clip(f_rgb * np.array([1.03, 1.045, 1.065], dtype=np.float32) + np.array([0.02, 0.025, 0.03], dtype=np.float32), 0.0, 1.0)

    # Add adorable soft anime coral-pink cheek blush + delicate diagonal blush hatches (////) on both cheeks!
    H, W = 2048, 2048
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    blush = np.zeros((H, W), dtype=np.float32)
    for bcx in (690.0, 1358.0):
        bcy = 1355.0
        g = np.exp(-(((xx - bcx) / 145.0) ** 2 + ((yy - bcy) / 88.0) ** 2))
        blush = np.maximum(blush, g)
    blush_col = np.array([1.00, 0.64, 0.68], dtype=np.float32)
    f_rgb = f_rgb * (1.0 - 0.32 * blush[:, :, None]) + blush_col * (0.32 * blush[:, :, None])
    farr[:, :, :3] = f_rgb
    face_pil = float_to_pil(farr)

    # Subtle diagonal anime cheek blush strokes (`////`)
    b_ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    bd = ImageDraw.Draw(b_ov)
    for bcx in (685, 1363):
        for k in (-36, -12, 12, 36):
            bd.line((bcx + k - 10, 1378, bcx + k + 12, 1338), fill=(248, 125, 140, 115), width=6)
    b_ov = b_ov.filter(ImageFilter.GaussianBlur(radius=2.2))
    face_pil = Image.alpha_composite(face_pil, b_ov)
    face_pil.save(OUT_TEX / "luna_v5_face.png")
    print("WROTE luna_v5_face.png")

    # --- 2. BODY (Matching Porcelain Skin + Luna's Charcoal-Navy Thigh-High Stockings with Twin Cyan Stripes!) ---
    body_im = Image.open(SRC_TEX / "F00_000_Body_00.png").convert("RGBA").resize((2048, 2048), Image.LANCZOS)
    barr = srgb_to_float(body_im)
    b_rgb = barr[:, :, :3]

    # Match skin brightness/tint identically to luna_v5_face so neck-to-face seam is 100% invisible!
    is_skin = (b_rgb[:, :, 0] > 0.60) & (b_rgb[:, :, 1] > 0.45) & ((b_rgb[:, :, 0] - b_rgb[:, :, 2]) > 0.05)
    b_rgb_clean = np.clip(b_rgb * np.array([1.03, 1.045, 1.065], dtype=np.float32) + np.array([0.02, 0.025, 0.03], dtype=np.float32), 0.0, 1.0)
    b_rgb[is_skin] = b_rgb_clean[is_skin]

    # Replace underwear / shorts area cleanly with tasteful dark indigo-navy modest anime safety shorts!
    shorts_col = np.array([0.16, 0.16, 0.27], dtype=np.float32)
    shorts_zone = np.zeros((2048, 2048), dtype=bool)
    shorts_zone[950:1360, 495:1553] = True
    is_white_undie = shorts_zone & (b_rgb[:, :, 2] > 0.65) & (np.abs(b_rgb[:, :, 0] - b_rgb[:, :, 2]) < 0.18)
    b_rgb[is_white_undie] = shorts_col

    # Paint RAZOR-SHARP 360-degree Charcoal-Navy Thigh-High Stockings + Twin Glowing Cyan Stripes on BOTH leg strips!
    # Exact measured Z=0.60m -> PIL top-down y=1372 / 2048 (leaves ~14cm clean zettai-ryouiki thigh below skirt hem Z=0.742!)
    sock_base = np.array([0.195, 0.190, 0.285], dtype=np.float32)
    sock_hi   = np.array([0.275, 0.268, 0.390], dtype=np.float32)
    cyan_str  = np.array([0.42, 0.94, 1.00], dtype=np.float32)

    for lx0, lx1 in [(0, 494), (1554, 2048)]:
        lw = lx1 - lx0
        # Subtle cylindrical sheen highlight down the front centerline of each thigh-high stocking!
        x_norm = np.linspace(-1.0, 1.0, lw, dtype=np.float32)
        sheen = np.exp(-((x_norm / 0.45) ** 2)) * 0.65
        strip_col = sock_base[None, None, :] * (1.0 - sheen[None, :, None]) + sock_hi[None, None, :] * sheen[None, :, None]
        # Top elastic cuff shadow line (3px) at y=1370..1374
        b_rgb[1368:1372, lx0:lx1] *= 0.84
        # Full charcoal-navy stocking from y=1372 down to y=2048
        b_rgb[1372:2048, lx0:lx1] = strip_col
        # Crisp twin aqua-cyan stripes near stocking top (Luna's signature!)
        b_rgb[1392:1408, lx0:lx1] = cyan_str
        b_rgb[1422:1438, lx0:lx1] = cyan_str
        # Subtle dark seam outline around stripes for crisp anime readability
        b_rgb[1390:1392, lx0:lx1] *= 0.65
        b_rgb[1408:1410, lx0:lx1] *= 0.65
        b_rgb[1420:1422, lx0:lx1] *= 0.65
        b_rgb[1438:1440, lx0:lx1] *= 0.65

    # Also match feet/toes dark socks cleanly to charcoal-navy sock_base
    dark_feet = (np.arange(2048)[:, None] > 1180) & (np.arange(2048)[None, :] >= 494) & (np.arange(2048)[None, :] < 1554) & (b_rgb.mean(axis=2) < 0.30)
    b_rgb[dark_feet] = sock_base

    barr[:, :, :3] = np.clip(b_rgb, 0.0, 1.0)
    float_to_pil(barr).save(OUT_TEX / "luna_v5_body.png")
    print("WROTE luna_v5_body.png")


def build_luna_blouse_and_skirt():
    """2048x2048 Crisp White Sailor Blouse with Cyan Collar Stripes + 2048x1024 Luna Pleated Skirt!"""
    # --- 1. SAILOR BLOUSE (from F00_001_Tops_01.png UV layout) ---
    top_im = Image.open(SRC_TEX / "F00_001_Tops_01.png").convert("RGBA").resize((2048, 2048), Image.LANCZOS)
    tarr = srgb_to_float(top_im)
    trgb = tarr[:, :, :3]
    lum = 0.30 * trgb[:, :, 0] + 0.59 * trgb[:, :, 1] + 0.11 * trgb[:, :, 2]

    # Convert the entire torso vest + shirt into crisp luminous pure-white anime sailor blouse with soft lavender folds!
    blouse = np.zeros_like(trgb)
    sub_l = lum[740:, :]
    med = float(np.median(sub_l))
    fold = np.clip(0.95 + (sub_l - med) * 0.28, 0.86, 1.0)
    blouse[740:, :, 0] = np.clip(fold * 0.985, 0.0, 1.0)
    blouse[740:, :, 1] = np.clip(fold * 0.990, 0.0, 1.0)
    blouse[740:, :, 2] = np.clip(fold * 1.000, 0.0, 1.0)

    # Upper collar & sleeve region (y < 740): crisp white sailor collar with luminous aqua-cyan trim!
    # In F00_001_Tops_01.png, the sailor collar blue trim has high B-R difference!
    top_sub = trgb[:740, :]
    is_blue_collar = (top_sub[:, :, 2] - top_sub[:, :, 0]) > 0.14
    white_top = np.zeros_like(top_sub)
    l_top = np.clip(0.86 + (lum[:740, :] - 0.55) * 0.35, 0.76, 1.0)
    white_top[:, :, 0] = l_top * 0.96
    white_top[:, :, 1] = l_top * 0.975
    white_top[:, :, 2] = l_top * 1.00
    # Turn blue collar border cleanly into Luna's bright aqua-cyan double-trimmed sailor collar!
    cyan_collar = np.array([0.45, 0.92, 0.98], dtype=np.float32)
    white_top[is_blue_collar] = white_top[is_blue_collar] * 0.35 + cyan_collar * 0.65
    blouse[:740, :] = white_top

    tarr[:, :, :3] = np.clip(blouse, 0.0, 1.0)
    blouse_pil = float_to_pil(tarr)
    # Draw crisp sailor blouse center placket + subtle pearl buttons on the front chest (x~1024, y~740..1780)
    d = ImageDraw.Draw(blouse_pil)
    d.line((1024, 960, 1024, 1850), fill=(192, 198, 224, 255), width=5)
    for by in (1120, 1300, 1480, 1660):
        d.ellipse((1014, by - 10, 1034, by + 10), fill=(240, 245, 255, 255), outline=(170, 180, 214, 255), width=3)
    # Crisp aqua-cyan horizontal stripe along back sailor collar panel (x=680..1365, y=380..410)
    d.rectangle((670, 388, 1375, 412), fill=(108, 232, 248, 255))
    d.rectangle((670, 424, 1375, 438), fill=(108, 232, 248, 255))
    blouse_pil.save(OUT_TEX / "luna_v5_blouse.png")
    print("WROTE luna_v5_blouse.png")

    # --- 2. PLEATED MINI-SKIRT (from F00_001_Bottoms_01.png UV layout, upscaled to 2048x1024!) ---
    sk_im = Image.open(SRC_TEX / "F00_001_Bottoms_01.png").convert("RGBA").resize((2048, 1024), Image.LANCZOS)
    sarr = srgb_to_float(sk_im)
    srgb = sarr[:, :, :3]
    slum = 0.30 * srgb[:, :, 0] + 0.59 * srgb[:, :, 1] + 0.11 * srgb[:, :, 2]

    # Rich Luna indigo-navy skirt preserving exact crisp VRoid pleat depth shadows!
    sk_col = np.zeros_like(srgb)
    # Enhance pleat contrast cleanly into deep indigo-navy (#2C2E52 lit, #1B1C36 shadow)
    fac = np.clip(slum / 0.34, 0.35, 1.25)
    sk_col[:, :, 0] = np.clip(0.18 * fac, 0.0, 1.0)
    sk_col[:, :, 1] = np.clip(0.19 * fac, 0.0, 1.0)
    sk_col[:, :, 2] = np.clip(0.34 * fac, 0.0, 1.0)

    # Add Luna's iconic TWIN PASTEL-LAVENDER HEM STRIPES (exact measured hem y=1003, stripes at y=916..932 & 948..964!)
    lav_stripe = np.array([0.82, 0.74, 0.98], dtype=np.float32)
    for y0, y1 in [(914, 930), (946, 962)]:
        # Modulate slightly by pleat fold shadow so stripes bend organically into every pleat!
        pleat_sh = np.clip(0.68 + 0.32 * fac[y0:y1, :], 0.65, 1.05)[:, :, None]
        sk_col[y0:y1, :] = np.clip(lav_stripe[None, None, :] * pleat_sh, 0.0, 1.0)

    # Crisp dark waistband line at y=318..395
    sk_col[320:392, :] *= 0.86

    sarr[:, :, :3] = sk_col
    float_to_pil(sarr).save(OUT_TEX / "luna_v5_skirt.png")
    print("WROTE luna_v5_skirt.png")


def build_luna_hair_and_scalp():
    """1024x1024 Silky Silver-White -> Pastel Lavender Tip Anime Hair Texture with Strand Striations & Angel-Ring!"""
    H, W = 1024, 1024
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    v = yy / float(H - 1)  # 0 = root (top), 1 = tapered tip (bottom)
    u = xx / float(W - 1)

    c_root = np.array([0.97, 0.975, 1.000], dtype=np.float32)   # Bright luminous silver-white!
    c_mid  = np.array([0.92, 0.920, 0.985], dtype=np.float32)   # Soft pearl-silver
    c_tip  = np.array([0.81, 0.780, 0.960], dtype=np.float32)   # Delicate pastel-lavender tips!

    col = np.zeros((H, W, 3), dtype=np.float32)
    for ch in range(3):
        col[:, :, ch] = np.interp(v, [0.0, 0.55, 1.0], [c_root[ch], c_mid[ch], c_tip[ch]])

    # Fine anime hair strand shading striations along U
    strands = (
        0.50 * np.sin(u * 2.0 * math.pi * 24.0)
        + 0.30 * np.sin(u * 2.0 * math.pi * 58.0 + 1.1)
        + 0.20 * np.sin(u * 2.0 * math.pi * 110.0 + 2.3)
    )
    # Stronger subtle strand shading toward lavender hue
    col[:, :, 0] *= (0.97 + 0.03 * strands)
    col[:, :, 1] *= (0.965 + 0.035 * strands)
    col[:, :, 2] *= (0.985 + 0.015 * strands)

    # Soft anime angel-ring specular highlight band around v ≈ 0.24..0.34
    ring_v = 0.29 + 0.025 * np.sin(u * 2.0 * math.pi * 8.0)
    angel = np.exp(-((v - ring_v) / 0.045) ** 2) * (0.65 + 0.35 * np.clip(strands + 0.3, 0.0, 1.0))
    col = np.clip(col + angel[:, :, None] * np.array([0.09, 0.09, 0.10], dtype=np.float32), 0.0, 1.0)

    out = np.ones((H, W, 4), dtype=np.float32)
    out[:, :, :3] = col
    float_to_pil(out).save(OUT_TEX / "luna_v5_hair_grad.png")

    # Matching scalp texture (replace dark blue HairBack_00 with luminous silver-white!)
    sc_im = Image.open(SRC_TEX / "F00_000_HairBack_00.png").convert("RGBA").resize((1024, 1024), Image.LANCZOS)
    sc = srgb_to_float(sc_im)
    sl = 0.3 * sc[:, :, 0] + 0.59 * sc[:, :, 1] + 0.11 * sc[:, :, 2]
    sc_out = np.ones_like(sc)
    sc_out[:, :, 0] = np.clip(0.90 + 0.09 * sl, 0.0, 1.0)
    sc_out[:, :, 1] = np.clip(0.90 + 0.09 * sl, 0.0, 1.0)
    sc_out[:, :, 2] = np.clip(0.96 + 0.04 * sl, 0.0, 1.0)
    sc_out[:, :, 3] = sc[:, :, 3]
    float_to_pil(sc_out).save(OUT_TEX / "luna_v5_scalp.png")
    print("WROTE luna_v5_hair_grad.png & luna_v5_scalp.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", type=Path, default=V5_DIR)
    args = ap.parse_args()
    SRC_TEX = args.work_dir / "base" / "extracted_textures"
    OUT_TEX = args.work_dir / "textures"
    OUT_TEX.mkdir(parents=True, exist_ok=True)
    build_luna_iris()
    build_luna_eye_highlight()
    build_luna_eyelines_and_brows()
    build_luna_face_and_body()
    build_luna_blouse_and_skirt()
    build_luna_hair_and_scalp()
    print("ALL_V5_TEXTURES_OK")
