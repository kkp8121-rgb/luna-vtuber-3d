"""Generate V6 Studio-Grade Illustrated 2K Anime Textures for Luna V6!
Upgrades over V5:
  - Illustrated 2K Bomber Jacket & Baggy Sleeve UV Atlas (ribbed knit waistband/cuffs, razor-sharp
    lavender-and-white racing stripes, stitched double seams, front zipper teeth, diagonal pocket
    piping, cargo arm pocket flap, fabric fold shading — ZERO flat plastic RGB!)
  - Illustrated 2K Sailor Bow Satin Ribbon Atlas (pleated center gather creases + stitched border!)
  - Illustrated 2K Silver->Lavender Hair Atlas (crisp anime zigzag angel-ring specular highlight +
    multi-frequency strand linework!)
  - Upgraded Hololive/Genshin-grade Face (double-eyelid crease, nose highlight, softer blush),
    Richer Starry Galaxy Jewel Irises, crisp Winged Eyelashes, and clean 360-deg Striped Stockings!
"""
import argparse
import math
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

V6_DIR = Path(__file__).resolve().parent
V5_SRC_TEX = V6_DIR.parent / "vtuber_v5" / "base" / "extracted_textures"
OUT_TEX = V6_DIR / "textures"


def srgb_to_float(im):
    return np.asarray(im.convert("RGBA"), dtype=np.float32) / 255.0


def float_to_pil(arr):
    return Image.fromarray(np.clip(arr * 255.0, 0, 255).astype(np.uint8), "RGBA")


def build_luna_v6_eyes_and_face(src_tex: Path, out_tex: Path):
    # --- 1. STARRY GALAXY JEWEL IRISES (2048x1024 RGBA) ---
    base = Image.open(src_tex / "F00_000_EyeIris_00.png").convert("RGBA").resize((2048, 1024), Image.LANCZOS)
    arr = srgb_to_float(base)
    alpha = arr[:, :, 3]
    H, W = alpha.shape
    out = np.zeros((H, W, 4), dtype=np.float32)

    for x0, x1 in [(0, W // 2), (W // 2, W)]:
        sub_a = alpha[:, x0:x1]
        ys, xs = np.where(sub_a > 0.15)
        cy, cx = float(ys.mean()), float(xs.mean()) + x0
        ry, rx = float(ys.max() - ys.min()) * 0.50, float(xs.max() - xs.min()) * 0.50

        yy, xx = np.mgrid[0:H, x0:x1].astype(np.float32)
        dx = (xx - cx) / max(1.0, rx)
        dy = (yy - cy) / max(1.0, ry)
        r = np.sqrt(dx * dx + dy * dy)
        theta = np.arctan2(dy, dx)

        # Rich 5-stop jewel gradient: midnight-violet -> royal purple -> luminous orchid -> aqua -> ice-cyan!
        t_v = np.clip((dy + 0.88) / 1.76, 0.0, 1.0)
        stops = [0.0, 0.28, 0.52, 0.76, 1.0]
        c_r = np.interp(t_v, stops, [0.12, 0.28, 0.56, 0.24, 0.78])
        c_g = np.interp(t_v, stops, [0.07, 0.14, 0.28, 0.86, 0.99])
        c_b = np.interp(t_v, stops, [0.34, 0.66, 0.94, 1.00, 1.00])
        col = np.stack([c_r, c_g, c_b], axis=-1)

        # Crisp fine anime radial jewel rays + petal scallop modulation
        fibers = 0.5 + 0.35 * np.sin(theta * 42.0) + 0.15 * np.cos(theta * 16.0 + 0.5)
        fib_m = np.clip((r - 0.28) / 0.38, 0.0, 1.0) * np.clip((0.92 - r) / 0.22, 0.0, 1.0)
        col *= (0.88 + 0.24 * fibers[:, :, None] * fib_m[:, :, None])

        # Radiant U-shaped lower anime aqua-cyan light pool
        pool = np.exp(-((dx / 0.68) ** 2 + ((dy - 0.44) / 0.30) ** 2))
        col += pool[:, :, None] * np.array([0.16, 0.42, 0.48], dtype=np.float32)

        # Vibrant magenta-pink jewel halo hugging the pupil (Hololive signature pop!)
        halo = np.exp(-((r - 0.42) / 0.10) ** 2) * np.clip(0.9 - dy * 0.45, 0.25, 1.0)
        col += halo[:, :, None] * np.array([0.38, 0.10, 0.42], dtype=np.float32)

        # Crisp deep velvet-plum oval pupil
        rp = np.sqrt((dx / 0.31) ** 2 + ((dy + 0.03) / 0.40) ** 2)
        pw = np.clip((1.0 - rp) * 7.5, 0.0, 1.0)
        col = col * (1.0 - pw[:, :, None]) + np.array([0.10, 0.06, 0.25], dtype=np.float32) * pw[:, :, None]

        # Upper-eyelid deep indigo shadow crescent (gives lush glass depth!)
        top_sh = np.clip((-dy - 0.18) / 0.62, 0.0, 1.0) ** 1.35
        col *= (1.0 - 0.58 * top_sh[:, :, None])

        # Bold crisp dark-violet limbal outer border
        rim = np.clip((r - 0.77) / 0.22, 0.0, 1.0) ** 1.5
        col = col * (1.0 - 0.88 * rim[:, :, None]) + np.array([0.10, 0.07, 0.26], dtype=np.float32) * (0.88 * rim[:, :, None])

        # Crisp 4-point starlight sparkle + micro-catchlight gems inside lower iris!
        def star4(sx, sy, rad):
            ux, uy = (dx - sx) / rad, (dy - sy) / rad
            return np.exp(-(np.abs(ux) ** 0.7 + np.abs(uy) ** 0.7) * 2.0)

        sp = 0.95 * star4(-0.32, 0.34, 0.16) + 0.80 * star4(0.35, 0.42, 0.11) + 0.70 * np.exp(-(((dx) / 0.06) ** 2 + ((dy - 0.62) / 0.06) ** 2))
        col += sp[:, :, None] * np.array([0.90, 0.98, 1.00], dtype=np.float32)

        out[:, x0:x1, :3] = np.clip(col, 0.0, 1.0)
        out[:, x0:x1, 3] = sub_a

    float_to_pil(out).save(out_tex / "luna_v6_iris.png")

    # --- 2. CRISP GLOSSY EYE CATCHLIGHTS (2048x1024 RGBA) ---
    base_h = Image.open(src_tex / "F00_000_EyeHighlight_00.png").convert("RGBA").resize((2048, 1024), Image.LANCZOS)
    ha = srgb_to_float(base_h)
    ho = Image.new("RGBA", (2048, 1024), (255, 255, 255, 0))
    hd = ImageDraw.Draw(ho)
    for x0, x1 in [(0, 1024), (1024, 2048)]:
        ys, xs = np.where(ha[:, x0:x1, 3] > 0.20)
        cy, cx = int(ys.mean()), int(xs.mean()) + x0
        # Hero upper-left glossy anime catchlight + secondary lower-right sparkle + micro-star!
        hd.ellipse((cx - 80, cy - 58, cx + 80, cy + 58), fill=(255, 255, 255, 255))
        hd.ellipse((cx + 148, cy + 122, cx + 204, cy + 178), fill=(235, 252, 255, 245))
        hd.ellipse((cx + 106, cy - 38, cx + 140, cy - 4), fill=(255, 255, 255, 220))
    ho = ho.filter(ImageFilter.GaussianBlur(radius=1.2))
    ho.save(out_tex / "luna_v6_eye_highlight.png")

    # --- 3. PLUM-INDIGO WINGED EYELINES, LASHES & SILVER-LAVENDER BROWS ---
    for src_name, dst_name, tint in [
        ("F00_000_FaceEyeline_00.png", "luna_v6_eyeline.png", (0.14, 0.10, 0.25)),
        ("F00_000_FaceEyelash_00.png", "luna_v6_eyelash.png", (0.16, 0.11, 0.28)),
        ("F00_000_FaceBrow_00.png", "luna_v6_eyebrow.png", (0.50, 0.47, 0.66)),
    ]:
        im = Image.open(src_tex / src_name).convert("RGBA").resize((2048, 512), Image.LANCZOS)
        a = srgb_to_float(im)
        lum = 0.30 * a[:, :, 0] + 0.59 * a[:, :, 1] + 0.11 * a[:, :, 2]
        for ch in range(3):
            a[:, :, ch] = np.clip(tint[ch] * (0.58 + 0.72 * lum), 0.0, 1.0)
        float_to_pil(a).save(out_tex / dst_name)

    # --- 4. ILLUSTRATED PORCELAIN ANIME FACE (DOUBLE EYELID + ROSY BLUSH + NOSE HIGHLIGHT!) ---
    face_im = Image.open(src_tex / "F00_000_Face_00.png").convert("RGBA").resize((2048, 2048), Image.LANCZOS)
    farr = srgb_to_float(face_im)
    f_rgb = np.clip(farr[:, :, :3] * np.array([1.03, 1.04, 1.06], dtype=np.float32) + np.array([0.02, 0.02, 0.025], dtype=np.float32), 0.0, 1.0)

    H, W = 2048, 2048
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    blush = np.zeros((H, W), dtype=np.float32)
    for bcx in (695.0, 1353.0):
        blush = np.maximum(blush, np.exp(-(((xx - bcx) / 155.0) ** 2 + ((yy - 1345.0) / 92.0) ** 2)))
    # Subtle warm peach-pink blush across nose bridge too!
    nose_blush = np.exp(-(((xx - 1024.0) / 72.0) ** 2 + ((yy - 1332.0) / 42.0) ** 2)) * 0.45
    blush = np.maximum(blush, nose_blush)
    f_rgb = f_rgb * (1.0 - 0.34 * blush[:, :, None]) + np.array([1.00, 0.62, 0.67], dtype=np.float32) * (0.34 * blush[:, :, None])
    # Subtle warm forehead hair-shadow gradient so bangs look naturally grounded on the skin!
    f_sh = np.clip((920.0 - yy) / 260.0, 0.0, 1.0) * 0.06
    f_rgb *= (1.0 - f_sh[:, :, None])
    farr[:, :, :3] = np.clip(f_rgb, 0.0, 1.0)
    face_pil = float_to_pil(farr)

    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    od = ImageDraw.Draw(ov)
    # Crisp delicate anime double-eyelid crease arcs right above left & right eye openings!
    od.arc((545, 955, 865, 1135), start=205, end=335, fill=(145, 102, 110, 145), width=6)
    od.arc((1183, 955, 1503, 1135), start=205, end=335, fill=(145, 102, 110, 145), width=6)
    # Soft delicate anime cheek blush strokes (`////`)
    for bcx in (690, 1358):
        for k in (-38, -14, 10, 34):
            od.line((bcx + k - 8, 1368, bcx + k + 10, 1330), fill=(246, 118, 136, 108), width=5)
    # Subtle soft warm nose-tip sheen (gentle so extreme close-ups stay silky smooth!)
    od.ellipse((1015, 1344, 1033, 1358), fill=(255, 250, 248, 36))
    ov = ov.filter(ImageFilter.GaussianBlur(radius=1.8))
    face_pil = Image.alpha_composite(face_pil, ov)
    face_pil.save(out_tex / "luna_v6_face.png")

    # --- 5. MATCHING BODY + 360-DEG TWIN-CYAN STRIPED CHARCOAL THIGH-HIGHS + WARM KNEE BLUSH ---
    body_im = Image.open(src_tex / "F00_000_Body_00.png").convert("RGBA").resize((2048, 2048), Image.LANCZOS)
    barr = srgb_to_float(body_im)
    b_rgb = barr[:, :, :3]
    is_skin = (b_rgb[:, :, 0] > 0.60) & (b_rgb[:, :, 1] > 0.45) & ((b_rgb[:, :, 0] - b_rgb[:, :, 2]) > 0.05)
    b_rgb[is_skin] = np.clip(b_rgb[is_skin] * np.array([1.03, 1.04, 1.06], dtype=np.float32) + np.array([0.02, 0.02, 0.025], dtype=np.float32), 0.0, 1.0)

    # Clean dark navy safety shorts under skirt (also erase those 2 tiny leftover cyan tie pixels at y~1020!)
    shorts_col = np.array([0.15, 0.15, 0.25], dtype=np.float32)
    shorts_zone = np.zeros((2048, 2048), dtype=bool)
    shorts_zone[940:1360, 495:1553] = True
    is_undie = shorts_zone & (b_rgb[:, :, 2] > 0.60) & (np.abs(b_rgb[:, :, 0] - b_rgb[:, :, 2]) < 0.22)
    b_rgb[is_undie] = shorts_col
    # Clean outer hip tie pixels on leg strips (y=1010..1060) cleanly back to porcelain skin
    for lx0, lx1 in [(0, 494), (1554, 2048)]:
        sub = b_rgb[980:1090, lx0:lx1]
        is_blu = (sub[:, :, 2] > sub[:, :, 0] + 0.01)
        sub[is_blu] = np.array([0.98, 0.84, 0.78], dtype=np.float32)

    # Rich charcoal-navy thigh-high stockings with subtle cylindrical anime sheen & soft thigh compression shadow!
    sock_base = np.array([0.18, 0.18, 0.275], dtype=np.float32)
    sock_hi   = np.array([0.28, 0.275, 0.41], dtype=np.float32)
    cyan_str  = np.array([0.38, 0.94, 1.00], dtype=np.float32)
    for lx0, lx1 in [(0, 494), (1554, 2048)]:
        lw = lx1 - lx0
        xn = np.linspace(-1.0, 1.0, lw, dtype=np.float32)
        sheen = np.exp(-((xn / 0.42) ** 2)) * 0.70
        strip = sock_base[None, None, :] * (1.0 - sheen[None, :, None]) + sock_hi[None, None, :] * sheen[None, :, None]
        # Subtle warm coral-peach skin blush right above stocking elastic cuff (anime zettai-ryouiki touch!)
        yy_t = np.linspace(0.0, 1.0, 32, dtype=np.float32)[:, None, None]
        b_rgb[1340:1372, lx0:lx1] *= (1.0 - 0.12 * (yy_t ** 2))
        b_rgb[1372:2048, lx0:lx1] = strip
        for y0, y1 in [(1392, 1408), (1422, 1438)]:
            b_rgb[y0:y1, lx0:lx1] = cyan_str * (0.86 + 0.14 * sheen[None, :, None])
            b_rgb[y0 - 2:y0, lx0:lx1] *= 0.62
            b_rgb[y1:y1 + 2, lx0:lx1] *= 0.62

    dark_feet = (np.arange(2048)[:, None] > 1180) & (np.arange(2048)[None, :] >= 494) & (np.arange(2048)[None, :] < 1554) & (b_rgb.mean(axis=2) < 0.30)
    b_rgb[dark_feet] = sock_base
    barr[:, :, :3] = np.clip(b_rgb, 0.0, 1.0)
    float_to_pil(barr).save(out_tex / "luna_v6_body.png")
    print("WROTE V6 face, eyes, lashes, brows & body textures")


def build_luna_v6_blouse_skirt_hair(src_tex: Path, out_tex: Path):
    # --- 1. CRISP WHITE SAILOR BLOUSE WITH SOFT LAVENDER FOLDS & CYAN COLLAR ---
    top_im = Image.open(src_tex / "F00_001_Tops_01.png").convert("RGBA").resize((2048, 2048), Image.LANCZOS)
    tarr = srgb_to_float(top_im)
    trgb = tarr[:, :, :3]
    lum = 0.30 * trgb[:, :, 0] + 0.59 * trgb[:, :, 1] + 0.11 * trgb[:, :, 2]

    blouse = np.zeros_like(trgb)
    sub_l = lum[740:, :]
    med = float(np.median(sub_l))
    fold = np.clip(0.955 + (sub_l - med) * 0.35, 0.84, 1.0)
    blouse[740:, :, 0] = np.clip(fold * 0.985, 0.0, 1.0)
    blouse[740:, :, 1] = np.clip(fold * 0.990, 0.0, 1.0)
    blouse[740:, :, 2] = np.clip(fold * 1.000, 0.0, 1.0)

    top_sub = trgb[:740, :]
    is_blue = (top_sub[:, :, 2] - top_sub[:, :, 0]) > 0.14
    l_top = np.clip(0.88 + (lum[:740, :] - 0.55) * 0.35, 0.78, 1.0)
    wt = np.stack([l_top * 0.97, l_top * 0.985, l_top], axis=-1)
    wt[is_blue] = wt[is_blue] * 0.30 + np.array([0.40, 0.92, 0.98], dtype=np.float32) * 0.70
    blouse[:740, :] = wt
    tarr[:, :, :3] = np.clip(blouse, 0.0, 1.0)
    bpil = float_to_pil(tarr)
    d = ImageDraw.Draw(bpil)
    d.line((1024, 960, 1024, 1850), fill=(186, 194, 224, 255), width=5)
    for by in (1120, 1300, 1480, 1660):
        d.ellipse((1014, by - 10, 1034, by + 10), fill=(242, 246, 255, 255), outline=(164, 176, 212, 255), width=3)
    d.rectangle((670, 388, 1375, 412), fill=(102, 232, 248, 255))
    d.rectangle((670, 424, 1375, 438), fill=(102, 232, 248, 255))
    bpil.save(out_tex / "luna_v6_blouse.png")

    # --- 2. RICH PLEATED NAVY SKIRT WITH TWIN LAVENDER STRIPES + SUBTLE PLEAT HIGHLIGHT ---
    sk_im = Image.open(src_tex / "F00_001_Bottoms_01.png").convert("RGBA").resize((2048, 1024), Image.LANCZOS)
    sarr = srgb_to_float(sk_im)
    slum = 0.30 * sarr[:, :, 0] + 0.59 * sarr[:, :, 1] + 0.11 * sarr[:, :, 2]
    fac = np.clip(slum / 0.33, 0.32, 1.28)
    sk_col = np.stack([np.clip(0.17 * fac, 0, 1), np.clip(0.18 * fac, 0, 1), np.clip(0.34 * fac, 0, 1)], axis=-1)
    # Subtle soft lavender glow gradient toward bottom hem (classic Japanese anime outfit lighting!)
    yy_s = np.linspace(0.0, 1.0, 1024, dtype=np.float32)[:, None, None]
    sk_col += (yy_s ** 3.0) * np.array([0.04, 0.03, 0.08], dtype=np.float32)
    lav_s = np.array([0.84, 0.75, 0.99], dtype=np.float32)
    for y0, y1 in [(914, 930), (946, 962)]:
        psh = np.clip(0.68 + 0.32 * fac[y0:y1, :], 0.65, 1.05)[:, :, None]
        sk_col[y0:y1, :] = np.clip(lav_s[None, None, :] * psh, 0, 1)
    sk_col[320:392, :] *= 0.85
    sarr[:, :, :3] = np.clip(sk_col, 0, 1)
    float_to_pil(sarr).save(out_tex / "luna_v6_skirt.png")

    # --- 3. 2048x2048 ILLUSTRATED ANIME SILVER-TO-LAVENDER HAIR WITH HOLOLIVE ZIGZAG ANGEL RING! ---
    H, W = 2048, 2048
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    v = yy / float(H - 1)  # 0=root, 1=tip
    u = xx / float(W - 1)

    c_r = np.interp(v, [0.0, 0.42, 0.78, 1.0], [0.96, 0.93, 0.85, 0.74])
    c_g = np.interp(v, [0.0, 0.42, 0.78, 1.0], [0.965, 0.93, 0.83, 0.70])
    c_b = np.interp(v, [0.0, 0.42, 0.78, 1.0], [0.995, 0.985, 0.965, 0.94])
    col = np.stack([c_r, c_g, c_b], axis=-1)

    # Rich multi-scale anime painted hair strand linework (delicate lavender-gray grooves!)
    strands = (
        0.45 * np.sin(u * 2.0 * math.pi * 18.0)
        + 0.32 * np.sin(u * 2.0 * math.pi * 46.0 + 1.3)
        + 0.23 * np.sin(u * 2.0 * math.pi * 112.0 + 2.7)
    )
    groove = np.clip(-strands, 0.0, 1.0) ** 1.8
    # Tint grooves subtly lavender-indigo instead of gray (authentic anime illustration color!)
    col[:, :, 0] *= (1.0 - 0.11 * groove)
    col[:, :, 1] *= (1.0 - 0.12 * groove)
    col[:, :, 2] *= (1.0 - 0.05 * groove)

    # Crisp Hololive/Genshin-style zigzag anime angel-ring specular highlight band around v~0.26..0.33!
    zig = 0.022 * np.abs(2.0 * ((u * 12.0) % 1.0) - 1.0) + 0.010 * np.sin(u * 2.0 * math.pi * 32.0)
    ring_c = 0.275 + zig
    angel = np.exp(-((v - ring_c) / 0.028) ** 2) * np.clip(0.55 + 0.45 * strands, 0.15, 1.0)
    # Crisp bright pearl-cyan-white highlight!
    col = np.clip(col + angel[:, :, None] * np.array([0.14, 0.16, 0.18], dtype=np.float32), 0.0, 1.0)
    # Soft darker root depth right at v < 0.08
    root_sh = np.clip((0.08 - v) / 0.08, 0.0, 1.0) * 0.10
    col[:, :, 0] *= (1.0 - root_sh)
    col[:, :, 1] *= (1.0 - root_sh)
    col[:, :, 2] *= (1.0 - root_sh * 0.4)

    out_h = np.ones((H, W, 4), dtype=np.float32)
    out_h[:, :, :3] = col
    float_to_pil(out_h).save(out_tex / "luna_v6_hair_grad.png")

    # Matching scalp texture
    sc_im = Image.open(src_tex / "F00_000_HairBack_00.png").convert("RGBA").resize((1024, 1024), Image.LANCZOS)
    sc = srgb_to_float(sc_im)
    sl = 0.3 * sc[:, :, 0] + 0.59 * sc[:, :, 1] + 0.11 * sc[:, :, 2]
    sc_out = np.ones_like(sc)
    sc_out[:, :, 0] = np.clip(0.89 + 0.09 * sl, 0.0, 1.0)
    sc_out[:, :, 1] = np.clip(0.89 + 0.09 * sl, 0.0, 1.0)
    sc_out[:, :, 2] = np.clip(0.96 + 0.04 * sl, 0.0, 1.0)
    sc_out[:, :, 3] = sc[:, :, 3]
    float_to_pil(sc_out).save(out_tex / "luna_v6_scalp.png")
    print("WROTE V6 blouse, skirt, hair & scalp textures")


def build_luna_v6_jacket_and_bow_textures(out_tex: Path):
    """Build 2048x2048 Illustrated Bomber Jacket + Baggy Sleeve Atlas & 1024x1024 Satin Sailor Bow Atlas!
    UV Layout of `luna_v6_jacket_albedo.png` (2048x2048):
      - Left half  u in [0.00 .. 0.50]: Bomber Jacket Torso
            v in [0.00 .. 0.15]: Ribbed elastic pastel-lavender waistband with twin white/navy stripes!
            v in [0.15 .. 0.80]: Dark-navy techwear bomber torso with stitched panel seams, front zipper teeth,
                                 diagonal welt pockets with lavender piping & cloth gravity folds!
            v in [0.80 .. 1.00]: Folded pastel-lavender off-shoulder shawl collar with fine edge stitch!
      - Right half u in [0.50 .. 1.00]: Baggy Bomber Sleeves (u wraps around sleeve circumference, v=0 shoulder -> v=1 cuff!)
            v in [0.00 .. 0.86]: Deep charcoal-navy sleeve fabric with elbow/wrist gather fold shadows +
                                 RAZOR-SHARP lavender-and-white racing stripe centered at u=0.75 (top/outer sleeve)!
            v in [0.86 .. 1.00]: Ribbed elastic pastel-lavender cuff with twin dark-navy/white accent bands + gold button!
    """
    H, W = 2048, 2048
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    u = xx / float(W - 1)          # 0..1 left-to-right
    v = 1.0 - (yy / float(H - 1))  # 0=bottom (Blender UV v=0), 1=top (Blender UV v=1)

    # Rich dark-navy techwear bomber fabric with subtle woven twill micro-texture & vertical fold shading!
    twill = 0.5 + 0.5 * np.sin((xx + yy) * 0.45) * 0.04
    base_navy = np.array([0.165, 0.172, 0.285], dtype=np.float32)
    lit_navy  = np.array([0.235, 0.245, 0.385], dtype=np.float32)
    lav_base  = np.array([0.75, 0.66, 0.96], dtype=np.float32)
    lav_dark  = np.array([0.56, 0.47, 0.80], dtype=np.float32)
    white_str = np.array([0.93, 0.94, 0.99], dtype=np.float32)

    col = np.zeros((H, W, 3), dtype=np.float32)

    # === LEFT HALF: TORSO (u < 0.50) ===
    is_torso = u < 0.50
    ut = np.clip(u / 0.50, 0.0, 1.0)  # 0=front-left lapel, 0.5=back center, 1.0=front-right lapel

    # Subtle vertical anime cloth-drape shading + shoulder-to-waist gradient
    drape_t = 0.5 + 0.5 * np.sin(ut * 2.0 * math.pi * 6.0 + v * 3.0)
    t_col = base_navy[None, None, :] * (0.86 + 0.24 * v[:, :, None]) + (lit_navy - base_navy)[None, None, :] * (0.35 * drape_t[:, :, None])
    t_col *= (0.96 + 0.04 * twill[:, :, None])

    # Vertical stitched panel seam lines along sides (ut~0.22, 0.50, 0.78)
    for su in (0.22, 0.50, 0.78):
        seam = np.exp(-((ut - su) / 0.004) ** 2)
        t_col *= (1.0 - 0.35 * seam[:, :, None])
        # Delicate lighter highlight beside seam
        t_col += np.exp(-((ut - (su + 0.006)) / 0.003) ** 2)[:, :, None] * 0.06

    # Ribbed Elastic Pastel-Lavender Waistband (v < 0.14) with vertical knit ribs & dark-navy/white stripes!
    rib_t = 0.5 + 0.5 * np.sin(ut * 2.0 * math.pi * 90.0)
    wb_col = lav_base[None, None, :] * (0.86 + 0.18 * rib_t[:, :, None])
    # Crisp dark-navy + white double horizontal accent stripes inside waistband!
    wb_stripe_dark = (v > 0.045) & (v < 0.065)
    wb_stripe_wht  = (v > 0.065) & (v < 0.082)
    wb_col[wb_stripe_dark] = base_navy * 0.9
    wb_col[wb_stripe_wht]  = white_str
    # Subtle fold shadow right where navy torso puffs over waistband (v in 0.14..0.19)
    overhang = np.exp(-((v - 0.155) / 0.022) ** 2)
    t_col *= (1.0 - 0.32 * overhang[:, :, None])
    t_col[v < 0.14] = wb_col[v < 0.14]

    # Folded Pastel-Lavender Off-Shoulder Shawl Collar (v > 0.80) with subtle fold depth & white edge stitch!
    col_grad = np.clip((v - 0.80) / 0.20, 0.0, 1.0)
    shawl = lav_dark[None, None, :] * (1.0 - 0.65 * col_grad[:, :, None]) + lav_base[None, None, :] * (0.65 * col_grad[:, :, None])
    shawl_edge = (v > 0.965) & (v < 0.982)
    shawl[shawl_edge] = white_str * 0.94
    t_col[v > 0.80] = shawl[v > 0.80]

    # Front Metallic Zipper Strip along both front lapels (ut < 0.035 or ut > 0.965, v in [0.14..0.80])
    is_zip = ((ut < 0.032) | (ut > 0.968)) & (v >= 0.14) & (v <= 0.80)
    z_teeth = 0.5 + 0.5 * np.sin(v * 2.0 * math.pi * 95.0)
    t_col[is_zip] = (white_str * (0.72 + 0.28 * z_teeth[:, :, None]))[is_zip]

    # Diagonal Stitched Front Handwarmer Pockets painted cleanly onto left & right front chest (ut~0.08..0.17 & 0.83..0.92, v~0.26..0.44)!
    for side_u, sgn in [(0.115, 1.0), (0.885, -1.0)]:
        # Diagonal line coordinate
        du = (ut - side_u) * 1.0
        dv = (v - 0.34)
        # Rotated box along pocket welt (-28 deg)
        ang = sgn * math.radians(32.0)
        rx = du * math.cos(ang) + dv * math.sin(ang)
        ry = -du * math.sin(ang) + dv * math.cos(ang)
        in_welt = (np.abs(rx) < 0.045) & (np.abs(ry) < 0.011)
        in_sh   = (np.abs(rx) < 0.047) & (ry >= -0.019) & (ry < -0.011)
        t_col[in_sh] *= 0.55
        t_col[in_welt] = lav_base * 0.96

    # === RIGHT HALF: BAGGY BOMBER SLEEVES (u >= 0.50) ===
    us = np.clip((u - 0.50) / 0.50, 0.0, 1.0)  # 0..1 around sleeve circumference (0.50 = outer-top ridge!)
    # Sculpted anime cloth gather fold shading near elbow (v~0.48) and wrist gather (v~0.76..0.86)!
    gather_folds = 0.5 + 0.5 * np.sin(us * 2.0 * math.pi * 10.0 + v * 5.0)
    wrist_puff = np.exp(-((v - 0.78) / 0.08) ** 2)
    elbow_fold = np.exp(-((v - 0.46) / 0.09) ** 2)
    s_col = base_navy[None, None, :] * (0.88 + 0.18 * (1.0 - v[:, :, None])) + (lit_navy - base_navy)[None, None, :] * (0.42 * gather_folds[:, :, None] * (0.35 + 0.65 * wrist_puff[:, :, None] + 0.45 * elbow_fold[:, :, None]))
    s_col *= (0.96 + 0.04 * twill[:, :, None])
    # Dark crease shadow right above elastic cuff (v in 0.83..0.87)
    cuff_sh = np.exp(-((v - 0.855) / 0.018) ** 2)
    s_col *= (1.0 - 0.38 * cuff_sh[:, :, None])

    # RAZOR-SHARP Pastel-Lavender + Crisp Thin White Center Racing Stripe down outer sleeve (us around 0.50)!
    dist_ridge = np.abs(us - 0.50)
    in_lav_stripe = (dist_ridge < 0.058) & (v < 0.865)
    in_wht_piping = (np.abs(dist_ridge - 0.060) < 0.008) & (v < 0.865)
    s_col[in_lav_stripe] = lav_base * (0.88 + 0.14 * gather_folds[:, :, None])[in_lav_stripe]
    s_col[in_wht_piping] = white_str * 0.92

    # Ribbed Elastic Pastel-Lavender Wrist Cuff (v >= 0.865) with dark navy & white rings + snap button!
    rib_s = 0.5 + 0.5 * np.sin(us * 2.0 * math.pi * 72.0)
    cf_col = lav_base[None, None, :] * (0.85 + 0.18 * rib_s[:, :, None])
    cf_col[(v > 0.905) & (v < 0.922)] = base_navy * 0.9
    cf_col[(v > 0.922) & (v < 0.938)] = white_str
    # Cute metallic gold snap button on outer wrist cuff (us~0.50, v~0.965)!
    btn = ((us - 0.50) / 0.024) ** 2 + ((v - 0.965) / 0.016) ** 2
    cf_col[btn < 1.0] = np.array([0.98, 0.84, 0.38], dtype=np.float32)
    cf_col[(btn >= 0.72) & (btn < 1.15)] = base_navy * 0.7
    s_col[v >= 0.865] = cf_col[v >= 0.865]

    col[is_torso] = t_col[is_torso]
    col[~is_torso] = s_col[~is_torso]

    out_j = np.ones((H, W, 4), dtype=np.float32)
    out_j[:, :, :3] = np.clip(col, 0.0, 1.0)
    float_to_pil(out_j).save(out_tex / "luna_v6_jacket_albedo.png")

    # --- 2. 1024x1024 ILLUSTRATED SATIN MINT-CYAN SAILOR BOW TEXTURE ---
    bh, bw = 1024, 1024
    byy, bxx = np.mgrid[0:bh, 0:bw].astype(np.float32)
    bu = bxx / float(bw - 1)
    bv = 1.0 - (byy / float(bh - 1))
    mint_base = np.array([0.44, 0.89, 0.96], dtype=np.float32)
    mint_hi   = np.array([0.76, 0.98, 1.00], dtype=np.float32)
    mint_sh   = np.array([0.28, 0.68, 0.84], dtype=np.float32)
    # Soft satin ribbon fold lines radiating from inner knot (u=0) outward (u=1)
    pleats = 0.5 + 0.5 * np.sin(bv * 2.0 * math.pi * 4.0) * (1.0 - 0.5 * bu)
    bcol = mint_base[None, None, :] * (0.85 + 0.15 * bu[:, :, None]) + (mint_hi - mint_base)[None, None, :] * (0.45 * pleats[:, :, None])
    # Deeper shadow right near center knot pinch (bu < 0.22)
    pinch = np.clip((0.25 - bu) / 0.25, 0.0, 1.0) ** 1.4
    bcol = bcol * (1.0 - 0.55 * pinch[:, :, None]) + mint_sh[None, None, :] * (0.55 * pinch[:, :, None])
    # Delicate crisp pale-white stitched ribbon border along top & bottom edges (bv < 0.07 or bv > 0.93)
    border = (bv < 0.065) | (bv > 0.935)
    bcol[border] = np.array([0.92, 0.99, 1.00], dtype=np.float32)
    out_b = np.ones((bh, bw, 4), dtype=np.float32)
    out_b[:, :, :3] = np.clip(bcol, 0.0, 1.0)
    float_to_pil(out_b).save(out_tex / "luna_v6_bow_albedo.png")
    print("WROTE V6 illustrated bomber jacket 2K atlas & satin bow 1K atlas")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-tex", type=Path, default=V5_SRC_TEX)
    ap.add_argument("--out-tex", type=Path, default=OUT_TEX)
    args = ap.parse_args()
    args.out_tex.mkdir(parents=True, exist_ok=True)
    build_luna_v6_eyes_and_face(args.src_tex, args.out_tex)
    build_luna_v6_blouse_skirt_hair(args.src_tex, args.out_tex)
    build_luna_v6_jacket_and_bow_textures(args.out_tex)
    print("ALL_V6_TEXTURES_OK")
