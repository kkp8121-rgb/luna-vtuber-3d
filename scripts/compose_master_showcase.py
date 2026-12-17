"""Compose Final Commercial Master Showcase Sheet (00_luna_v4_master_showcase.png):
- Top Row: 2D Concept Reference | V4 Hero Front 3/4 | V4 Tight Face Close-Up | V4 Upper Broadcast + Poko
- Bottom Row: V4 Front Straight | V4 Side Profile | V4 Rear Turnaround | V4 Raw 3D Clay Sculpt
Plus a separate V1 -> V2 -> V3 -> V4 Evolution Sheet (00_luna_evolution_v1_to_v4.png)!
"""
import os
from PIL import Image, ImageDraw, ImageFont

BASE = r"C:\Users\gustj\Documents\blender-showcase"
V4 = os.path.join(BASE, "vtuber_v4")
REND = os.path.join(V4, "final_renders")
CONCEPT = os.path.join(BASE, "vtuber", "00_luna_concept_sheet.jpg")


def get_font(size):
    for p in (
        r"C:\Windows\Fonts\malgunbd.ttf",
        r"C:\Windows\Fonts\segoeuib.ttf",
        r"C:\Windows\Fonts\arialbd.ttf",
    ):
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def fit_square(path, size, bg=(22, 26, 40)):
    im = Image.open(path).convert("RGB")
    w, h = im.size
    sc = min(size / w, size / h)
    nw, nh = int(round(w * sc)), int(round(h * sc))
    im = im.resize((nw, nh), Image.LANCZOS)
    out = Image.new("RGB", (size, size), bg)
    out.paste(im, ((size - nw) // 2, (size - nh) // 2))
    return out


def build_master_sheet():
    tile = 760
    pad = 18
    hdr = 96
    lbl_h = 38
    cols, rows = 4, 2
    W = cols * tile + (cols + 1) * pad
    H = hdr + rows * (tile + lbl_h) + (rows + 1) * pad

    canvas = Image.new("RGB", (W, H), (16, 20, 32))
    draw = ImageDraw.Draw(canvas)
    f_title = get_font(36)
    f_sub = get_font(20)
    f_lbl = get_font(20)

    draw.text((pad, 16), "LUNA (루나) — 3D VTUBER SHOWCASE V4 (STUDIO HYBRID PIPELINE)", fill=(238, 245, 255), font=f_title)
    draw.text((pad, 58), "4-View Hunyuan3D-2mv (RTX 5060 Ti)  +  xatlas 4K UV  +  7-View 1:1 Overpaint  +  Cycles OptiX 4K Bake  +  Blender 5.3 Studio NPR", fill=(115, 224, 248), font=f_sub)

    panels = [
        ("2D CONCEPT REFERENCE",         CONCEPT),
        ("V4 HERO FRONT 3/4 (+ POKO)",   os.path.join(REND, "01_hero_front_34.png")),
        ("V4 FACE CLOSE-UP (4K EYES)",   os.path.join(REND, "02_face_closeup.png")),
        ("V4 UPPER BROADCAST",           os.path.join(REND, "03_upper_broadcast.png")),
        ("V4 FRONT STRAIGHT",            os.path.join(REND, "04_front_straight.png")),
        ("V4 SIDE PROFILE",              os.path.join(REND, "05_side_profile.png")),
        ("V4 REAR TURNAROUND",           os.path.join(REND, "06_rear_turnaround.png")),
        ("V4 RAW 3D CLAY SCULPT (125K)", os.path.join(REND, "07_clay_sculpt_beauty.png")),
    ]

    for idx, (label, path) in enumerate(panels):
        r = idx // cols
        c = idx % cols
        x0 = pad + c * (tile + pad)
        y0 = hdr + pad + r * (tile + lbl_h + pad)
        im = fit_square(path, tile, bg=(242, 244, 248) if idx == 0 else (22, 26, 40))
        canvas.paste(im, (x0, y0))
        # Subtle cyan-slate border
        draw.rectangle([x0 - 1, y0 - 1, x0 + tile, y0 + tile], outline=(76, 130, 168), width=2)
        draw.rectangle([x0, y0 + tile, x0 + tile, y0 + tile + lbl_h], fill=(24, 30, 48))
        draw.text((x0 + 14, y0 + tile + 7), label, fill=(225, 242, 255), font=f_lbl)

    out_p = os.path.join(V4, "00_luna_v4_master_showcase.png")
    canvas.save(out_p, optimize=True)
    print("MASTER_SHOWCASE_SAVED:", out_p)


def find_first(paths):
    for p in paths:
        if os.path.exists(p):
            return p
    return None


def build_evolution_sheet():
    import glob
    def first_hero(folder):
        for pat in ("*hero*.png", "01_*.png", "*front*.png"):
            hits = sorted(glob.glob(os.path.join(folder, pat)))
            if hits:
                return hits[0]
        return None

    v1 = first_hero(os.path.join(BASE, "vtuber", "renders"))
    v2 = first_hero(os.path.join(BASE, "vtuber_v2", "renders_v2"))
    v3 = first_hero(os.path.join(BASE, "vtuber_v3", "renders_v3"))
    v4 = os.path.join(REND, "01_hero_front_34.png")
    items = [("2D CONCEPT", CONCEPT)]
    if v1: items.append(("V1 (Pure bpy)", v1))
    if v2: items.append(("V2 (Harness Sculpt)", v2))
    if v3: items.append(("V3 (bmesh + LineArt)", v3))
    items.append(("V4 (Hybrid AI+4K OptiX)", v4))

    tile = 560; pad = 16; hdr = 82; lbl_h = 36
    W = len(items) * tile + (len(items) + 1) * pad
    H = hdr + tile + lbl_h + 2 * pad
    canvas = Image.new("RGB", (W, H), (16, 20, 32))
    draw = ImageDraw.Draw(canvas)
    draw.text((pad, 18), "LUNA 3D MODELING EVOLUTION: 2D CONCEPT  ->  V1  ->  V2  ->  V3  ->  V4", fill=(238, 245, 255), font=get_font(30))
    f_lbl = get_font(20)
    for i, (lbl, p) in enumerate(items):
        x0 = pad + i * (tile + pad)
        y0 = hdr + pad
        im = fit_square(p, tile, bg=(242, 244, 248) if i == 0 else (22, 26, 40))
        canvas.paste(im, (x0, y0))
        col = (80, 232, 255) if i == len(items) - 1 else (76, 130, 168)
        draw.rectangle([x0 - 1, y0 - 1, x0 + tile, y0 + tile], outline=col, width=3 if i == len(items) - 1 else 2)
        draw.rectangle([x0, y0 + tile, x0 + tile, y0 + tile + lbl_h], fill=(24, 30, 48))
        draw.text((x0 + 12, y0 + tile + 7), lbl, fill=(130, 245, 255) if i == len(items) - 1 else (220, 230, 245), font=f_lbl)
    out_p = os.path.join(V4, "00_luna_evolution_v1_to_v4.png")
    canvas.save(out_p, optimize=True)
    print("EVOLUTION_SHEET_SAVED:", out_p)


if __name__ == "__main__":
    build_master_sheet()
    build_evolution_sheet()
