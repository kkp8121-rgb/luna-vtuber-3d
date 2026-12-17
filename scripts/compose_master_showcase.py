"""Compose Final 8-Panel Commercial Master Showcase Sheet (2D Concept + 7 Studio 3D Renders).
Cross-platform (Windows/macOS/Linux) with clean CLI arguments!

Usage:
  python scripts/compose_master_showcase.py \
      --concept assets/references/00_luna_concept_sheet.jpg \
      --render-dir work/final_renders \
      --out-master work/00_master_showcase.png
"""
import os
import argparse
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parent.parent


def get_font(size):
    candidates = (
        r"C:\Windows\Fonts\malgunbd.ttf",
        r"C:\Windows\Fonts\segoeuib.ttf",
        "/System/Library/Fonts/AppleSDGothicNeo.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Bold.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    )
    for p in candidates:
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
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


def build_master_sheet(concept_path: Path, render_dir: Path, out_path: Path, title: str, subtitle: str):
    tile = 760; pad = 18; hdr = 96; lbl_h = 38
    cols, rows = 4, 2
    W = cols * tile + (cols + 1) * pad
    H = hdr + rows * (tile + lbl_h) + (rows + 1) * pad

    canvas = Image.new("RGB", (W, H), (16, 20, 32))
    draw = ImageDraw.Draw(canvas)
    draw.text((pad, 16), title, fill=(238, 245, 255), font=get_font(36))
    draw.text((pad, 58), subtitle, fill=(115, 224, 248), font=get_font(20))

    panels = [
        ("2D CONCEPT REFERENCE",         concept_path),
        ("HERO FRONT 3/4",               render_dir / "01_hero_front_34.png"),
        ("FACE CLOSE-UP (4K EYES)",      render_dir / "02_face_closeup.png"),
        ("UPPER BROADCAST",              render_dir / "03_upper_broadcast.png"),
        ("FRONT STRAIGHT",               render_dir / "04_front_straight.png"),
        ("SIDE PROFILE",                 render_dir / "05_side_profile.png"),
        ("REAR TURNAROUND",              render_dir / "06_rear_turnaround.png"),
        ("RAW 3D CLAY SCULPT (125K)",    render_dir / "07_clay_sculpt_beauty.png"),
    ]
    f_lbl = get_font(20)
    for idx, (label, path) in enumerate(panels):
        if not path.exists():
            print(f"[WARN] Missing panel image: {path}")
            continue
        r, c = idx // cols, idx % cols
        x0 = pad + c * (tile + pad)
        y0 = hdr + pad + r * (tile + lbl_h + pad)
        im = fit_square(path, tile, bg=(242, 244, 248) if idx == 0 else (22, 26, 40))
        canvas.paste(im, (x0, y0))
        draw.rectangle([x0 - 1, y0 - 1, x0 + tile, y0 + tile], outline=(76, 130, 168), width=2)
        draw.rectangle([x0, y0 + tile, x0 + tile, y0 + tile + lbl_h], fill=(24, 30, 48))
        draw.text((x0 + 14, y0 + tile + 7), label, fill=(225, 242, 255), font=f_lbl)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, optimize=True)
    print("MASTER_SHOWCASE_SAVED:", out_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--concept", type=Path, default=REPO_ROOT / "assets" / "references" / "00_luna_concept_sheet.jpg")
    ap.add_argument("--render-dir", type=Path, default=REPO_ROOT / "renders")
    ap.add_argument("--out-master", type=Path, default=REPO_ROOT / "work" / "00_master_showcase.png")
    ap.add_argument("--title", default="3D VTUBER SHOWCASE — STUDIO HYBRID PIPELINE")
    ap.add_argument("--subtitle", default="4-View Hunyuan3D-2mv (8GB GPU) + xatlas 4K UV + 7-View 1:1 Overpaint + Cycles OptiX 4K Bake + Blender 5.3 Studio NPR")
    args = ap.parse_args()
    build_master_sheet(args.concept, args.render_dir, args.out_master, args.title, args.subtitle)


if __name__ == "__main__":
    main()
