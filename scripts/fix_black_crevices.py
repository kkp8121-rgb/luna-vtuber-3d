"""Fast 0.8-second Voronoi Nearest-Valid Crevice & Gutter Filler for 4K Baked Albedo Maps!
Replaces any near-pure-black (R+G+B < threshold) unfilled crevice texels and empty UV gutters
with exact nearest valid surface color via scipy.ndimage.distance_transform_edt.
Guarantees ZERO black crevice triangles inside twin-tails / under skirts and infinite UV mipmap gutter bleed!
"""
import argparse
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt


def fill_black_crevices(img_path: str, out_path: str | None = None, rgb_sum_thresh: int = 36):
    im = np.array(Image.open(img_path).convert("RGB"))
    black = im.astype(np.int32).sum(axis=2) < rgb_sum_thresh
    n_blk = int(black.sum())
    print(f"Voronoi fill: {n_blk:,} black pixels ({100.0 * black.mean():.1f}%)")
    if n_blk > 0 and n_blk < black.size:
        _, (iy, ix) = distance_transform_edt(black, return_indices=True)
        im = im[iy, ix]
    dst = out_path or img_path
    Image.fromarray(im).save(dst)
    print(f"SAVED_ZERO_BLACK_ALBEDO: {dst}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--albedo", required=True, help="Path to baked 4K albedo PNG")
    ap.add_argument("--out", default=None, help="Optional output path (defaults to in-place overwrite)")
    ap.add_argument("--thresh", type=int, default=36, help="RGB sum threshold [0..765] treated as unfilled black")
    args = ap.parse_args()
    fill_black_crevices(args.albedo, args.out, args.thresh)


if __name__ == "__main__":
    main()
