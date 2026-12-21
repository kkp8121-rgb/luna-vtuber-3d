"""Generate FULL-RESOLUTION (384^3) Isolated 3D Hero Props (Luna Boot & Cat-Ear Headphones)
locally on RTX 5060 Ti 8GB via Hunyuan3D-2mini (Pure Python, mc_algo='mc'), then clean with
PyMeshLab (18K faces) + xatlas 2K continuous UV unwrap!
"""
import argparse
import os
import sys
import time
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion, label

os.environ["HF_HUB_DISABLE_XET"] = "1"
ROOT_DIR = Path(__file__).resolve().parent
DEFAULT_HY3D = ROOT_DIR.parent / "work" / "vendor" / "Hunyuan3D-2"
DEFAULT_PROPS = ROOT_DIR / "props"


def cutout_flat_bg(src_path: Path, dst_path: Path, tol: float = 28.0):
    """Clean 4-corner flood-fill background removal for flat studio gray prop concepts."""
    im = Image.open(src_path).convert("RGB")
    arr = np.asarray(im, dtype=np.float32)
    h, w, _ = arr.shape
    # Sample 4 corners for exact background RGB
    corners = np.concatenate([
        arr[:12, :12].reshape(-1, 3), arr[:12, -12:].reshape(-1, 3),
        arr[-12:, :12].reshape(-1, 3), arr[-12:, -12:].reshape(-1, 3),
    ], axis=0)
    bg_rgb = np.median(corners, axis=0)
    dist = np.linalg.norm(arr - bg_rgb[None, None, :], axis=2)
    is_bg_cand = dist < tol
    lbl, _ = label(is_bg_cand)
    corner_lbls = {lbl[0, 0], lbl[0, w - 1], lbl[h - 1, 0], lbl[h - 1, w - 1]} - {0}
    bg_mask = np.isin(lbl, list(corner_lbls))
    fg_mask = ~bg_mask
    # Keep largest foreground component + fill internal holes (e.g. inside headband arch stays bg!)
    fg_lbl, n_c = label(fg_mask)
    if n_c > 1:
        sizes = [(fg_lbl == i).sum() for i in range(1, n_c + 1)]
        best = 1 + int(np.argmax(sizes))
        fg_mask = (fg_lbl == best)
    # 1px erosion to kill gray anti-aliased fringe
    fg_mask = binary_erosion(fg_mask, iterations=1)

    # Crop tight & center in 1024x1024 RGBA with 10% padding
    ys, xs = np.where(fg_mask)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    rgba[:, :, :3] = np.asarray(im, dtype=np.uint8)
    rgba[:, :, 3] = (fg_mask * 255).astype(np.uint8)
    crop = Image.fromarray(rgba[y0:y1, x0:x1], "RGBA")

    cw, ch = crop.size
    side = int(max(cw, ch) * 1.18)
    canvas = Image.new("RGBA", (side, side), (0, 0, 0, 0))
    canvas.paste(crop, ((side - cw) // 2, (side - ch) // 2), crop)
    canvas = canvas.resize((1024, 1024), Image.LANCZOS)
    canvas.save(dst_path)
    print(f"CUTOUT_SAVED: {dst_path.name} fg_cov={fg_mask.mean():.3f}")
    return canvas


def clean_and_xatlas_prop(in_glb: Path, out_obj: Path, target_faces: int = 20000):
    import pymeshlab
    import xatlas
    import trimesh

    ms = pymeshlab.MeshSet()
    ms.load_new_mesh(str(in_glb))
    ms.meshing_remove_duplicate_vertices()
    ms.meshing_remove_duplicate_faces()
    ms.meshing_remove_unreferenced_vertices()
    ms.meshing_remove_connected_component_by_diameter(mincomponentdiag=pymeshlab.PercentageValue(5.0))
    ms.meshing_decimation_quadric_edge_collapse(
        targetfacenum=target_faces, preserveboundary=True, preservenormal=True, qualitythr=0.6
    )
    ms.apply_coord_taubin_smoothing(lambda_=0.40, mu=-0.42, stepsmoothnum=2)
    ms.meshing_repair_non_manifold_edges()
    ms.meshing_repair_non_manifold_vertices()
    tmp_ply = out_obj.with_suffix(".clean.ply")
    ms.save_current_mesh(str(tmp_ply))

    mesh = trimesh.load(str(tmp_ply), force="mesh")
    v = np.asarray(mesh.vertices, dtype=np.float32)
    f = np.asarray(mesh.faces, dtype=np.uint32)

    atlas = xatlas.Atlas()
    atlas.add_mesh(v, f)
    co = xatlas.ChartOptions()
    po = xatlas.PackOptions()
    po.resolution = 2048
    po.padding = 8
    atlas.generate(chart_options=co, pack_options=po)
    vmapping, indices, uvs = atlas[0]
    new_v = v[vmapping]
    # Write clean OBJ with UVs
    with open(out_obj, "w", encoding="utf-8") as fp:
        for px, py, pz in new_v:
            fp.write(f"v {px:.6f} {py:.6f} {pz:.6f}\n")
        for uu, vv in uvs:
            fp.write(f"vt {uu:.6f} {1.0 - vv:.6f}\n")
        for a, b, c in indices:
            fp.write(f"f {a+1}/{a+1} {b+1}/{b+1} {c+1}/{c+1}\n")
    tmp_ply.unlink(missing_ok=True)
    print(f"XATLAS_PROP_READY: {out_obj.name} verts={len(new_v):,} faces={len(indices):,}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hy3d-dir", type=Path, default=DEFAULT_HY3D)
    ap.add_argument("--boot-concept", type=Path, required=True)
    ap.add_argument("--hp-concept", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_PROPS)
    args = ap.parse_args()

    sys.path.insert(0, str(args.hy3d_dir))
    args.out_dir.mkdir(parents=True, exist_ok=True)

    import torch
    from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline

    boot_rgba = cutout_flat_bg(args.boot_concept, args.out_dir / "luna_boot_cutout.png")
    hp_rgba   = cutout_flat_bg(args.hp_concept,   args.out_dir / "luna_headphones_cutout.png")

    t0 = time.time()
    print("Loading Hunyuan3D-2mini FP16 on CUDA (Pure Python mc_algo='mc')...", flush=True)
    pipe = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
        "tencent/Hunyuan3D-2mini",
        subfolder="hunyuan3d-dit-v2-mini",
        variant="fp16",
        use_safetensors=True,
    )
    pipe.to("cuda", dtype=torch.float16)
    print(f"Loaded in {time.time() - t0:.1f}s | VRAM={torch.cuda.memory_allocated()/1e9:.2f}GB", flush=True)

    for name, img, seed, t_faces in [
        ("luna_boot",       boot_rgba, 42, 20000),
        ("luna_headphones", hp_rgba,   42, 22000),
    ]:
        t1 = time.time()
        print(f"Generating 384^3 3D mesh for {name} ...", flush=True)
        with torch.inference_mode():
            mesh = pipe(
                image=img,
                num_inference_steps=45,
                guidance_scale=5.5,
                octree_resolution=384,
                num_chunks=8000,
                generator=torch.Generator("cuda").manual_seed(seed),
                output_type="trimesh",
                mc_algo="mc",
            )[0]
        raw_glb = args.out_dir / f"{name}_raw.glb"
        mesh.export(str(raw_glb))
        print(f"  Generated {name}_raw.glb in {time.time() - t1:.1f}s (faces={len(mesh.faces):,})", flush=True)
        torch.cuda.empty_cache()
        clean_and_xatlas_prop(raw_glb, args.out_dir / f"{name}_xatlas.obj", target_faces=t_faces)

    print(f"ALL_V6_HERO_PROPS_DONE in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
