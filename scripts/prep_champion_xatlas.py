"""Clean neural 3D mesh, remove micro-floaters, quadric-decimate to ~125K crisp faces,
apply volume-preserving Taubin micro-polish, repair non-manifold edges/verts, and generate
game/VTuber-grade contiguous 4K UV charts via xatlas!

Usage:
  python scripts/prep_champion_xatlas.py \
      --in-mesh work/raw_meshes/champion_hy2mv_4view_hi.glb \
      --out-obj work/champion_xatlas.obj
"""
import os
import time
import argparse
from pathlib import Path
import numpy as np
import trimesh
import pymeshlab
import xatlas

REPO_ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-mesh", type=Path, default=REPO_ROOT / "work" / "raw_meshes" / "champion_hy2mv_4view_hi.glb")
    ap.add_argument("--out-obj", type=Path, default=REPO_ROOT / "work" / "champion_xatlas.obj")
    ap.add_argument("--target-faces", type=int, default=125000)
    ap.add_argument("--uv-res", type=int, default=4096)
    ap.add_argument("--uv-pad", type=int, default=8)
    args = ap.parse_args()

    args.out_obj.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print(f"1. Loading mesh: {args.in_mesh}")
    loaded = trimesh.load(str(args.in_mesh), force="mesh")
    if isinstance(loaded, trimesh.Scene):
        loaded = trimesh.util.concatenate(list(loaded.geometry.values()))
    print(f"   Raw: verts={len(loaded.vertices):,} faces={len(loaded.faces):,}")

    tmp_in = args.out_obj.parent / "_tmp_champ_raw.ply"
    tmp_clean = args.out_obj.parent / "_tmp_champ_clean.ply"
    loaded.export(str(tmp_in))

    print(f"2. PyMeshLab cleanup + Quadric Edge Collapse ({args.target_faces:,} faces) + Taubin micro-polish...")
    ms = pymeshlab.MeshSet()
    ms.load_new_mesh(str(tmp_in))
    ms.meshing_remove_duplicate_vertices()
    ms.meshing_remove_duplicate_faces()
    ms.meshing_remove_null_faces()
    ms.meshing_remove_connected_component_by_diameter(mincomponentdiag=pymeshlab.PercentageValue(2.0))
    ms.meshing_decimation_quadric_edge_collapse(
        targetfacenum=args.target_faces,
        preserveboundary=True,
        preservenormal=True,
        preservetopology=False,
        qualitythr=0.5,
    )
    ms.apply_coord_taubin_smoothing(lambda_=0.45, mu=-0.48, stepsmoothnum=3)
    ms.meshing_repair_non_manifold_edges()
    ms.meshing_repair_non_manifold_vertices()
    ms.meshing_remove_unreferenced_vertices()
    ms.save_current_mesh(str(tmp_clean))

    clean = trimesh.load(str(tmp_clean), force="mesh")
    v = np.asarray(clean.vertices, dtype=np.float32)
    f = np.asarray(clean.faces, dtype=np.uint32)
    print(f"   Cleaned: verts={len(v):,} faces={len(f):,} ({time.time()-t0:.1f}s)")

    print("3. Running xatlas contiguous chart UV parameterization...")
    t1 = time.time()
    atlas = xatlas.Atlas()
    atlas.add_mesh(v, f)
    chart_opts = xatlas.ChartOptions()
    chart_opts.max_iterations = 2
    pack_opts = xatlas.PackOptions()
    pack_opts.resolution = args.uv_res
    pack_opts.padding = args.uv_pad
    pack_opts.bilinear = True
    pack_opts.blockAlign = True
    atlas.generate(chart_options=chart_opts, pack_options=pack_opts)
    vmapping, indices, uvs = atlas[0]
    # Normalize to [0, 1] safely in case an xatlas version emits pixel coordinates
    if uvs.max() > 1.5:
        uvs = uvs / np.array([max(1, atlas.width), max(1, atlas.height)], dtype=np.float32)
    print(f"   xatlas DONE in {time.time()-t1:.1f}s | out_verts={len(vmapping):,} out_faces={len(indices):,}")

    v_out = v[vmapping]
    print(f"4. Writing {args.out_obj}...")
    with open(args.out_obj, "w", encoding="utf-8") as fp:
        fp.write("# Champion Mesh with xatlas 4K UVs\n")
        fp.write("o Luna_V4_Mesh\n")
        for x, y, z in v_out:
            fp.write(f"v {x:.6f} {y:.6f} {z:.6f}\n")
        for u, tv in uvs:
            fp.write(f"vt {u:.6f} {tv:.6f}\n")
        for a, b, c in indices:
            ia, ib, ic = int(a) + 1, int(b) + 1, int(c) + 1
            fp.write(f"f {ia}/{ia} {ib}/{ib} {ic}/{ic}\n")

    for p in (tmp_in, tmp_clean):
        if p.exists():
            p.unlink()
    print(f"CHAMPION_XATLAS_OK: {args.out_obj} (total {time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
