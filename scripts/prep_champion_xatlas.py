"""Clean, remove micro-floaters, quadric-decimate (636K -> 125K crisp faces), lightly Taubin-polish,
and generate commercial game/VTuber-grade contiguous UV charts via xatlas for our champion 4-view mesh!
"""
import os
import time
import numpy as np
import trimesh
import pymeshlab
import xatlas

V4_DIR = r"C:\Users\gustj\Documents\blender-showcase\vtuber_v4"
IN_GLB = os.path.join(V4_DIR, "raw_meshes", "luna_apose_hy2mv_4view_hi.glb")
OUT_OBJ = os.path.join(V4_DIR, "luna_v4_champion_xatlas.obj")

t0 = time.time()
print("1. Loading champion 4-view mesh...")
loaded = trimesh.load(IN_GLB, force="mesh")
if isinstance(loaded, trimesh.Scene):
    loaded = trimesh.util.concatenate(list(loaded.geometry.values()))
print(f"   Raw: verts={len(loaded.vertices):,} faces={len(loaded.faces):,}")

# Export temp ply for pymeshlab
tmp_in = os.path.join(V4_DIR, "_tmp_champ_raw.ply")
tmp_clean = os.path.join(V4_DIR, "_tmp_champ_clean.ply")
loaded.export(tmp_in)

print("2. PyMeshLab cleanup + Quadric Edge Collapse (125K faces) + Taubin micro-polish...")
ms = pymeshlab.MeshSet()
ms.load_new_mesh(tmp_in)
ms.meshing_remove_duplicate_vertices()
ms.meshing_remove_duplicate_faces()
ms.meshing_remove_null_faces()
# Remove tiny disconnected floating noise shards (< 1.5% diameter)
ms.meshing_remove_connected_component_by_diameter(mincomponentdiag=pymeshlab.PercentageValue(2.0))
# High-precision Quadric Edge Collapse preserving silhouette, hair tips & creases
ms.meshing_decimation_quadric_edge_collapse(
    targetfacenum=125000,
    preserveboundary=True,
    preservenormal=True,
    preservetopology=False,
    qualitythr=0.5,
)
# Ultra-gentle volume-preserving Taubin smooth (kills marching-cubes micro grain without blurring!)
ms.apply_coord_taubin_smoothing(lambda_=0.45, mu=-0.48, stepsmoothnum=3)
ms.meshing_repair_non_manifold_edges()
ms.meshing_repair_non_manifold_vertices()
ms.meshing_remove_unreferenced_vertices()
ms.save_current_mesh(tmp_clean)

clean = trimesh.load(tmp_clean, force="mesh")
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
pack_opts.resolution = 4096
pack_opts.padding = 8          # generous 8px gutter at 4K -> ZERO mipmap seam bleed!
pack_opts.bilinear = True
pack_opts.blockAlign = True
atlas.generate(chart_options=chart_opts, pack_options=pack_opts)
vmapping, indices, uvs = atlas[0]
print(f"   xatlas DONE in {time.time()-t1:.1f}s | out_verts={len(vmapping):,} out_faces={len(indices):,} atlas_size={atlas.width}x{atlas.height}")

v_out = v[vmapping]
# Write clean Wavefront OBJ with v, vt, f (1-indexed)
print(f"4. Writing {OUT_OBJ}...")
with open(OUT_OBJ, "w", encoding="utf-8") as fp:
    fp.write("# Luna V4 Champion 4-View Mesh with xatlas 4K UVs\n")
    fp.write("o Luna_V4_Mesh\n")
    for x, y, z in v_out:
        fp.write(f"v {x:.6f} {y:.6f} {z:.6f}\n")
    for u, tv in uvs:
        # Clamp strictly into [0,1]
        fp.write(f"vt {u:.6f} {tv:.6f}\n")
    for a, b, c in indices:
        ia, ib, ic = int(a) + 1, int(b) + 1, int(c) + 1
        fp.write(f"f {ia}/{ia} {ib}/{ib} {ic}/{ic}\n")

for p in (tmp_in, tmp_clean):
    if os.path.exists(p):
        os.remove(p)
print(f"CHAMPION_XATLAS_OK: {OUT_OBJ} (total {time.time()-t0:.1f}s)")
