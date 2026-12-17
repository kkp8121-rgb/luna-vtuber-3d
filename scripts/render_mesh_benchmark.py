"""Render side-by-side Studio Clay Turnarounds (Front, 3/4, Side, Back, Face Close-Up)
for EVERY generated neural 3D mesh candidate in raw_meshes/ so we can objectively pick the sharpest sculpt!
"""
import os
import sys
import math
import glob
import bpy
import numpy as np
from mathutils import Vector

V4_DIR = r"C:\Users\gustj\Documents\blender-showcase\vtuber_v4"
MESH_DIR = os.path.join(V4_DIR, "raw_meshes")
OUT_DIR = os.path.join(V4_DIR, "benchmark_renders")
os.makedirs(OUT_DIR, exist_ok=True)


def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def import_and_normalize(path, target_height=1.60):
    """Import GLB/OBJ, join all mesh parts, normalize to upright Z=[0..target_height], facing -Y!"""
    ext = os.path.splitext(path)[1].lower()
    if ext in (".glb", ".gltf"):
        bpy.ops.import_scene.gltf(filepath=path)
    elif ext == ".obj":
        bpy.ops.wm.obj_import(filepath=path)
    meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    if not meshes:
        return None
    bpy.context.view_layer.objects.active = meshes[0]
    for m in meshes:
        m.select_set(True)
    if len(meshes) > 1:
        bpy.ops.object.join()
    obj = bpy.context.active_object
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

    # Compute world bbox
    bpy.context.view_layer.update()
    pts = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
    xs = [p.x for p in pts]; ys = [p.y for p in pts]; zs = [p.z for p in pts]
    dx, dy, dz = max(xs) - min(xs), max(ys) - min(ys), max(zs) - min(zs)
    # Ensure upright (tallest axis = Z)
    if dy > dz * 1.15:
        obj.rotation_euler = (math.radians(90), 0, 0)
        bpy.ops.object.transform_apply(rotation=True)
    elif dx > dz * 1.15:
        obj.rotation_euler = (0, math.radians(90), 0)
        bpy.ops.object.transform_apply(rotation=True)

    bpy.context.view_layer.update()
    pts = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
    xs = [p.x for p in pts]; ys = [p.y for p in pts]; zs = [p.z for p in pts]
    h = max(zs) - min(zs)
    sc = target_height / max(h, 1e-4)
    obj.scale = (sc, sc, sc)
    bpy.ops.object.transform_apply(scale=True)

    bpy.context.view_layer.update()
    pts = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
    xs = [p.x for p in pts]; ys = [p.y for p in pts]; zs = [p.z for p in pts]
    cx = 0.5 * (min(xs) + max(xs))
    cy = 0.5 * (min(ys) + max(ys))
    obj.location = Vector((-cx, -cy, -min(zs)))
    bpy.ops.object.transform_apply(location=True)

    # Smooth shading
    obj.data.polygons.foreach_set("use_smooth", [True] * len(obj.data.polygons))
    # Clay material
    mat = bpy.data.materials.new("BenchClay")
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (0.58, 0.60, 0.65, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.36
    obj.data.materials.clear()
    obj.data.materials.append(mat)
    return obj


def setup_studio():
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    scene.eevee.taa_render_samples = 24
    scene.render.image_settings.file_format = "PNG"
    scene.view_settings.view_transform = "Standard"
    w = bpy.data.worlds.new("BenchW")
    scene.world = w; w.use_nodes = True
    bg = w.node_tree.nodes.get("Background")
    bg.inputs["Color"].default_value = (0.82, 0.85, 0.90, 1.0)
    bg.inputs["Strength"].default_value = 0.55

    def sun(nm, rot, en, col=(1, 1, 1)):
        ld = bpy.data.lights.new(nm, type="SUN")
        ld.energy = en; ld.color = col; ld.angle = math.radians(5)
        lo = bpy.data.objects.new(nm, ld)
        lo.rotation_euler = tuple(math.radians(a) for a in rot)
        scene.collection.objects.link(lo)

    sun("Key", (45, 0, -32), 2.8, (1.0, 0.98, 0.96))
    sun("Fill", (32, 0, 52), 1.0, (0.84, 0.90, 1.0))
    sun("Rim", (120, 0, 155), 1.5, (0.86, 0.95, 1.0))


def render_candidate_sheet(glb_path):
    clear_scene()
    setup_studio()
    name = os.path.splitext(os.path.basename(glb_path))[0]
    obj = import_and_normalize(glb_path, target_height=1.60)
    if not obj:
        return
    print(f"BENCH_MESH {name}: verts={len(obj.data.vertices):,} polys={len(obj.data.polygons):,}")

    # Test orientation: check if Hunyuan/TripoSG faces +Y, -Y, +X, or -X by rendering 4 cardinal angles + face closeup!
    # Wait: render 5 views: -Y (Front), +X (Side1), +Y (Back), -X (Side2), and -Y 3/4 + Face Close-up!
    views = [
        ("NegY_Front", ( 0.00, -3.10, 0.84), (0.0, 0.0, 0.80), 60.0),
        ("Left34",     (-1.45, -2.75, 0.90), (0.0, 0.0, 0.80), 60.0),
        ("PosX_Side",  ( 3.10,  0.00, 0.84), (0.0, 0.0, 0.80), 60.0),
        ("PosY_Back",  ( 0.00,  3.10, 0.84), (0.0, 0.0, 0.80), 60.0),
        ("Face_NegY",  ( 0.00, -1.05, 1.38), (0.0, 0.0, 1.36), 85.0),
    ]
    res = 480
    scene = bpy.context.scene
    scene.render.resolution_x = res
    scene.render.resolution_y = res
    arrs = []
    for vn, loc, tgt, lens in views:
        cd = bpy.data.cameras.new(vn); cd.lens = lens
        co = bpy.data.objects.new(vn, cd)
        co.location = Vector(loc)
        co.rotation_euler = (Vector(tgt) - co.location).to_track_quat("-Z", "Y").to_euler()
        scene.collection.objects.link(co)
        scene.camera = co
        p = os.path.join(OUT_DIR, f"_tmp_{name}_{vn}.png")
        scene.render.filepath = p
        bpy.ops.render.render(write_still=True)
        img = bpy.data.images.load(p, check_existing=False)
        img.colorspace_settings.name = "sRGB"
        a = np.empty(res * res * 4, dtype=np.float32)
        img.pixels.foreach_get(a)
        bpy.data.images.remove(img)
        arrs.append(a.reshape((res, res, 4)))
        bpy.data.objects.remove(co, do_unlink=True)

    pad = 8
    W = len(arrs) * res + (len(arrs) + 1) * pad
    H = res + 2 * pad
    canvas = np.ones((H, W, 4), dtype=np.float32)
    canvas[:, :, :3] = np.array([0.10, 0.12, 0.17], dtype=np.float32)
    for i, a in enumerate(arrs):
        x0 = pad + i * (res + pad)
        canvas[pad : pad + res, x0 : x0 + res, :] = a
    out_p = os.path.join(OUT_DIR, f"bench_{name}.png")
    oi = bpy.data.images.new(f"S_{name}", width=W, height=H, alpha=False)
    oi.pixels.foreach_set(canvas.ravel())
    oi.filepath_raw = out_p
    oi.file_format = "PNG"
    oi.save()
    bpy.data.images.remove(oi)
    print(f"BENCH_SHEET_OK: {out_p}")


def main():
    files = sorted(glob.glob(os.path.join(MESH_DIR, "*.glb")))
    for f in files:
        render_candidate_sheet(f)
    print("ALL_BENCH_RENDERED")


if __name__ == "__main__":
    main()
