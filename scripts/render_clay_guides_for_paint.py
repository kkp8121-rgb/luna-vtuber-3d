"""Clean, orient, normalize, UV-unwrap (via xatlas or Smart UV), and render exact 6-view orthographic
Clay Guides + tight Face Close-up Guide (with exact camera projection metadata JSON) so Nano Banana 2
can paint 1:1 geometry-aligned anime color views for 4K visibility-weighted projection baking!
"""
import os
import sys
import json
import math
import argparse
from pathlib import Path
import bpy
import bmesh
from mathutils import Vector

REPO_ROOT = Path(__file__).resolve().parent.parent


def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def load_clean_mesh(glb_path, rot_z_deg=0.0, target_h=1.60, target_faces=120000):
    ext = os.path.splitext(glb_path)[1].lower()
    if ext in (".glb", ".gltf"):
        bpy.ops.import_scene.gltf(filepath=glb_path)
    elif ext == ".obj":
        bpy.ops.wm.obj_import(filepath=glb_path)
    meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    bpy.context.view_layer.objects.active = meshes[0]
    for m in meshes:
        m.select_set(True)
    if len(meshes) > 1:
        bpy.ops.object.join()
    obj = bpy.context.active_object
    obj.name = "Luna_V4_Mesh"
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

    # Ensure upright (tallest axis = Z)
    bpy.context.view_layer.update()
    pts = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
    xs = [p.x for p in pts]; ys = [p.y for p in pts]; zs = [p.z for p in pts]
    dx, dy, dz = max(xs) - min(xs), max(ys) - min(ys), max(zs) - min(zs)
    if dy > dz * 1.15:
        obj.rotation_euler = (math.radians(90), 0, 0)
        bpy.ops.object.transform_apply(rotation=True)
    elif dx > dz * 1.15:
        obj.rotation_euler = (0, math.radians(90), 0)
        bpy.ops.object.transform_apply(rotation=True)

    # Apply requested Z-facing alignment so front faces -Y!
    if abs(rot_z_deg) > 1e-3:
        obj.rotation_euler = (0, 0, math.radians(rot_z_deg))
        bpy.ops.object.transform_apply(rotation=True)

    # Normalize exact height to target_h (feet flush on Z=0.000, centered X/Y=0)
    bpy.context.view_layer.update()
    pts = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
    xs = [p.x for p in pts]; ys = [p.y for p in pts]; zs = [p.z for p in pts]
    sc = target_h / max(max(zs) - min(zs), 1e-4)
    obj.scale = (sc, sc, sc)
    bpy.ops.object.transform_apply(scale=True)

    bpy.context.view_layer.update()
    pts = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
    xs = [p.x for p in pts]; ys = [p.y for p in pts]; zs = [p.z for p in pts]
    obj.location = Vector((-0.5 * (min(xs) + max(xs)), -0.5 * (min(ys) + max(ys)), -min(zs)))
    bpy.ops.object.transform_apply(location=True)

    has_existing_uv = (len(obj.data.uv_layers) > 0) and (len(obj.data.uv_layers.active.data) > 0)
    if not has_existing_uv:
        # Clean floating disconnected micro-shards & subtle noise polish
        bm = bmesh.new()
        bm.from_mesh(obj.data)
        bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=0.0003)
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        bm.to_mesh(obj.data)
        bm.free()

        n_polys = len(obj.data.polygons)
        if n_polys > int(target_faces * 1.4):
            dec = obj.modifiers.new("CleanDec", "DECIMATE")
            dec.ratio = float(target_faces) / float(n_polys)
            bpy.ops.object.modifier_apply(modifier=dec.name)

        sm = obj.modifiers.new("MicroPolish", "CORRECTIVE_SMOOTH")
        sm.factor = 0.45
        sm.iterations = 4
        sm.smooth_type = "LENGTH_WEIGHTED"
        bpy.ops.object.modifier_apply(modifier=sm.name)

        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.uv.smart_project(angle_limit=math.radians(58.0), island_margin=0.004, scale_to_bounds=True)
        bpy.ops.object.mode_set(mode="OBJECT")
    else:
        print("PRESERVING_EXISTING_XATLAS_UVS!")

    obj.data.polygons.foreach_set("use_smooth", [True] * len(obj.data.polygons))

    print(f"CLEAN_MESH_READY: verts={len(obj.data.vertices):,} polys={len(obj.data.polygons):,}")
    return obj


def render_guides(obj, out_dir, res=1024):
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    scene.eevee.taa_render_samples = 32
    scene.render.resolution_x = res
    scene.render.resolution_y = res
    scene.render.image_settings.file_format = "PNG"
    scene.view_settings.view_transform = "Standard"

    # High-contrast clean clay material so Nano Banana 2 sees EVERY hair lock, fold, bow, buckle & face contour!
    mat = bpy.data.materials.new("GuideClay")
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (0.76, 0.77, 0.80, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.48
    # Multiply fast AO into Base Color so creases/folds read unmistakably in the guide!
    ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao.samples = 4
    ao.inputs["Distance"].default_value = 0.08
    mx = nt.nodes.new("ShaderNodeMix")
    mx.data_type = "RGBA"
    mx.blend_type = "MULTIPLY"
    mx.inputs["Factor"].default_value = 0.65
    mx.inputs["A"].default_value = (0.78, 0.79, 0.82, 1.0)
    nt.links.new(ao.outputs["Color"], mx.inputs["B"])
    nt.links.new(mx.outputs["Result"], bsdf.inputs["Base Color"])
    obj.data.materials.clear()
    obj.data.materials.append(mat)

    w = bpy.data.worlds.new("GuideWorld")
    scene.world = w; w.use_nodes = True
    bg = w.node_tree.nodes.get("Background")
    bg.inputs["Color"].default_value = (0.86, 0.88, 0.90, 1.0)
    bg.inputs["Strength"].default_value = 0.55

    def add_sun(nm, rot, en):
        ld = bpy.data.lights.new(nm, type="SUN")
        ld.energy = en; ld.angle = math.radians(6.0)
        lo = bpy.data.objects.new(nm, ld)
        lo.rotation_euler = tuple(math.radians(a) for a in rot)
        scene.collection.objects.link(lo)

    add_sun("KeyFront", (42, 0, -28), 2.3)
    add_sun("FillFront", (32, 0, 52), 1.0)
    add_sun("KeyBack", (42, 0, 152), 2.1)
    add_sun("FillBack", (32, 0, -128), 0.95)

    # Exact orthographic camera definitions (saved to JSON so bake_4k_multiview.py uses IDENTICAL projection!)
    # Full-body ortho_scale = 1.76m centered at Z = 0.80m (covers Z=-0.08..+1.68 with generous framing!)
    # Plus tight Face ortho_scale = 0.34m centered at head/face (Z=1.37m) for razor-sharp 2K eyes & expression!
    # Auto-detect exact head center (top 22% of mesh height) so Face close-up frames eyes + bangs + hairpin cleanly!
    verts_w = [obj.matrix_world @ v.co for v in obj.data.vertices]
    z_max = max(v.z for v in verts_w)
    head_vs = [v for v in verts_w if v.z > z_max - 0.30 and v.z < z_max - 0.06]
    face_x = sum(v.x for v in head_vs) / max(1, len(head_vs))
    face_z = z_max - 0.195

    R = 3.2
    cams = [
        {"name": "front",     "loc": [0.0, -R, 0.80],                         "look": [0.0, 0.0, 0.80], "ortho_scale": 1.76, "weight": 1.4, "face_zone": False},
        {"name": "back",      "loc": [0.0,  R, 0.80],                         "look": [0.0, 0.0, 0.80], "ortho_scale": 1.76, "weight": 1.3, "face_zone": False},
        {"name": "left",      "loc": [-R,  0.0, 0.80],                        "look": [0.0, 0.0, 0.80], "ortho_scale": 1.76, "weight": 1.0, "face_zone": False},
        {"name": "right",     "loc": [ R,  0.0, 0.80],                        "look": [0.0, 0.0, 0.80], "ortho_scale": 1.76, "weight": 1.0, "face_zone": False},
        {"name": "front_l45", "loc": [-R * 0.7071, -R * 0.7071, 0.80],        "look": [0.0, 0.0, 0.80], "ortho_scale": 1.76, "weight": 1.1, "face_zone": False},
        {"name": "front_r45", "loc": [ R * 0.7071, -R * 0.7071, 0.80],        "look": [0.0, 0.0, 0.80], "ortho_scale": 1.76, "weight": 1.1, "face_zone": False},
        {"name": "face",      "loc": [face_x, -R, face_z],                    "look": [face_x, 0.0, face_z], "ortho_scale": 0.36, "weight": 3.8, "face_zone": True},
    ]

    meta = {"res": res, "cameras": []}
    for c in cams:
        cd = bpy.data.cameras.new(f"Cam_{c['name']}")
        cd.type = "ORTHO"
        cd.ortho_scale = c["ortho_scale"]
        co = bpy.data.objects.new(f"Cam_{c['name']}", cd)
        co.location = Vector(c["loc"])
        quat = (Vector(c["look"]) - co.location).to_track_quat("-Z", "Y")
        co.rotation_euler = quat.to_euler()
        scene.collection.objects.link(co)
        bpy.context.view_layer.update()
        scene.camera = co

        # Save exact camera basis vectors (right, up, forward) for mathematically exact 3D->2D projection!
        mw = co.matrix_world
        cam_right = (mw.to_3x3() @ Vector((1, 0, 0))).normalized()
        cam_up    = (mw.to_3x3() @ Vector((0, 1, 0))).normalized()
        cam_fwd   = (mw.to_3x3() @ Vector((0, 0, -1))).normalized()

        out_p = os.path.join(out_dir, f"guide_{c['name']}.png")
        scene.render.filepath = out_p
        bpy.ops.render.render(write_still=True)

        c_entry = dict(c)
        c_entry["guide_path"] = out_p
        c_entry["right"] = list(cam_right)
        c_entry["up"] = list(cam_up)
        c_entry["forward"] = list(cam_fwd)
        meta["cameras"].append(c_entry)
        bpy.data.objects.remove(co, do_unlink=True)

    with open(os.path.join(out_dir, "cameras.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"GUIDES_SAVED: {len(cams)} views in {out_dir}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mesh", default=str(REPO_ROOT / "work" / "champion_xatlas.obj"))
    ap.add_argument("--rot-z", type=float, default=0.0)
    ap.add_argument("--out-blend", default=str(REPO_ROOT / "work" / "clean_uv.blend"))
    ap.add_argument("--out-dir", default=str(REPO_ROOT / "work" / "paint_guides"))
    ap.add_argument("--res", type=int, default=1024)
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    args = ap.parse_args(argv)

    os.makedirs(os.path.dirname(os.path.abspath(args.out_blend)), exist_ok=True)
    os.makedirs(args.out_dir, exist_ok=True)
    clear_scene()
    obj = load_clean_mesh(args.mesh, rot_z_deg=args.rot_z, target_h=1.60)
    bpy.ops.wm.save_as_mainfile(filepath=args.out_blend)
    render_guides(obj, args.out_dir, res=args.res)
    print("PREP_GUIDES_OK")


if __name__ == "__main__":
    main()
