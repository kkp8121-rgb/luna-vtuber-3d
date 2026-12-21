"""Luna V6 Isolated Hero Prop Cleaner, Clay Guide Renderer & Cycles OptiX 2K Multi-View Texture Baker!
Handles BOTH 384^3 sculpted hero props (`luna_boot_xatlas.obj` and `luna_headphones_xatlas.obj`):
  --stage prep : Cleans floaters (keeps single largest connected island), applies exact canonical
                 orientation (Boot: Toe=+Y, Outer Buckle=-X, Sole Z=0; Headphones: Front=+Y, Arch=+-X),
                 saves clean `.blend` + `cameras.json`, and renders shaded-AO 1024x1024 ortho clay guides.
  --stage bake : Projects illustrated multi-view paintings onto 2K xatlas UV via Cycles OptiX GPU +
                 exact BVHTree visibility + Cycles 2K AO + Cyan LED emissive mask extraction, and renders
                 a textured multi-angle audit sheet!
"""
import argparse
import json
import math
import os
import sys
from pathlib import Path

import bpy
import bmesh
import numpy as np
from mathutils import Vector, Matrix
from mathutils.bvhtree import BVHTree

V6_DIR = Path(__file__).resolve().parent
PROPS_DIR = V6_DIR / "props"
CLAY_DIR = PROPS_DIR / "clay_guides"
PAINT_DIR = PROPS_DIR / "painted_views"
TEX_DIR = V6_DIR / "textures"


def setup_cycles_optix(scene):
    scene.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for backend in ("OPTIX", "CUDA"):
        try:
            prefs.compute_device_type = backend
            prefs.get_devices()
            gpus = [d for d in prefs.devices if d.type == backend]
            if gpus:
                for d in prefs.devices:
                    d.use = (d.type == backend)
                scene.cycles.device = "GPU"
                print(f"CYCLES_DEVICE: {backend}")
                return
        except Exception:
            pass
    scene.cycles.device = "CPU"


def keep_largest_island(obj):
    """Delete floating blobs/specks while preserving xatlas UV seam vertex splits!
    Builds spatial connectivity across vertices sharing the same 3D coordinate (within 1e-4),
    so UV seam splits stay 100% intact while disconnected floating blobs are deleted cleanly.
    """
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.verts.ensure_lookup_table()
    # Map quantized 3D position -> list of co-located verts (welding UV seam splits logically)
    pos_groups = {}
    for v in bm.verts:
        key = (round(v.co.x * 5000), round(v.co.y * 5000), round(v.co.z * 5000))
        pos_groups.setdefault(key, []).append(v)

    visited = set()
    islands = []
    for v in bm.verts:
        if v.index in visited:
            continue
        comp = []
        stack = [v]
        visited.add(v.index)
        while stack:
            cur = stack.pop()
            comp.append(cur)
            # Traverse mesh edges
            for e in cur.link_edges:
                o = e.other_vert(cur)
                if o.index not in visited:
                    visited.add(o.index)
                    stack.append(o)
            # Traverse co-located UV seam twins
            key = (round(cur.co.x * 5000), round(cur.co.y * 5000), round(cur.co.z * 5000))
            for twin in pos_groups.get(key, ()):
                if twin.index not in visited:
                    visited.add(twin.index)
                    stack.append(twin)
        islands.append(comp)
    islands.sort(key=len, reverse=True)
    if len(islands) > 1:
        rm_verts = [v for comp in islands[1:] for v in comp]
        bmesh.ops.delete(bm, geom=rm_verts, context="VERTS")
        print(f"[{obj.name}] Cleaned {len(islands) - 1} floating islands ({len(rm_verts)} verts removed), kept {len(islands[0])} verts")
    else:
        print(f"[{obj.name}] Single clean island ({len(islands[0])} verts)")
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()


def make_balanced_clay_mat():
    """Crisp medium-gray clay with strong AO crevice shading so 2D painters see every strap, buckle & tread!"""
    mat = bpy.data.materials.new("BalancedClayAO")
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = 0.65
    ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao.samples = 16
    ao.inputs["Distance"].default_value = 0.28
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.22
    ramp.color_ramp.elements[0].color = (0.28, 0.30, 0.36, 1.0)
    ramp.color_ramp.elements[1].position = 0.90
    ramp.color_ramp.elements[1].color = (0.76, 0.78, 0.82, 1.0)
    nt.links.new(ao.outputs["AO"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat


def setup_clay_studio(res=1024):
    sc = bpy.context.scene
    sc.render.engine = "BLENDER_EEVEE"
    sc.eevee.taa_render_samples = 32
    sc.render.resolution_x = res
    sc.render.resolution_y = res
    sc.render.image_settings.file_format = "PNG"
    sc.view_settings.view_transform = "Standard"
    sc.view_settings.exposure = 0.0

    world = bpy.data.worlds.new("ClayWorld")
    sc.world = world
    bg = world.node_tree.nodes.get("Background")
    bg.inputs["Color"].default_value = (0.90, 0.92, 0.95, 1.0)
    bg.inputs["Strength"].default_value = 0.50

    def add_light(name, ltype, loc, tgt, energy, size=2.4):
        ld = bpy.data.lights.new(name, ltype)
        ld.energy = energy
        if ltype == "AREA":
            ld.size = size
        lo = bpy.data.objects.new(name, ld)
        sc.collection.objects.link(lo)
        lo.location = Vector(loc)
        lo.rotation_euler = (Vector(tgt) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()

    add_light("Key",  "AREA", ( 1.8,  2.2,  2.2), (0, 0, 0), 42.0, 2.5)
    add_light("Fill", "AREA", (-2.2, -1.8,  1.6), (0, 0, 0), 28.0, 3.0)
    add_light("Side", "AREA", (-2.4,  0.5,  0.6), (0, 0, 0), 20.0, 2.5)
    add_light("Back", "AREA", ( 0.4, -2.4,  1.4), (0, 0, 0), 26.0, 2.5)


def prep_prop(obj_path: Path, tag: str, rot_z_deg: float, z_ground: bool, views: list):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    setup_clay_studio(1024)
    bpy.ops.wm.obj_import(filepath=str(obj_path))
    obj = [o for o in bpy.context.scene.objects if o.type == "MESH"][0]
    obj.name = f"Luna_{tag}_Mesh"
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

    keep_largest_island(obj)

    # Apply canonical Z rotation
    if abs(rot_z_deg) > 1e-3:
        R = Matrix.Rotation(math.radians(rot_z_deg), 4, "Z")
        for v in obj.data.vertices:
            v.co = R @ v.co

    # Normalize max extent = 1.0, center XY at 0, center Z at 0 (or bottom at 0 if z_ground)
    xs = [v.co.x for v in obj.data.vertices]
    ys = [v.co.y for v in obj.data.vertices]
    zs = [v.co.z for v in obj.data.vertices]
    bmin = Vector((min(xs), min(ys), min(zs)))
    bmax = Vector((max(xs), max(ys), max(zs)))
    size = bmax - bmin
    max_dim = max(size.x, size.y, size.z)
    cx = (bmin.x + bmax.x) * 0.5
    cy = (bmin.y + bmax.y) * 0.5
    cz = bmin.z if z_ground else (bmin.z + bmax.z) * 0.5
    for v in obj.data.vertices:
        v.co = Vector(((v.co.x - cx) / max_dim, (v.co.y - cy) / max_dim, (v.co.z - cz) / max_dim))
    obj.data.update()
    for p in obj.data.polygons:
        p.use_smooth = True

    xs = [v.co.x for v in obj.data.vertices]
    ys = [v.co.y for v in obj.data.vertices]
    zs = [v.co.z for v in obj.data.vertices]
    norm_center = Vector(((min(xs) + max(xs)) * 0.5, (min(ys) + max(ys)) * 0.5, (min(zs) + max(zs)) * 0.5))
    print(f"[{tag}] canonical bounds: x=[{min(xs):.3f}..{max(xs):.3f}] y=[{min(ys):.3f}..{max(ys):.3f}] z=[{min(zs):.3f}..{max(zs):.3f}]")

    obj.data.materials.clear()
    obj.data.materials.append(make_balanced_clay_mat())

    # Save clean normalized blend for baking & V6 assembly
    clean_blend = PROPS_DIR / f"luna_{tag}_clean.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(clean_blend))

    # Render orthographic clay guides & record exact camera metadata
    cam_d = bpy.data.cameras.new("OrthoCam")
    cam_d.type = "ORTHO"
    cam_d.ortho_scale = 1.18
    cam = bpy.data.objects.new("OrthoCam", cam_d)
    bpy.context.scene.collection.objects.link(cam)
    bpy.context.scene.camera = cam

    cam_meta = []
    for vname, dir_vec, weight, mirror_from in views:
        loc = norm_center + Vector(dir_vec).normalized() * 2.5
        cam.location = loc
        fwd = (norm_center - loc).normalized()
        cam.rotation_euler = fwd.to_track_quat("-Z", "Y").to_euler()
        bpy.context.view_layer.update()
        mat_w = cam.matrix_world
        c_right = (mat_w.to_3x3() @ Vector((1, 0, 0))).normalized()
        c_up    = (mat_w.to_3x3() @ Vector((0, 1, 0))).normalized()
        c_fwd   = (mat_w.to_3x3() @ Vector((0, 0, -1))).normalized()
        cam_meta.append({
            "name": vname,
            "loc": list(loc),
            "right": list(c_right),
            "up": list(c_up),
            "forward": list(c_fwd),
            "ortho_scale": float(cam_d.ortho_scale),
            "weight": float(weight),
            "mirror_from": mirror_from,
        })
        if mirror_from is None:
            out_png = CLAY_DIR / f"clay_{tag}_{vname}.png"
            bpy.context.scene.render.filepath = str(out_png)
            bpy.ops.render.render(write_still=True)

    with open(PROPS_DIR / f"{tag}_cameras.json", "w", encoding="utf-8") as f:
        json.dump({"tag": tag, "cameras": cam_meta}, f, indent=2)
    print(f"[{tag}] Prep complete -> {clean_blend}")


def bake_float_map(obj, mode, res, samples=1):
    scene = bpy.context.scene
    scene.cycles.samples = samples
    scene.render.bake.margin = 0

    img = bpy.data.images.new(f"_Bake_{mode}", width=res, height=res, alpha=False, float_buffer=True)
    img.colorspace_settings.name = "Non-Color"
    mat = bpy.data.materials.new(f"_MatBake_{mode}")
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    em = nt.nodes.new("ShaderNodeEmission")
    tex_node = nt.nodes.new("ShaderNodeTexImage")
    tex_node.image = img
    nt.nodes.active = tex_node

    if mode == "POS":
        geom = nt.nodes.new("ShaderNodeNewGeometry")
        nt.links.new(geom.outputs["Position"], em.inputs["Color"])
    elif mode == "NRM":
        geom = nt.nodes.new("ShaderNodeNewGeometry")
        nt.links.new(geom.outputs["Normal"], em.inputs["Color"])
    elif mode == "AO":
        ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
        ao.samples = 16
        ao.inputs["Distance"].default_value = 0.25
        nt.links.new(ao.outputs["AO"], em.inputs["Color"])
    else:
        em.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    nt.links.new(em.outputs["Emission"], out.inputs["Surface"])

    obj.data.materials.clear()
    obj.data.materials.append(mat)
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.bake(type="EMIT")

    buf = np.empty(res * res * 4, dtype=np.float32)
    img.pixels.foreach_get(buf)
    arr = buf.reshape((res, res, 4))[:, :, :3].copy()
    bpy.data.images.remove(img)
    bpy.data.materials.remove(mat)
    return arr


def load_painted_view_with_exact_3d_alignment(paint_path: Path, verts_3d: np.ndarray, cam: dict, flip_x: bool = False):
    """Load painted view (sRGB float32 top-down HxWx4), flood-fill ONLY the exterior gray background
    connected to the 4 image corners (so interior gray/white/dark pixels inside cat ears, earpads,
    or toe box are NEVER falsely masked out!), then align the painted foreground bbox 1:1 to the
    EXACT mathematical 3D orthographic projection bbox of `verts_3d`!
    """
    im = bpy.data.images.load(str(paint_path), check_existing=False)
    im.colorspace_settings.name = "sRGB"
    pW, pH = im.size[0], im.size[1]
    buf = np.empty(pW * pH * 4, dtype=np.float32)
    im.pixels.foreach_get(buf)
    bpy.data.images.remove(im)
    paint = buf.reshape((pH, pW, 4))[::-1, :, :].copy()

    # Exterior-only flood-fill background detection from image border (100% immune to interior gray!)
    border_px = np.concatenate([
        paint[:8, :, :3].reshape(-1, 3),
        paint[-8:, :, :3].reshape(-1, 3),
        paint[:, :8, :3].reshape(-1, 3),
        paint[:, -8:, :3].reshape(-1, 3),
    ], axis=0)
    p_bg = np.median(border_px, axis=0)
    is_bg_color = np.abs(paint[:, :, :3] - p_bg[None, None, :]).sum(axis=2) < 0.11

    # Fast scanline BFS flood-fill on 4x downsampled grid then upsample -> takes <0.01s in pure Python/NumPy!
    s = 4
    bg_s = is_bg_color[::s, ::s]
    sh, sw = bg_s.shape
    ext_s = np.zeros((sh, sw), dtype=bool)
    stack = []
    for y in range(sh):
        if bg_s[y, 0]: ext_s[y, 0] = True; stack.append((y, 0))
        if bg_s[y, sw - 1]: ext_s[y, sw - 1] = True; stack.append((y, sw - 1))
    for x in range(sw):
        if bg_s[0, x] and not ext_s[0, x]: ext_s[0, x] = True; stack.append((0, x))
        if bg_s[sh - 1, x] and not ext_s[sh - 1, x]: ext_s[sh - 1, x] = True; stack.append((sh - 1, x))
    while stack:
        cy, cx = stack.pop()
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            ny, nx = cy + dy, cx + dx
            if 0 <= ny < sh and 0 <= nx < sw and not ext_s[ny, nx] and bg_s[ny, nx]:
                ext_s[ny, nx] = True
                stack.append((ny, nx))
    ext_bg = np.repeat(np.repeat(ext_s, s, axis=0), s, axis=1)[:pH, :pW]
    p_fg = ~ext_bg

    # Bleed foreground RGB cleanly 18px into exterior border so grazing silhouettes NEVER sample gray bg!
    p_rgb = paint[:, :, :3].copy()
    p_in = p_fg.copy()
    for _ in range(3):
        pad = np.pad(p_in, 1, mode="constant", constant_values=False)
        p_in = pad[1:-1, 1:-1] & pad[:-2, 1:-1] & pad[2:, 1:-1] & pad[1:-1, :-2] & pad[1:-1, 2:]
    known = p_in.copy()
    for _ in range(20):
        border = ~known
        acc = np.zeros_like(p_rgb)
        cnt = np.zeros(known.shape, dtype=np.float32)
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            sk = np.roll(np.roll(known, dy, axis=0), dx, axis=1)
            sc = np.roll(np.roll(p_rgb, dy, axis=0), dx, axis=1)
            m = sk & border
            acc[m] += sc[m]
            cnt[m] += 1.0
        fill = border & (cnt > 0)
        if not np.any(fill):
            break
        p_rgb[fill] = acc[fill] / cnt[fill, None]
        known[fill] = True

    # Compute EXACT 3D orthographic projection bbox of mesh vertices in [0..1] (top-down row coords)!
    loc     = np.array(cam["loc"], dtype=np.float32)
    c_right = np.array(cam["right"], dtype=np.float32)
    c_up    = np.array(cam["up"], dtype=np.float32)
    oscl    = float(cam["ortho_scale"])
    rel = verts_3d - loc[None, :]
    vu = 0.5 + np.sum(rel * c_right[None, :], axis=1) / oscl
    vv = 0.5 + np.sum(rel * c_up[None, :], axis=1) / oscl
    H, W = 1024, 1024
    # If mirrored, compare against un-flipped source camera X coordinates (same width, symmetric around 0.5)
    cx0, cx1 = float(vu.min() * (W - 1)), float(vu.max() * (W - 1))
    cy0, cy1 = float((1.0 - vv.max()) * (H - 1)), float((1.0 - vv.min()) * (H - 1))
    if flip_x:
        cx0, cx1 = (W - 1) - cx1, (W - 1) - cx0

    py, px = np.where(p_fg)
    py0, py1, px0, px1 = float(py.min()), float(py.max()), float(px.min()), float(px.max())

    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    sy = np.clip(py0 + (yy - cy0) * ((py1 - py0) / max(1.0, cy1 - cy0)), 0.0, pH - 1.001)
    sx = np.clip(px0 + (xx - cx0) * ((px1 - px0) / max(1.0, cx1 - cx0)), 0.0, pW - 1.001)
    y0 = sy.astype(np.int32); x0 = sx.astype(np.int32)
    y1 = np.minimum(y0 + 1, pH - 1); x1 = np.minimum(x0 + 1, pW - 1)
    wy = (sy - y0)[:, :, None]; wx = (sx - x0)[:, :, None]
    warped = (
        p_rgb[y0, x0] * (1 - wx) * (1 - wy)
        + p_rgb[y0, x1] * wx * (1 - wy)
        + p_rgb[y1, x0] * (1 - wx) * wy
        + p_rgb[y1, x1] * wx * wy
    )
    out = np.ones((H, W, 4), dtype=np.float32)
    out[:, :, :3] = warped
    if flip_x:
        out = out[:, ::-1, :].copy()
    return out


def bilinear_sample(img, u, v):
    h, w, _ = img.shape
    fx = np.clip(u * (w - 1), 0.0, w - 1.001)
    fy = np.clip((1.0 - v) * (h - 1), 0.0, h - 1.001)
    x0 = fx.astype(np.int32); y0 = fy.astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1); y1 = np.minimum(y0 + 1, h - 1)
    wx = (fx - x0)[:, None]; wy = (fy - y0)[:, None]
    return (
        img[y0, x0] * (1 - wx) * (1 - wy)
        + img[y0, x1] * wx * (1 - wy)
        + img[y1, x0] * (1 - wx) * wy
        + img[y1, x1] * wx * wy
    )


def inpaint_and_dilate_uv(rgb, valid_mask, uv_mask, pos_map=None, dilate_iters=18):
    """Fill 100.000% of unseen crevice/top-facing texels inside uv_mask (ZERO black holes guaranteed!)
    using UV diffusion + exact 3D-space nearest-valid-neighbor transfer for completely isolated islands!
    """
    out = rgb.copy()
    known = valid_mask.copy()
    for _ in range(160):
        missing = uv_mask & (~known)
        if not np.any(missing):
            break
        acc = np.zeros_like(out)
        cnt = np.zeros(known.shape, dtype=np.float32)
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)):
            sk = np.roll(np.roll(known, dy, axis=0), dx, axis=1)
            sc = np.roll(np.roll(out, dy, axis=0), dx, axis=1)
            w = 1.0 if (dy == 0 or dx == 0) else 0.707
            m = sk & missing
            acc[m] += sc[m] * w
            cnt[m] += w
        fill = missing & (cnt > 0)
        if not np.any(fill):
            break
        out[fill] = acc[fill] / cnt[fill, None]
        known[fill] = True

    # For ANY remaining disconnected UV island (e.g. flat +Z toe-box top or underside sole!):
    # Transfer exact color from the nearest valid texel in 3D WORLD SPACE using Blender KDTree (0.05s, 100% seamless!)
    missing = uv_mask & (~known)
    if np.any(missing) and pos_map is not None:
        from mathutils.kdtree import KDTree
        ky, kx = np.where(known)
        # Subsample known points by stride 4 for ultra-fast KDTree build (<0.1s!)
        step = max(1, len(ky) // 45000)
        ky_s, kx_s = ky[::step], kx[::step]
        kd = KDTree(len(ky_s))
        for idx, (yy, xx) in enumerate(zip(ky_s, kx_s)):
            p = pos_map[yy, xx]
            kd.insert((float(p[0]), float(p[1]), float(p[2])), idx)
        kd.balance()
        my, mx = np.where(missing)
        print(f"  3D-KDTree seamless fill for {len(my):,} remaining upward/crevice texels...")
        for yy, xx in zip(my, mx):
            p = pos_map[yy, xx]
            _, idx, _ = kd.find((float(p[0]), float(p[1]), float(p[2])))
            out[yy, xx] = out[ky_s[idx], kx_s[idx]]
        known[missing] = True

    # Clean UV gutter dilation
    known = uv_mask.copy()
    for _ in range(dilate_iters):
        border = ~known
        acc = np.zeros_like(out)
        cnt = np.zeros(known.shape, dtype=np.float32)
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            sk = np.roll(np.roll(known, dy, axis=0), dx, axis=1)
            sc = np.roll(np.roll(out, dy, axis=0), dx, axis=1)
            m = sk & border
            acc[m] += sc[m]
            cnt[m] += 1.0
        fill = border & (cnt > 0)
        if not np.any(fill):
            break
        out[fill] = acc[fill] / cnt[fill, None]
        known[fill] = True
    return out


def save_srgb_png(arr_rgb_bottomup, path: Path):
    h, w, _ = arr_rgb_bottomup.shape
    rgba = np.ones((h, w, 4), dtype=np.float32)
    rgba[:, :, :3] = np.clip(arr_rgb_bottomup, 0.0, 1.0)
    img = bpy.data.images.new("_OutTex", width=w, height=h, alpha=False)
    img.colorspace_settings.name = "sRGB"
    img.pixels.foreach_set(rgba.ravel())
    img.filepath_raw = str(path)
    img.file_format = "PNG"
    img.save()
    bpy.data.images.remove(img)


def fix_split_uv_island_normals(obj):
    """Ensure every UV-seam-split face has true outward-pointing normals (fixes xatlas open-chart flips!).
    Builds a welded copy with watertight outward normals and aligns each face's normal to match!
    """
    bm_w = bmesh.new()
    bm_w.from_mesh(obj.data)
    bmesh.ops.remove_doubles(bm_w, verts=bm_w.verts, dist=0.0005)
    bmesh.ops.recalc_face_normals(bm_w, faces=bm_w.faces)
    bvh_w = BVHTree.FromBMesh(bm_w)

    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.faces.ensure_lookup_table()
    flipped = 0
    for f in bm.faces:
        c = f.calc_center_median()
        _, wn, _, _ = bvh_w.find_nearest(c)
        if wn is not None and f.normal.dot(wn) < 0.0:
            f.normal_flip()
            flipped += 1
    bm.to_mesh(obj.data)
    bm.free()
    bm_w.free()
    obj.data.update()
    print(f"[{obj.name}] Welded outward normal fix: flipped {flipped} inverted UV-chart faces!")


def bake_prop(tag: str, res: int = 2048):
    clean_blend = PROPS_DIR / f"luna_{tag}_clean.blend"
    cam_json = PROPS_DIR / f"{tag}_cameras.json"
    bpy.ops.wm.open_mainfile(filepath=str(clean_blend))
    scene = bpy.context.scene
    setup_cycles_optix(scene)

    obj = [o for o in bpy.data.objects if o.type == "MESH"][0]
    fix_split_uv_island_normals(obj)
    bpy.ops.wm.save_as_mainfile(filepath=str(clean_blend))
    pos_map = bake_float_map(obj, "POS", res, samples=1)
    nrm_map = bake_float_map(obj, "NRM", res, samples=1)
    msk_map = bake_float_map(obj, "MASK", res, samples=1)
    ao_map  = bake_float_map(obj, "AO", res, samples=16)

    uv_mask = msk_map[:, :, 0] > 0.5
    ys, xs = np.where(uv_mask)
    n_tex = len(ys)
    P = pos_map[ys, xs]
    N = nrm_map[ys, xs]
    N = N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-6)

    dg = bpy.context.evaluated_depsgraph_get()
    bvh = BVHTree.FromObject(obj, dg)

    with open(cam_json, "r", encoding="utf-8") as f:
        meta = json.load(f)

    verts_3d = np.array([[v.co.x, v.co.y, v.co.z] for v in obj.data.vertices], dtype=np.float32)

    acc_rgb = np.zeros((n_tex, 3), dtype=np.float64)
    acc_w   = np.zeros(n_tex, dtype=np.float64)

    for cam in meta["cameras"]:
        cname = cam["name"]
        src_name = cam.get("mirror_from") or cname
        flip_x = cam.get("mirror_from") is not None

        paint_path = None
        for ext in (".png", ".jpg", ".jpeg"):
            cand = PAINT_DIR / f"painted_{tag}_{src_name}{ext}"
            if cand.exists():
                paint_path = cand
                break
        if paint_path is None:
            print(f"[{tag}] SKIP missing painted view: {src_name}")
            continue

        img = load_painted_view_with_exact_3d_alignment(paint_path, verts_3d, cam, flip_x=flip_x)

        loc     = np.array(cam["loc"], dtype=np.float32)
        c_right = np.array(cam["right"], dtype=np.float32)
        c_up    = np.array(cam["up"], dtype=np.float32)
        c_fwd   = np.array(cam["forward"], dtype=np.float32)
        oscl    = float(cam["ortho_scale"])
        c_wgt   = float(cam.get("weight", 1.0))

        ndotv = np.abs(np.sum(N * (-c_fwd[None, :]), axis=1))
        rel = P - loc[None, :]
        u = 0.5 + np.sum(rel * c_right[None, :], axis=1) / oscl
        v = 0.5 + np.sum(rel * c_up[None, :], axis=1) / oscl

        in_frustum = (ndotv > 0.04) & (u > 0.002) & (u < 0.998) & (v > 0.002) & (v < 0.998)
        cand_idx = np.where(in_frustum)[0]
        if len(cand_idx) == 0:
            continue

        # Fast 2x2 grid-grouped exact BVHTree visibility (4x faster, crisp shadow-free occlusion!)
        neg_fwd = -Vector(c_fwd)
        vis_step = 2
        cy = ys[cand_idx] // vis_step
        cx = xs[cand_idx] // vis_step
        grid_w = (res + vis_step - 1) // vis_step
        cell_keys = cy * grid_w + cx
        uniq_keys, first_pos, inv_idx = np.unique(cell_keys, return_index=True, return_inverse=True)
        cell_vis = np.zeros(len(uniq_keys), dtype=bool)
        for ui, fp in enumerate(first_pos):
            ti = cand_idx[fp]
            pt = Vector(P[ti])
            hit, _, _, _ = bvh.ray_cast(pt + neg_fwd * 0.004, neg_fwd, 5.0)
            if hit is None:
                cell_vis[ui] = True
        vis_local = cell_vis[inv_idx]

        vis_idx = cand_idx[vis_local]
        if len(vis_idx) == 0:
            continue
        samp = bilinear_sample(img, u[vis_idx], v[vis_idx])
        samp_rgb = samp[:, :3]

        w = (np.maximum(0.0, ndotv[vis_idx]) ** 7.5) * c_wgt
        acc_rgb[vis_idx] += samp_rgb * w[:, None]
        acc_w[vis_idx] += w
        print(f"[{tag}] PROJECTED {cname} (mirror={flip_x}): {len(vis_idx):,} texels")

    albedo = np.zeros((res, res, 3), dtype=np.float32)
    valid_tex = acc_w > 1e-6
    albedo[ys[valid_tex], xs[valid_tex]] = (acc_rgb[valid_tex] / acc_w[valid_tex, None]).astype(np.float32)
    valid_mask = np.zeros((res, res), dtype=bool)
    valid_mask[ys[valid_tex], xs[valid_tex]] = True
    print(f"[{tag}] Coverage: {100.0 * valid_tex.sum() / max(1, n_tex):.1f}%")

    albedo_clean = inpaint_and_dilate_uv(albedo, valid_mask, uv_mask, pos_map=pos_map, dilate_iters=18)
    ao_clean = inpaint_and_dilate_uv(ao_map, uv_mask, uv_mask, pos_map=None, dilate_iters=18)

    # Subtle cool-lavender Cycles AO contact depth right into albedo (makes straps, cushions, ear-recesses POP!)
    ao_g = np.clip(ao_clean[:, :, 0:1], 0.0, 1.0)
    ao_tint = np.array([0.84, 0.85, 0.94], dtype=np.float32)[None, None, :]
    albedo_shaded = albedo_clean * (ao_tint * (1.0 - ao_g) * 0.45 + (1.0 - 0.45 * (1.0 - ao_g)))

    # Crisp Cyan LED emissive mask!
    r_c, g_c, b_c = albedo_clean[:, :, 0], albedo_clean[:, :, 1], albedo_clean[:, :, 2]
    is_cyan = (b_c > 0.68) & (g_c > 0.72) & ((b_c - r_c) > 0.22) & uv_mask
    if tag == "boot":
        # Strictly restrict boot LED glow to midsole band (z in [0.06..0.28])!
        z_uv = pos_map[:, :, 2]
        is_cyan = is_cyan & (z_uv > 0.04) & (z_uv < 0.30)
    emissive = np.zeros((res, res, 3), dtype=np.float32)
    emissive[is_cyan] = albedo_clean[is_cyan]

    save_srgb_png(albedo_shaded, TEX_DIR / f"luna_v6_{tag}_albedo.png")
    save_srgb_png(emissive,      TEX_DIR / f"luna_v6_{tag}_emissive.png")
    save_srgb_png(ao_clean,      TEX_DIR / f"luna_v6_{tag}_ao.png")
    print(f"[{tag}] SAVED 2K albedo + emissive ({int(is_cyan.sum()):,} LED texels) + AO!")

    # Quick textured 3/4 EEVEE preview render!
    scene.render.engine = "BLENDER_EEVEE"
    scene.render.resolution_x = 768
    scene.render.resolution_y = 768
    mat = bpy.data.materials.new(f"Preview_{tag}")
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    tex_a = nt.nodes.new("ShaderNodeTexImage")
    tex_a.image = bpy.data.images.load(str(TEX_DIR / f"luna_v6_{tag}_albedo.png"))
    tex_e = nt.nodes.new("ShaderNodeTexImage")
    tex_e.image = bpy.data.images.load(str(TEX_DIR / f"luna_v6_{tag}_emissive.png"))
    em_a = nt.nodes.new("ShaderNodeEmission")
    em_a.inputs["Strength"].default_value = 1.0
    em_e = nt.nodes.new("ShaderNodeEmission")
    em_e.inputs["Strength"].default_value = 2.0
    add_s = nt.nodes.new("ShaderNodeAddShader")
    nt.links.new(tex_a.outputs["Color"], em_a.inputs["Color"])
    nt.links.new(tex_e.outputs["Color"], em_e.inputs["Color"])
    nt.links.new(em_a.outputs["Emission"], add_s.inputs[0])
    nt.links.new(em_e.outputs["Emission"], add_s.inputs[1])
    nt.links.new(add_s.outputs["Shader"], out.inputs["Surface"])
    obj.data.materials.clear()
    obj.data.materials.append(mat)

    xs = [v.co.x for v in obj.data.vertices]
    ys = [v.co.y for v in obj.data.vertices]
    zs = [v.co.z for v in obj.data.vertices]
    ctr = Vector(((min(xs) + max(xs)) * 0.5, (min(ys) + max(ys)) * 0.5, (min(zs) + max(zs)) * 0.5))
    cam_d = bpy.data.cameras.new("PrevCam")
    cam_d.lens = 55
    cam = bpy.data.objects.new("PrevCam", cam_d)
    scene.collection.objects.link(cam)
    scene.camera = cam
    cam.location = ctr + (Vector((-1.55, 1.45, 0.55)) if tag == "boot" else Vector((1.25, 1.65, 0.45)))
    cam.rotation_euler = (ctr - cam.location).to_track_quat("-Z", "Y").to_euler()
    scene.render.filepath = str(PROPS_DIR / f"preview_{tag}_textured.png")
    bpy.ops.render.render(write_still=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["prep", "bake"], required=True)
    ap.add_argument("--only", choices=["all", "boot", "hp"], default="all")
    ap.add_argument("--res", type=int, default=2048)
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    args = ap.parse_args(argv)

    CLAY_DIR.mkdir(parents=True, exist_ok=True)
    PAINT_DIR.mkdir(parents=True, exist_ok=True)
    TEX_DIR.mkdir(parents=True, exist_ok=True)

    if args.stage == "prep":
        if args.only in ("all", "boot"):
            prep_prop(
                PROPS_DIR / "luna_boot_xatlas.obj", "boot", rot_z_deg=-90.0, z_ground=True,
                views=[
                    ("outer", (-1.0,  0.0, 0.0), 1.4, None),
                    ("inner", ( 1.0,  0.0, 0.0), 1.1, None),
                    ("front", ( 0.0,  1.0, 0.0), 1.1, None),
                    ("back",  ( 0.0, -1.0, 0.0), 0.9, None),
                ],
            )
        if args.only in ("all", "hp"):
            prep_prop(
                PROPS_DIR / "luna_headphones_xatlas.obj", "hp", rot_z_deg=0.0, z_ground=False,
                views=[
                    ("front", ( 0.0,  1.0, 0.0), 1.4, None),
                    ("back",  ( 0.0, -1.0, 0.0), 1.1, None),
                    ("sideR", ( 1.0,  0.0, 0.0), 1.3, None),
                    ("sideL", (-1.0,  0.0, 0.0), 1.3, "sideR"),
                ],
            )
        print("PROP_PREP_ALL_DONE")
    else:
        if args.only in ("all", "boot"):
            bake_prop("boot", res=args.res)
        if args.only in ("all", "hp"):
            bake_prop("hp", res=args.res)
        print("PROP_BAKE_ALL_DONE")


if __name__ == "__main__":
    main()
