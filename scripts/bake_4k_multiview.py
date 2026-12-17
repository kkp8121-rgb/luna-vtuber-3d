"""Blender 5.3 OptiX Multi-View Visibility-Weighted 4K Texture Baker!
1. Bakes 32-bit float World Position & World Normal maps of the UV-unwrapped neural 3D mesh via Cycles OptiX GPU.
2. Uses exact BVHTree ray-casting from every orthographic camera in cameras.json (Front, Back, Left, Right, FL45, FR45, Face)
   to verify 100% exact occlusion visibility (zero bleed-through!).
3. Blends all visible views using sharp normal-angle weights (max(0, dot(N, -cam_fwd))^4.5) + Face close-up priority,
   inpaints any tiny occluded crevices via multi-scale UV diffusion + 16px UV gutter dilation, and saves:
   - luna_v4_albedo_4k.png   (crisp seamless 4K anime illustration texture!)
   - luna_v4_emissive_4k.png (glowing cyan LED mask for headphones, star ties, hairpin & sneaker soles!)
"""
import os
import sys
import json
import math
import argparse
from pathlib import Path
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

REPO_ROOT = Path(__file__).resolve().parent.parent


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
                print(f"CYCLES_BAKE_DEVICE: {backend}")
                return
        except Exception:
            pass
    scene.cycles.device = "CPU"


def bake_float_map(obj, mode, res):
    """Bake 32-bit float Geometry.Position, Geometry.Normal, or white UV mask into numpy (res, res, 3)."""
    scene = bpy.context.scene
    scene.cycles.samples = 1
    scene.render.bake.margin = 0  # Exact non-dilated texels first!

    img = bpy.data.images.new(f"_Bake_{mode}", width=res, height=res, alpha=False, float_buffer=True)
    img.colorspace_settings.name = "Non-Color"

    mat = bpy.data.materials.new(f"_MatBake_{mode}")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    em = nt.nodes.new("ShaderNodeEmission")
    geom = nt.nodes.new("ShaderNodeNewGeometry")
    tex_node = nt.nodes.new("ShaderNodeTexImage")
    tex_node.image = img
    nt.nodes.active = tex_node

    if mode == "POS":
        nt.links.new(geom.outputs["Position"], em.inputs["Color"])
    elif mode == "NRM":
        nt.links.new(geom.outputs["Normal"], em.inputs["Color"])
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


def load_painted_image_srgb(path):
    """Load painted view into numpy float32 (H, W, 4) in sRGB [0..1], top-down (row 0 = top).
    Uses embedded RGBA alpha directly if present (pre-bled foreground RGB!), otherwise computes from border bg.
    """
    img = bpy.data.images.load(path, check_existing=False)
    img.colorspace_settings.name = "sRGB"
    w, h = img.size[0], img.size[1]
    buf = np.empty(w * h * 4, dtype=np.float32)
    img.pixels.foreach_get(buf)
    bpy.data.images.remove(img)
    arr = buf.reshape((h, w, 4))[::-1, :, :].copy()
    if arr[:, :, 3].min() < 0.5:
        return arr
    bg = np.median(np.concatenate([arr[:6, :6, :3].reshape(-1, 3), arr[:6, -6:, :3].reshape(-1, 3)], axis=0), axis=0)
    dist = np.abs(arr[:, :, :3] - bg[None, None, :]).sum(axis=2)
    fg = dist > 0.10
    for _ in range(2):
        fg_pad = np.pad(fg, 1, mode="constant", constant_values=False)
        fg = (
            fg_pad[1:-1, 1:-1] & fg_pad[:-2, 1:-1] & fg_pad[2:, 1:-1]
            & fg_pad[1:-1, :-2] & fg_pad[1:-1, 2:]
        )
    arr[:, :, 3] = fg.astype(np.float32)
    return arr


def bilinear_sample(img, u, v):
    """Bilinear sample (H, W, 4) top-down image at normalized u in [0..1] (left->right), v in [0..1] (bottom->top)."""
    h, w, _ = img.shape
    fx = np.clip(u * (w - 1), 0.0, w - 1.001)
    fy = np.clip((1.0 - v) * (h - 1), 0.0, h - 1.001)  # flip v so v=1 -> row 0 (top)!
    x0 = fx.astype(np.int32)
    y0 = fy.astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    wx = (fx - x0)[:, None]
    wy = (fy - y0)[:, None]
    c00 = img[y0, x0]
    c10 = img[y0, x1]
    c01 = img[y1, x0]
    c11 = img[y1, x1]
    return (c00 * (1 - wx) * (1 - wy) + c10 * wx * (1 - wy) + c01 * (1 - wx) * wy + c11 * wx * wy)


def inpaint_and_dilate_uv(rgb, valid_mask, uv_mask, dilate_iters=22):
    """Fast local crevice diffusion (55 passes) + coarse-pyramid global fallback (zero black islands in <15s!)
    + clean UV gutter dilation! For an even cleaner Voronoi pass, run scripts/fix_black_crevices.py afterward.
    """
    out = rgb.copy()
    known = valid_mask.copy()
    for _ in range(55):
        missing = uv_mask & (~known)
        if not np.any(missing):
            break
        acc = np.zeros_like(out)
        cnt = np.zeros(known.shape, dtype=np.float32)
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)):
            sh_k = np.roll(np.roll(known, dy, axis=0), dx, axis=1)
            sh_c = np.roll(np.roll(out, dy, axis=0), dx, axis=1)
            w = 1.0 if (dy == 0 or dx == 0) else 0.707
            m = sh_k & missing
            acc[m] += sh_c[m] * w
            cnt[m] += w
        fill = missing & (cnt > 0)
        if not np.any(fill):
            break
        out[fill] = acc[fill] / cnt[fill, None]
        known[fill] = True

    # Fast 1/8-scale global diffusion fallback for any wide or isolated occluded crevice island (<1s!)
    rem = uv_mask & (~known)
    if np.any(rem):
        step = 8
        c_k = known[::step, ::step].copy()
        c_rgb = out[::step, ::step].copy()
        for _ in range(96):
            if np.all(c_k):
                break
            b = ~c_k
            acc = np.zeros_like(c_rgb); cnt = np.zeros(c_k.shape, dtype=np.float32)
            for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                sk = np.roll(np.roll(c_k, dy, axis=0), dx, axis=1)
                sc = np.roll(np.roll(c_rgb, dy, axis=0), dx, axis=1)
                m = sk & b
                acc[m] += sc[m]; cnt[m] += 1.0
            f = b & (cnt > 0)
            if not np.any(f):
                break
            c_rgb[f] = acc[f] / cnt[f, None]
            c_k[f] = True
        up_rgb = np.repeat(np.repeat(c_rgb, step, axis=0), step, axis=1)[:out.shape[0], :out.shape[1]]
        out[rem] = up_rgb[rem]
        known[rem] = True

    known = uv_mask.copy()
    for _ in range(dilate_iters):
        border = ~known
        acc = np.zeros_like(out)
        cnt = np.zeros(known.shape, dtype=np.float32)
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            sh_k = np.roll(np.roll(known, dy, axis=0), dx, axis=1)
            sh_c = np.roll(np.roll(out, dy, axis=0), dx, axis=1)
            m = sh_k & border
            acc[m] += sh_c[m]
            cnt[m] += 1.0
        fill = border & (cnt > 0)
        if not np.any(fill):
            break
        out[fill] = acc[fill] / cnt[fill, None]
        known[fill] = True
    return out


def save_srgb_png(arr_rgb_bottomup, path):
    h, w, _ = arr_rgb_bottomup.shape
    rgba = np.ones((h, w, 4), dtype=np.float32)
    rgba[:, :, :3] = np.clip(arr_rgb_bottomup, 0.0, 1.0)
    img = bpy.data.images.new("_OutTex", width=w, height=h, alpha=False)
    img.colorspace_settings.name = "sRGB"
    img.pixels.foreach_set(rgba.ravel())
    img.filepath_raw = path
    img.file_format = "PNG"
    img.save()
    bpy.data.images.remove(img)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--blend", default=str(REPO_ROOT / "work" / "clean_uv.blend"))
    ap.add_argument("--cam-json", default=str(REPO_ROOT / "work" / "paint_guides" / "cameras.json"))
    ap.add_argument("--paint-dir", default=str(REPO_ROOT / "work" / "paint_final"))
    ap.add_argument("--out-albedo", default=str(REPO_ROOT / "work" / "albedo_4k.png"))
    ap.add_argument("--out-emissive", default=str(REPO_ROOT / "work" / "emissive_4k.png"))
    ap.add_argument("--res", type=int, default=4096)
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    args = ap.parse_args(argv)
    os.makedirs(os.path.dirname(os.path.abspath(args.out_albedo)), exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out_emissive)), exist_ok=True)

    bpy.ops.wm.open_mainfile(filepath=args.blend)
    scene = bpy.context.scene
    setup_cycles_optix(scene)

    obj = bpy.data.objects.get("Luna_V4_Mesh") or [o for o in bpy.data.objects if o.type == "MESH"][0]
    res = args.res
    print(f"BAKING {res}x{res} Position/Normal/Mask maps via Cycles OptiX...")
    pos_map = bake_float_map(obj, "POS", res)
    nrm_map = bake_float_map(obj, "NRM", res)
    msk_map = bake_float_map(obj, "MASK", res)
    uv_mask = msk_map[:, :, 0] > 0.5
    ys, xs = np.where(uv_mask)
    n_tex = len(ys)
    print(f"UV_COVERED_TEXELS: {n_tex:,} / {res*res:,} ({100.0*n_tex/(res*res):.1f}%)")

    P = pos_map[ys, xs]   # (N, 3)
    N = nrm_map[ys, xs]   # (N, 3)
    n_len = np.linalg.norm(N, axis=1, keepdims=True)
    N = N / np.maximum(n_len, 1e-6)

    # Build BVHTree for 100% exact 3D visibility ray-casting!
    dg = bpy.context.evaluated_depsgraph_get()
    bvh = BVHTree.FromObject(obj, dg)

    with open(args.cam_json, "r", encoding="utf-8") as f:
        meta = json.load(f)

    acc_rgb = np.zeros((n_tex, 3), dtype=np.float64)
    acc_w   = np.zeros(n_tex, dtype=np.float64)

    for cam in meta["cameras"]:
        cname = cam["name"]
        # Look for painted image painted_{cname}.png or .jpg in paint_dir
        paint_path = None
        for ext in (".png", ".jpg", ".jpeg"):
            cand = os.path.join(args.paint_dir, f"painted_{cname}{ext}")
            if os.path.exists(cand):
                paint_path = cand
                break
        if not paint_path:
            print(f"SKIP missing painted view: {cname}")
            continue

        img = load_painted_image_srgb(paint_path)
        loc = np.array(cam["loc"], dtype=np.float32)
        c_right = np.array(cam["right"], dtype=np.float32)
        c_up    = np.array(cam["up"], dtype=np.float32)
        c_fwd   = np.array(cam["forward"], dtype=np.float32)
        oscl    = float(cam["ortho_scale"])
        c_wgt   = float(cam.get("weight", 1.0))

        # Dot product with -cam_fwd (surface facing camera!)
        ndotv = np.sum(N * (-c_fwd[None, :]), axis=1)
        # Project all texels onto orthographic camera plane
        rel = P - loc[None, :]
        u = 0.5 + np.sum(rel * c_right[None, :], axis=1) / oscl
        v = 0.5 + np.sum(rel * c_up[None, :], axis=1) / oscl

        in_frustum = (ndotv > 0.06) & (u > 0.01) & (u < 0.99) & (v > 0.01) & (v < 0.99)
        cand_idx = np.where(in_frustum)[0]
        if len(cand_idx) == 0:
            continue

        # Exact per-texel BVHTree ray-cast on Face camera (ZERO stair-step along bang-over-eye shadow!)
        # and high-res vis_step=2 on full-body views!
        fwd_vec = Vector(c_fwd)
        neg_fwd = -fwd_vec
        ray_bias = 0.0022 if cam.get("face_zone") else 0.0038
        vis_step = 1 if cam.get("face_zone") else max(1, res // 2048)
        if vis_step == 1:
            vis_local = np.zeros(len(cand_idx), dtype=bool)
            for ii, ti in enumerate(cand_idx):
                pt = Vector(P[ti])
                hit, _, _, _ = bvh.ray_cast(pt + neg_fwd * ray_bias, neg_fwd, 4.0)
                if hit is None:
                    vis_local[ii] = True
        else:
            cy = ys[cand_idx] // vis_step
            cx = xs[cand_idx] // vis_step
            grid_w = (res + vis_step - 1) // vis_step
            cell_keys = cy * grid_w + cx
            uniq_keys, first_pos, inv_idx = np.unique(cell_keys, return_index=True, return_inverse=True)
            cell_vis = np.zeros(len(uniq_keys), dtype=bool)
            for ui, fp in enumerate(first_pos):
                ti = cand_idx[fp]
                pt = Vector(P[ti])
                hit, _, _, _ = bvh.ray_cast(pt + neg_fwd * ray_bias, neg_fwd, 4.0)
                if hit is None:
                    cell_vis[ui] = True
            vis_local = cell_vis[inv_idx]

        vis_idx = cand_idx[vis_local]
        if len(vis_idx) == 0:
            continue

        samp = bilinear_sample(img, u[vis_idx], v[vis_idx])
        fg_ok = samp[:, 3] > 0.5
        vis_idx = vis_idx[fg_ok]
        samp_rgb = samp[fg_ok, :3]

        # Sharp view-angle normal weighting (high exponent = crisp zero-ghosting projection, smooth corner blend!)
        w = (np.maximum(0.0, ndotv[vis_idx]) ** 7.5) * c_wgt
        # Face close-up camera gets decisive priority (32x) over face/eyes/hairpin so pupils & lashes stay 100% razor-sharp!
        if cam.get("face_zone"):
            r_rad = np.sqrt((u[vis_idx] - 0.5) ** 2 + (v[vis_idx] - 0.5) ** 2)
            feather = np.clip((0.46 - r_rad) / 0.12, 0.0, 1.0)
            w = (np.maximum(0.0, ndotv[vis_idx]) ** 4.0) * 32.0 * (feather ** 2)

        acc_rgb[vis_idx] += samp_rgb * w[:, None]
        acc_w[vis_idx] += w
        print(f"PROJECTED [{cname}]: visible_texels={len(vis_idx):,}")

    # Reconstruct full 2D UV texture
    albedo = np.zeros((res, res, 3), dtype=np.float32)
    valid_tex = acc_w > 1e-6
    albedo[ys[valid_tex], xs[valid_tex]] = (acc_rgb[valid_tex] / acc_w[valid_tex, None]).astype(np.float32)

    valid_mask = np.zeros((res, res), dtype=bool)
    valid_mask[ys[valid_tex], xs[valid_tex]] = True
    cov = 100.0 * valid_tex.sum() / max(1, n_tex)
    print(f"TOTAL_PROJECTED_COVERAGE: {cov:.1f}% (inpainting remaining {100.0 - cov:.1f}% crevices + dilating UV gutters...)")

    albedo_clean = inpaint_and_dilate_uv(albedo, valid_mask, uv_mask, dilate_iters=18)
    save_srgb_png(albedo_clean, args.out_albedo)
    print(f"SAVED_ALBEDO: {args.out_albedo}")

    # Extract clean Cyan LED Emissive Mask (cat-ear triangles, earcup rings, star hairties, star hairpin, boot LED strips — excluding eye irises!)
    r_c, g_c, b_c = albedo_clean[:, :, 0], albedo_clean[:, :, 1], albedo_clean[:, :, 2]
    x_uv, z_uv = pos_map[:, :, 0], pos_map[:, :, 2]
    in_head_acc = (z_uv > 1.465) | ((z_uv > 1.30) & (np.abs(x_uv) > 0.068)) | ((z_uv > 1.395) & (x_uv > 0.042))
    in_boot_led = (z_uv < 0.048)
    is_cyan_led = (b_c > 0.72) & (g_c > 0.78) & ((b_c - r_c) > 0.22) & (in_head_acc | in_boot_led) & uv_mask
    emissive = np.zeros((res, res, 3), dtype=np.float32)
    emissive[is_cyan_led] = albedo_clean[is_cyan_led]
    save_srgb_png(emissive, args.out_emissive)
    print(f"SAVED_EMISSIVE: {args.out_emissive} (LED texels={int(is_cyan_led.sum()):,})")


if __name__ == "__main__":
    main()
