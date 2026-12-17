"""Luna VTuber V5 — Studio Modular Clean-Topology 3D Character Builder (Polished V5.2)!
Built on CC0 1.0 Public Domain quad anime head+body base (`Sendagaya_Shino.vrm`) with:
  - Custom 2K Luna textures (starry purple->cyan galaxy eyes, porcelain blush skin,
    twin-cyan-striped charcoal thigh-highs, crisp white sailor blouse, twin-lavender pleated skirt)
  - Silky cohesive multi-layered silver-white->lavender anime hair (soft lavender outline,
    rounded 8-vert silky ribbons, curved bangs, cheek-clearing side-locks revealing 90-deg eye profile,
    full back bob, lush cohesive curled S-wave twin-tails on 2x6 spring bones)
  - 3D Oversized Mint-Cyan Sailor Bow + Golden Crescent Moon Brooch + 3D White/Cyan Square Back Sailor Collar
  - Tailored Off-Shoulder Dark-Navy Techwear Bomber Jacket (T-pose weight-transferred -> ZERO armpit holes!)
  - Delicate scalloped lavender underskirt lace, cyber waist belt + gold star buckle + freely swinging 3D gold star charms
  - Chunky white/navy/cyan-LED platform sneakers, curved cat-ear headphones with crisp cyan LED torus rings,
    glowing star hairpins & twin-tail star ties, and 3D Poko mascot!
"""
import argparse
import math
import shutil
from pathlib import Path
import bpy
import bmesh
import numpy as np
from mathutils import Vector, Euler, Matrix

REPO_ROOT = Path(__file__).resolve().parent.parent
V5_DIR = REPO_ROOT / "work" / "v5"
BASE_VRM = V5_DIR / "base" / "Sendagaya_Shino.vrm"
TEX_DIR = V5_DIR / "textures"
OUT_BLEND = V5_DIR / "luna_vtuber_v5_base.blend"


# ==============================================================================
# 1. STUDIO ANIME NPR MATERIAL HELPERS
# ==============================================================================
def load_tex(name: str):
    p = TEX_DIR / name
    img = bpy.data.images.load(str(p), check_existing=True)
    img.colorspace_settings.name = "sRGB"
    return img


def make_anime_cel_mat(
    name: str,
    image=None,
    base_color=(0.9, 0.9, 0.95, 1.0),
    shadow_tint=(0.80, 0.79, 0.91, 1.0),
    shadow_mix=0.68,
    ramp_pos=(0.35, 0.54),
    rim_strength=0.10,
    rim_color=(0.80, 0.95, 1.0, 1.0),
    alpha_mode="OPAQUE",
    use_backface_cull=False,
    unlit=False,
    emit_strength=0.0,
):
    mat = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    mat.use_backface_culling = use_backface_cull
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (900, 0)

    if image is not None:
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = image
        tex.location = (-500, 180)
        col_sock = tex.outputs["Color"]
        alpha_sock = tex.outputs["Alpha"]
    else:
        rgb = nt.nodes.new("ShaderNodeRGB")
        rgb.outputs[0].default_value = base_color
        rgb.location = (-500, 180)
        col_sock = rgb.outputs[0]
        alpha_sock = None

    if unlit or emit_strength > 0.0:
        em = nt.nodes.new("ShaderNodeEmission")
        em.inputs["Strength"].default_value = emit_strength if emit_strength > 0.0 else 1.0
        em.location = (250, 100)
        nt.links.new(col_sock, em.inputs["Color"])
        final_bsdf = em.outputs["Emission"]
    else:
        diff = nt.nodes.new("ShaderNodeBsdfDiffuse")
        diff.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
        diff.location = (-500, -160)

        s2r = nt.nodes.new("ShaderNodeShaderToRGB")
        s2r.location = (-300, -160)
        nt.links.new(diff.outputs["BSDF"], s2r.inputs["Shader"])

        ramp = nt.nodes.new("ShaderNodeValToRGB")
        ramp.location = (-100, -160)
        ramp.color_ramp.interpolation = "B_SPLINE"
        ramp.color_ramp.elements[0].position = ramp_pos[0]
        ramp.color_ramp.elements[0].color = shadow_tint
        ramp.color_ramp.elements[1].position = ramp_pos[1]
        ramp.color_ramp.elements[1].color = (1.0, 1.0, 1.0, 1.0)
        nt.links.new(s2r.outputs["Color"], ramp.inputs["Fac"])

        mul = nt.nodes.new("ShaderNodeMix")
        mul.data_type = "RGBA"
        mul.blend_type = "MULTIPLY"
        mul.inputs["Factor"].default_value = shadow_mix
        mul.location = (180, 100)
        nt.links.new(col_sock, mul.inputs["A"])
        nt.links.new(ramp.outputs["Color"], mul.inputs["B"])

        if rim_strength > 0.001:
            lw = nt.nodes.new("ShaderNodeLayerWeight")
            lw.inputs["Blend"].default_value = 0.22
            lw.location = (-100, -390)

            rim_ramp = nt.nodes.new("ShaderNodeValToRGB")
            rim_ramp.location = (80, -390)
            rim_ramp.color_ramp.elements[0].position = 0.72
            rim_ramp.color_ramp.elements[0].color = (0.0, 0.0, 0.0, 1.0)
            rim_ramp.color_ramp.elements[1].position = 0.96
            rim_ramp.color_ramp.elements[1].color = (rim_strength, rim_strength, rim_strength, 1.0)
            nt.links.new(lw.outputs["Facing"], rim_ramp.inputs["Fac"])

            rim_add = nt.nodes.new("ShaderNodeMix")
            rim_add.data_type = "RGBA"
            rim_add.blend_type = "ADD"
            rim_add.inputs["Factor"].default_value = 1.0
            rim_add.location = (380, 100)
            nt.links.new(mul.outputs["Result"], rim_add.inputs["A"])

            rim_col = nt.nodes.new("ShaderNodeMix")
            rim_col.data_type = "RGBA"
            rim_col.blend_type = "MULTIPLY"
            rim_col.inputs["Factor"].default_value = 1.0
            rim_col.inputs["B"].default_value = rim_color
            rim_col.location = (240, -300)
            nt.links.new(rim_ramp.outputs["Color"], rim_col.inputs["A"])
            nt.links.new(rim_col.outputs["Result"], rim_add.inputs["B"])
            lit_col = rim_add.outputs["Result"]
        else:
            lit_col = mul.outputs["Result"]

        em = nt.nodes.new("ShaderNodeEmission")
        em.inputs["Strength"].default_value = 1.0
        em.location = (540, 100)
        nt.links.new(lit_col, em.inputs["Color"])
        final_bsdf = em.outputs["Emission"]

    if alpha_mode != "OPAQUE" and alpha_sock is not None:
        trans = nt.nodes.new("ShaderNodeBsdfTransparent")
        trans.location = (540, -140)
        mix_sh = nt.nodes.new("ShaderNodeMixShader")
        mix_sh.location = (730, 0)
        if alpha_mode == "CLIP":
            gt = nt.nodes.new("ShaderNodeMath")
            gt.operation = "GREATER_THAN"
            gt.inputs[1].default_value = 0.35
            gt.location = (540, -280)
            nt.links.new(alpha_sock, gt.inputs[0])
            nt.links.new(gt.outputs["Value"], mix_sh.inputs["Fac"])
        else:
            nt.links.new(alpha_sock, mix_sh.inputs["Fac"])
        nt.links.new(trans.outputs["BSDF"], mix_sh.inputs[1])
        nt.links.new(final_bsdf, mix_sh.inputs[2])
        nt.links.new(mix_sh.outputs["Shader"], out.inputs["Surface"])
    else:
        nt.links.new(final_bsdf, out.inputs["Surface"])

    return mat


def make_outline_mat(name="Luna_Outline", color=(0.18, 0.16, 0.30, 1.0)):
    mat = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    mat.use_backface_culling = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = color
    em.inputs["Strength"].default_value = 1.0
    nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return mat


def add_subtle_outline(obj, thickness=0.0015, mat=None):
    if mat is None:
        mat = make_outline_mat()
    if mat.name not in [m.name for m in obj.data.materials if m]:
        obj.data.materials.append(mat)
    idx = [m.name for m in obj.data.materials].index(mat.name)
    mod = obj.modifiers.new("AnimeOutline", "SOLIDIFY")
    mod.thickness = thickness
    mod.offset = 1.0
    mod.use_flip_normals = True
    mod.material_offset = idx
    mod.use_rim = False


# ==============================================================================
# 2. SILKY 8-SIDED ANIME HAIR STRAND RIBBON BUILDER
# ==============================================================================
def eval_catmull_rom(pts, n_samples=24):
    p = [Vector(v) for v in pts]
    if len(p) == 2:
        return [p[0].lerp(p[1], i / (n_samples - 1)) for i in range(n_samples)]
    ext = [p[0] + (p[0] - p[1])] + p + [p[-1] + (p[-1] - p[-2])]
    n_seg = len(p) - 1
    out = []
    for s in range(n_samples):
        u = s / (n_samples - 1) * n_seg
        i = min(n_seg - 1, int(u))
        t = u - i
        p0, p1, p2, p3 = ext[i], ext[i + 1], ext[i + 2], ext[i + 3]
        t2 = t * t
        t3 = t2 * t
        pos = 0.5 * (
            (2.0 * p1)
            + (-p0 + p2) * t
            + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
            + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
        )
        out.append(pos)
    return out


def add_hair_ribbon(
    bm,
    uv_layer,
    ctrl_pts,
    width=0.030,
    thickness=0.014,
    n_len=24,
    outward_hint=None,
    root_taper=0.75,
    peak_t=0.35,
    tip_power=0.52,
    twist_deg=0.0,
    u_offset=0.0,
):
    """Add a silky 8-sided softly-rounded anime hair ribbon (Hololive/Genshin smooth lock profile!)."""
    spine = eval_catmull_rom(ctrl_pts, n_samples=n_len)
    outward_hint = Vector((0.0, 1.0, 0.0)) if outward_hint is None else Vector(outward_hint).normalized()

    # Smooth plump 8-point anime hair lock cross-section (soft rounded volume, subtle anime center crest!)
    profile = [
        ( 1.00,  0.00),
        ( 0.78,  0.60),
        ( 0.38,  0.94),
        ( 0.00,  1.05),
        (-0.38,  0.94),
        (-0.78,  0.60),
        (-1.00,  0.00),
        ( 0.00, -0.58),
    ]
    n_prof = len(profile)

    rings = []
    prev_out = outward_hint.copy()
    for i, pos in enumerate(spine):
        t = i / float(n_len - 1)
        if i == 0:
            tan = (spine[1] - spine[0]).normalized()
        elif i == n_len - 1:
            tan = (spine[-1] - spine[-2]).normalized()
        else:
            tan = (spine[i + 1] - spine[i - 1]).normalized()

        out_n = prev_out - tan * prev_out.dot(tan)
        if out_n.length < 1e-5:
            fb = Vector((0, 0, 1)) if abs(tan.z) < 0.9 else Vector((1, 0, 0))
            out_n = fb - tan * fb.dot(tan)
        out_n.normalize()
        prev_out = out_n
        side_n = tan.cross(out_n).normalized()

        if abs(twist_deg) > 1e-3:
            ang = math.radians(twist_deg * (t ** 1.35))
            ca, sa = math.cos(ang), math.sin(ang)
            out_n, side_n = (ca * out_n + sa * side_n), (-sa * out_n + ca * side_n)

        if t < peak_t:
            s_in = t / max(1e-4, peak_t)
            w_scale = root_taper + (1.0 - root_taper) * (s_in * s_in * (3.0 - 2.0 * s_in))
        else:
            s_out = max(0.0, (1.0 - t) / max(1e-4, 1.0 - peak_t))
            w_scale = max(0.015, s_out ** tip_power)
        w = width * w_scale
        th = thickness * w_scale

        ring = [bm.verts.new(pos + side_n * (px * w) + out_n * (py * th)) for px, py in profile]
        rings.append((ring, t))

    for i in range(n_len - 1):
        r0, t0 = rings[i]
        r1, t1 = rings[i + 1]
        v0_uv, v1_uv = 1.0 - t0, 1.0 - t1
        for j in range(n_prof):
            jn = (j + 1) % n_prof
            try:
                f = bm.faces.new((r0[j], r0[jn], r1[jn], r1[j]))
                f.smooth = True
                u0 = (u_offset + j / float(n_prof)) % 1.0
                u1 = (u_offset + (j + 1) / float(n_prof)) % 1.0
                if u1 < u0:
                    u1 = 1.0
                f.loops[0][uv_layer].uv = (u0, v0_uv)
                f.loops[1][uv_layer].uv = (u1, v0_uv)
                f.loops[2][uv_layer].uv = (u1, v1_uv)
                f.loops[3][uv_layer].uv = (u0, v1_uv)
            except ValueError:
                pass

    tip_v = bm.verts.new(spine[-1])
    for j in range(n_prof):
        jn = (j + 1) % n_prof
        try:
            f = bm.faces.new((rings[-1][0][j], rings[-1][0][jn], tip_v))
            f.smooth = True
            for lp in f.loops:
                lp[uv_layer].uv = (0.5, 0.02)
        except ValueError:
            pass
    try:
        rf = bm.faces.new(list(reversed(rings[0][0])))
        rf.smooth = True
        for lp in rf.loops:
            lp[uv_layer].uv = (0.5, 0.98)
    except ValueError:
        pass


def build_luna_custom_hair(arm_obj, hair_mat, hair_outline_mat):
    """Build silky cohesive Hololive-grade silver-white->lavender Luna hair + spring bones!"""
    bpy.ops.object.select_all(action="DESELECT")
    arm_obj.select_set(True)
    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="EDIT")
    eb = arm_obj.data.edit_bones
    head_eb = eb["J_Bip_C_Head"]

    def add_bone(name, head, tail, parent_eb, connected=False):
        b = eb.new(name)
        b.head = Vector(head)
        b.tail = Vector(tail)
        b.parent = parent_eb
        b.use_connect = connected
        b.use_deform = True
        return b

    # 2x6 Lush Curving S-Wave Twin-Tail Spring Chains!
    tt_chains = {}
    for s, sfx in ((-1.0, "L"), (1.0, "R")):
        pts = [
            (s * 0.106, -0.026, 1.548),
            (s * 0.168, -0.062, 1.455),
            (s * 0.212, -0.095, 1.320),
            (s * 0.242, -0.112, 1.165),
            (s * 0.278, -0.105, 1.010),
            (s * 0.318, -0.082, 0.875),
            (s * 0.348, -0.055, 0.775),
        ]
        tt_chains[sfx] = pts
        prev = head_eb
        for i in range(6):
            prev = add_bone(f"Luna_TT_0{i+1}.{sfx}", pts[i], pts[i + 1], prev, connected=(i > 0))

        # Cheek-clearing Hime Side-Lock Spring Bones (behind outer eye corner Y=+0.032!)
        sl_pts = [
            (s * 0.088, 0.034, 1.510),
            (s * 0.096, 0.036, 1.405),
            (s * 0.082, 0.038, 1.300),
        ]
        b1 = add_bone(f"Luna_SideLock_01.{sfx}", sl_pts[0], sl_pts[1], head_eb, False)
        add_bone(f"Luna_SideLock_02.{sfx}", sl_pts[1], sl_pts[2], b1, True)

        # Independent Dangling Gold Star Charm Spring Bones (parented to SkirtSide!)
        sk_par = eb.get(f"J_Sec_{sfx}_SkirtSide") or eb["J_Bip_C_Hips"]
        add_bone(f"Luna_StarCharm.{sfx}", (s * 0.205, 0.015, 0.785), (s * 0.215, 0.015, 0.680), sk_par, False)

    root_eb = eb.get("Root") or eb["J_Bip_C_Hips"].parent or eb["J_Bip_C_Hips"]
    poko_eb = add_bone("Luna_Poko_Bob", (0.48, -0.02, 1.54), (0.48, -0.02, 1.66), root_eb, False)
    poko_eb.use_deform = False

    bpy.ops.object.mode_set(mode="OBJECT")

    # --- A. SMOOTH VOLUMINOUS CROWN, ROUNDED BACK BOB & SOFT CURVED ANIME BANGS (`Luna_Hair_Head`) ---
    bm = bmesh.new()
    uv = bm.loops.layers.uv.new("UVMap")

    # 1. Lush Overlapping Crown & Smooth Rounded Back Bob (28 wide overlapping locks -> ZERO nape gaps!)
    n_crown = 28
    for k in range(n_crown):
        ang = (k / float(n_crown)) * 2.0 * math.pi  # 0=+Y front, pi=-Y back
        rel = abs(math.atan2(math.sin(ang), math.cos(ang)))
        if rel < math.radians(40):
            continue
        sx, sy = math.sin(ang), math.cos(ang)
        r_mid = 0.110 if sy < 0.0 else 0.105
        # Smooth bob curving softly inward at nape (Z=1.372)
        z_bot = 1.372 + 0.015 * max(0.0, sy)
        r_bot = 0.084 if sy < -0.25 else 0.098
        pts = [
            (sx * 0.008, -0.008 + sy * 0.008, 1.644),
            (sx * 0.072, -0.008 + sy * 0.072, 1.620),
            (sx * r_mid, -0.008 + sy * r_mid, 1.540),
            (sx * (r_mid * 0.98), -0.008 + sy * (r_mid * 0.98), 1.452),
            (sx * r_bot, -0.008 + sy * r_bot, z_bot),
        ]
        add_hair_ribbon(
            bm, uv, pts,
            width=0.038, thickness=0.016, n_len=18,
            outward_hint=(sx, sy, 0.25), root_taper=0.80, peak_t=0.40, tip_power=0.45,
            u_offset=(k * 0.13) % 1.0,
        )

    # 2. Soft Silky Curved Anime Bangs (matching Luna's gentle brow-grazing M-part bangs in concept art!)
    # Sweeping softly down forehead with gentle inward curve so tips hug 1.2cm above eyes (NO spiky broom sticks!)
    bang_specs = [
        # (x_root, x_mid, x_tip, y_mid, y_tip, z_tip, width, thick)
        ( 0.000,  0.003, -0.005, 0.118, 0.107, 1.478, 0.024, 0.011),  # Soft center M-bang lock
        (-0.015, -0.022, -0.024, 0.116, 0.105, 1.484, 0.022, 0.010),  # Left inner brow-framing lock
        ( 0.015,  0.022,  0.024, 0.116, 0.105, 1.484, 0.022, 0.010),  # Right inner brow-framing lock
        (-0.028, -0.044, -0.052, 0.111, 0.097, 1.478, 0.026, 0.011),  # Left eye-corner soft sweep
        ( 0.028,  0.044,  0.052, 0.111, 0.097, 1.478, 0.026, 0.011),  # Right eye-corner soft sweep
        (-0.042, -0.068, -0.078, 0.096, 0.080, 1.464, 0.028, 0.012),  # Left temple blend lock
        ( 0.042,  0.068,  0.078, 0.096, 0.080, 1.464, 0.028, 0.012),  # Right temple blend lock
        # Soft outer fluffy volume canopy over upper bangs!
        (-0.014, -0.032, -0.042, 0.122, 0.110, 1.502, 0.028, 0.011),
        ( 0.014,  0.032,  0.042, 0.122, 0.110, 1.502, 0.028, 0.011),
    ]
    for bi, (xr, xm, xt, ym, yt, zt, w, th) in enumerate(bang_specs):
        pts = [
            (xr * 0.40, 0.010, 1.644),
            (xr,        0.078, 1.622),
            (xm,        ym,    1.562),
            (xt,        yt,    zt),
        ]
        add_hair_ribbon(
            bm, uv, pts, width=w, thickness=th, n_len=18,
            outward_hint=(xm * 3.5, 1.0, 0.25), root_taper=0.78, peak_t=0.42, tip_power=0.48,
            u_offset=(bi * 0.19) % 1.0,
        )

    # Cute soft ahoge curl on top crown
    add_hair_ribbon(
        bm, uv,
        [(0.0, 0.005, 1.638), (0.014, 0.014, 1.674), (0.042, 0.015, 1.678), (0.060, 0.010, 1.656)],
        width=0.009, thickness=0.005, n_len=14, outward_hint=(0.0, 1.0, 0.5), root_taper=0.65, peak_t=0.35, tip_power=0.65,
    )

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    head_hair_me = bpy.data.meshes.new("Luna_Hair_HeadMesh")
    bm.to_mesh(head_hair_me)
    bm.free()
    head_hair_obj = bpy.data.objects.new("Luna_Hair_Head", head_hair_me)
    bpy.context.scene.collection.objects.link(head_hair_obj)
    head_hair_obj.data.materials.append(hair_mat)
    add_subtle_outline(head_hair_obj, thickness=0.0012, mat=hair_outline_mat)
    vg = head_hair_obj.vertex_groups.new(name="J_Bip_C_Head")
    vg.add(list(range(len(head_hair_me.vertices))), 1.0, "REPLACE")
    head_hair_obj.parent = arm_obj
    am = head_hair_obj.modifiers.new("Armature", "ARMATURE")
    am.object = arm_obj
    bpy.context.view_layer.objects.active = head_hair_obj
    bpy.ops.object.modifier_move_up(modifier="Armature")

    # --- B. CHEEK-CLEARING FLOATING HIME SIDE-LOCKS (`Luna_Hair_SideLocks`) ---
    # Placed behind outer eye corner (Y=+0.020..+0.048) so 90-degree side profile shows FULL 3D eye, lashes, nose & cheek!
    bm_sl = bmesh.new()
    uv_sl = bm_sl.loops.layers.uv.new("UVMap")
    for s, sfx in ((-1.0, "L"), (1.0, "R")):
        locks = [
            # Main framing hime side-lock (gracefully sweeps past ear/cheekbone at Y=+0.036, curling gently inward at chin!)
            (
                [(s * 0.078, 0.036, 1.585), (s * 0.098, 0.042, 1.495), (s * 0.095, 0.046, 1.405), (s * 0.078, 0.052, 1.325), (s * 0.064, 0.050, 1.282)],
                0.024, 0.011, 10.0 * s,
            ),
            # Secondary back-temple lock tucked neatly just in front of headphone earcup
            (
                [(s * 0.088, 0.020, 1.575), (s * 0.105, 0.024, 1.480), (s * 0.102, 0.024, 1.385), (s * 0.092, 0.022, 1.312)],
                0.022, 0.010, -8.0 * s,
            ),
        ]
        for li, (lpts, lw, lth, tw) in enumerate(locks):
            add_hair_ribbon(
                bm_sl, uv_sl, lpts, width=lw, thickness=lth, n_len=20,
                outward_hint=(s * 0.90, 0.42, 0.0), root_taper=0.72, peak_t=0.38, tip_power=0.55, twist_deg=tw,
                u_offset=(li * 0.35) % 1.0,
            )
    bmesh.ops.recalc_face_normals(bm_sl, faces=bm_sl.faces)
    sl_me = bpy.data.meshes.new("Luna_Hair_SideLocksMesh")
    bm_sl.to_mesh(sl_me)
    bm_sl.free()
    sl_obj = bpy.data.objects.new("Luna_Hair_SideLocks", sl_me)
    bpy.context.scene.collection.objects.link(sl_obj)
    sl_obj.data.materials.append(hair_mat)
    add_subtle_outline(sl_obj, thickness=0.0011, mat=hair_outline_mat)
    vg_h = sl_obj.vertex_groups.new(name="J_Bip_C_Head")
    vg_l1 = sl_obj.vertex_groups.new(name="Luna_SideLock_01.L")
    vg_l2 = sl_obj.vertex_groups.new(name="Luna_SideLock_02.L")
    vg_r1 = sl_obj.vertex_groups.new(name="Luna_SideLock_01.R")
    vg_r2 = sl_obj.vertex_groups.new(name="Luna_SideLock_02.R")
    for vi, v in enumerate(sl_me.vertices):
        z = v.co.z
        v1, v2 = (vg_l1, vg_l2) if v.co.x < 0.0 else (vg_r1, vg_r2)
        if z >= 1.52:
            vg_h.add([vi], 1.0, "REPLACE")
        elif z >= 1.40:
            t = (1.52 - z) / 0.12
            vg_h.add([vi], 1.0 - t, "REPLACE")
            v1.add([vi], t, "REPLACE")
        else:
            t = min(1.0, (1.40 - z) / 0.10)
            v1.add([vi], 1.0 - t, "REPLACE")
            v2.add([vi], t, "REPLACE")
    sl_obj.parent = arm_obj
    am = sl_obj.modifiers.new("Armature", "ARMATURE")
    am.object = arm_obj
    bpy.context.view_layer.objects.active = sl_obj
    bpy.ops.object.modifier_move_up(modifier="Armature")

    # --- C. LUSH COHESIVE FLOWING ANIME TWIN-TAILS (`Luna_Hair_TwinTails`) ---
    # Stays thick, bundled & cohesive down upper 65%, then sweeps into broad soft S-curled anime locks!
    bm_tt = bmesh.new()
    uv_tt = bm_tt.loops.layers.uv.new("UVMap")
    for s, sfx in ((-1.0, "L"), (1.0, "R")):
        base_spine = [Vector(p) for p in tt_chains[sfx]]
        # 6 broad lush tightly-nested sculptural ribbons (ZERO spiky broom-straw dispersion!)
        # (dx_mid, dy_mid, dx_tip, dy_tip, dz_tip, width, thick, twist)
        strand_offsets = [
            ( 0.000,  0.000,  0.008,  0.012,  0.000, 0.068, 0.036,  14.0 * s),  # Thick silky main body core!
            ( 0.014,  0.016,  0.038,  0.036,  0.045, 0.046, 0.024,  28.0 * s),  # Lush front-outer curl wave
            (-0.012,  0.015, -0.022,  0.028,  0.065, 0.042, 0.022, -20.0 * s),  # Soft inner-front swoop
            ( 0.016, -0.016,  0.052, -0.022,  0.075, 0.046, 0.024, -24.0 * s),  # Sweeping outer-back curl!
            (-0.012, -0.016, -0.028, -0.026,  0.050, 0.044, 0.022,  22.0 * s),  # Back volume ribbon
            ( 0.026,  0.010,  0.076,  0.038,  0.140, 0.026, 0.013,  42.0 * s),  # Graceful high-flaring anime accent curl!
        ]
        for si, (dxm, dym, dxt, dyt, dzt, sw, sth, tw) in enumerate(strand_offsets):
            cpts = []
            n_c = len(base_spine)
            for ci, bp in enumerate(base_spine):
                u = ci / float(n_c - 1)
                # Tightly nested through u=0.55, blossoming gracefully only toward lower curled tips (u^2.2)!
                spread = math.sin(min(1.0, u * 1.1) * math.pi * 0.5) * 0.65
                tip_flare = u ** 2.2
                s_curl = 0.016 * math.sin(u * math.pi * 1.85 + si * 0.6) * (u ** 1.3)
                off = Vector((
                    s * (dxm * spread + (dxt - dxm) * tip_flare + s_curl),
                    dym * spread + (dyt - dym) * tip_flare,
                    dzt * (u ** 1.5),
                ))
                if ci == 0:
                    off = Vector((0, 0, 0))
                cpts.append(bp + off)
            add_hair_ribbon(
                bm_tt, uv_tt, cpts, width=sw, thickness=sth, n_len=30,
                outward_hint=(s * 0.65, 0.55, 0.35), root_taper=0.35, peak_t=0.42, tip_power=0.52, twist_deg=tw,
                u_offset=(si * 0.17) % 1.0,
            )

    bmesh.ops.recalc_face_normals(bm_tt, faces=bm_tt.faces)
    tt_me = bpy.data.meshes.new("Luna_Hair_TwinTailsMesh")
    bm_tt.to_mesh(tt_me)
    bm_tt.free()
    tt_obj = bpy.data.objects.new("Luna_Hair_TwinTails", tt_me)
    bpy.context.scene.collection.objects.link(tt_obj)
    tt_obj.data.materials.append(hair_mat)
    add_subtle_outline(tt_obj, thickness=0.0014, mat=hair_outline_mat)

    vg_head = tt_obj.vertex_groups.new(name="J_Bip_C_Head")
    for s, sfx in ((-1.0, "L"), (1.0, "R")):
        vgs = [tt_obj.vertex_groups.new(name=f"Luna_TT_0{i+1}.{sfx}") for i in range(6)]
        z_top, z_bot = tt_chains[sfx][0][2], tt_chains[sfx][-1][2]
        for vi, v in enumerate(tt_me.vertices):
            if (s < 0 and v.co.x >= 0.0) or (s > 0 and v.co.x < 0.0):
                continue
            u = float(np.clip((z_top - v.co.z) / max(1e-4, z_top - z_bot), 0.0, 1.0))
            if u < 0.06:
                w_h = 1.0 - (u / 0.06)
                vg_head.add([vi], w_h, "REPLACE")
                vgs[0].add([vi], 1.0 - w_h, "REPLACE")
            else:
                pos_b = u * 5.0
                ws = [math.exp(-((pos_b - k) ** 2) / 0.55) for k in range(6)]
                sw = sum(ws)
                for k, w in enumerate(ws):
                    if w / sw > 0.01:
                        vgs[k].add([vi], w / sw, "REPLACE")

    tt_obj.parent = arm_obj
    am = tt_obj.modifiers.new("Armature", "ARMATURE")
    am.object = arm_obj
    am.use_deform_preserve_volume = True
    bpy.context.view_layer.objects.active = tt_obj
    bpy.ops.object.modifier_move_up(modifier="Armature")
    print("CUSTOM_3D_LUNA_HAIR_V52_BUILT")
    return head_hair_obj, sl_obj, tt_obj


# ==============================================================================
# 3. WEIGHT TRANSFER + TAILORED BOMBER JACKET + 3D SAILOR COLLAR & OVERSIZED BOW
# ==============================================================================
def transfer_weights_from_body(target_obj, source_body, arm_obj, smooth_iters=6):
    bpy.ops.object.select_all(action="DESELECT")
    target_obj.select_set(True)
    bpy.context.view_layer.objects.active = target_obj

    dt = target_obj.modifiers.new("WeightTransfer", "DATA_TRANSFER")
    dt.object = source_body
    dt.use_vert_data = True
    dt.data_types_verts = {"VGROUP_WEIGHTS"}
    dt.vert_mapping = "POLYINTERP_NEAREST"
    bpy.ops.object.datalayout_transfer(modifier="WeightTransfer")
    bpy.ops.object.modifier_apply(modifier="WeightTransfer")

    if smooth_iters > 0:
        bpy.ops.object.mode_set(mode="WEIGHT_PAINT")
        bpy.ops.object.vertex_group_smooth(group_select_mode="ALL", factor=0.5, repeat=smooth_iters)
        bpy.ops.object.vertex_group_limit_total(group_select_mode="ALL", limit=4)
        bpy.ops.object.vertex_group_normalize_all(group_select_mode="ALL", lock_active=False)
        bpy.ops.object.mode_set(mode="OBJECT")

    target_obj.parent = arm_obj
    am = target_obj.modifiers.new("Armature", "ARMATURE")
    am.object = arm_obj
    am.use_deform_preserve_volume = True
    while target_obj.modifiers.find("Armature") > 0:
        bpy.ops.object.modifier_move_up(modifier="Armature")


def build_bomber_jacket_and_sailor_collar(body_obj, arm_obj, navy_mat, lav_mat, zip_mat, white_mat, cyan_trim_mat, bow_mat, gold_mat, outline_mat):
    """Build Tailored Dark-Navy/Lavender Bomber Jacket (T-Pose) + Square White/Cyan Back Sailor Collar +
    Sculpted 3D Oversized Mint-Cyan Bow + Golden Crescent Moon Brooch!
    """
    # --- A. BOMBER JACKET TORSO + BAGGY T-POSE SLEEVES ---
    bm = bmesh.new()
    n_u = 40
    z_levels = [
        # (z,     rx,    ry_f,  ry_b,  open_deg, mat_id)
        (0.962, 0.140, 0.126, 0.098, 25.0, 1),  # Vibrant lavender waistband bottom
        (0.996, 0.148, 0.134, 0.104, 26.0, 1),  # Lavender waistband top
        (1.045, 0.155, 0.144, 0.108, 28.0, 0),  # Lower bomber navy puff (zero grazing against blouse!)
        (1.105, 0.153, 0.148, 0.108, 30.0, 0),  # Mid waist
        (1.168, 0.151, 0.154, 0.106, 34.0, 0),  # Bust clearance
        (1.225, 0.153, 0.148, 0.104, 38.0, 0),  # Upper chest V opening for oversized mint bow!
        (1.272, 0.156, 0.130, 0.102, 46.0, 0),  # Off-shoulder jacket top
        (1.304, 0.164, 0.118, 0.104, 50.0, 1),  # Lavender off-shoulder shawl collar inner
        (1.320, 0.176, 0.112, 0.110, 52.0, 1),  # Lavender off-shoulder shawl collar crest
        (1.292, 0.182, 0.106, 0.116, 52.0, 1),  # Lavender off-shoulder shawl collar outer drape!
    ]
    yc = 0.015
    rings = []
    for z, rx, ry_f, ry_b, odeg, mid in z_levels:
        max_th = math.radians(180.0 - odeg)
        ring = []
        for i in range(n_u):
            u = -1.0 + 2.0 * (i / float(n_u - 1))
            th = u * max_th
            sx, cy = math.sin(th), -math.cos(th)
            ry = ry_f if cy >= 0 else ry_b
            ring.append(bm.verts.new((sx * rx, yc + cy * ry, z)))
        rings.append((ring, mid))

    for r_i in range(len(rings) - 1):
        r0, m0 = rings[r_i]
        r1, m1 = rings[r_i + 1]
        for i in range(n_u - 1):
            f = bm.faces.new((r0[i], r0[i + 1], r1[i + 1], r1[i]))
            f.smooth = True
            if (i == 0 or i == n_u - 2) and r_i in (2, 3, 4, 5):
                f.material_index = 2  # Crisp front vertical zipper edge!
            elif r_i == 0 or r_i >= 7:
                f.material_index = 1  # Lavender waistband & off-shoulder shawl collar!
            else:
                f.material_index = 0  # Deep dark-navy techwear bomber!

    # Baggy T-Pose Bomber Sleeves (starting deep inside jacket shoulder |X|=0.110 -> wrist cuff |X|=0.506!)
    sleeve_x_prof = [
        (0.110, 0.072, 0.076, -0.008, 0),
        (0.158, 0.074, 0.078, -0.012, 0),
        (0.220, 0.076, 0.080, -0.016, 0),
        (0.285, 0.080, 0.086, -0.020, 0),
        (0.355, 0.085, 0.092, -0.025, 0),
        (0.422, 0.082, 0.088, -0.022, 0),
        (0.464, 0.062, 0.065, -0.009, 0),
        (0.474, 0.050, 0.052, -0.003, 1),
        (0.506, 0.048, 0.050, -0.002, 1),
    ]
    n_sc = 24
    for s in (-1.0, 1.0):
        s_rings = []
        for ax, ry, rz, zd, mid in sleeve_x_prof:
            t = (ax - 0.108) / (0.541 - 0.108)
            cy = -0.005 + 0.019 * t
            cz = 1.301 - 0.011 * t + zd
            ring = [bm.verts.new((s * ax, cy + math.sin((j / float(n_sc)) * 2 * math.pi) * ry, cz + math.cos((j / float(n_sc)) * 2 * math.pi) * rz)) for j in range(n_sc)]
            s_rings.append((ring, mid))
        for r_i in range(len(s_rings) - 1):
            r0, _ = s_rings[r_i]
            r1, m1 = s_rings[r_i + 1]
            for j in range(n_sc):
                jn = (j + 1) % n_sc
                verts = (r0[j], r0[jn], r1[jn], r1[j]) if s > 0 else (r0[jn], r0[j], r1[j], r1[jn])
                f = bm.faces.new(verts)
                f.smooth = True
                if m1 == 1:
                    f.material_index = 1
                elif r_i >= 1 and (j in (0, 23)):
                    f.material_index = 1  # Lavender racing stripe down outer sleeve!
                else:
                    f.material_index = 0

        # Tactical Sleeve Utility Pocket on upper-outer arm
        pk_verts = bmesh.ops.create_cube(bm, size=1.0)["verts"]
        for pv in pk_verts:
            pv.co.x = s * 0.242 + pv.co.x * 0.064
            pv.co.y = -0.012 + pv.co.y * 0.058
            pv.co.z = 1.368 + pv.co.z * 0.020
        for pf in {f for v in pk_verts for f in v.link_faces}:
            pf.material_index = 0

    # Front Diagonal Bomber Pockets with Lavender Piping
    for s in (-1.0, 1.0):
        p_verts = bmesh.ops.create_cube(bm, size=1.0)["verts"]
        for pv in p_verts:
            lx, lz = pv.co.x * 0.054, pv.co.z * 0.012
            ang = s * math.radians(-22.0)
            rx = lx * math.cos(ang) - lz * math.sin(ang)
            rz = lx * math.sin(ang) + lz * math.cos(ang)
            pv.co.x = s * 0.098 + rx
            pv.co.y = 0.140 + pv.co.y * 0.012 - abs(rx) * 0.26
            pv.co.z = 1.072 + rz
        for pf in {f for v in p_verts for f in v.link_faces}:
            pf.material_index = 1

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    jk_me = bpy.data.meshes.new("Luna_BomberJacketMesh")
    bm.to_mesh(jk_me)
    bm.free()
    jk_obj = bpy.data.objects.new("Luna_BomberJacket", jk_me)
    bpy.context.scene.collection.objects.link(jk_obj)
    jk_obj.data.materials.append(navy_mat)
    jk_obj.data.materials.append(lav_mat)
    jk_obj.data.materials.append(zip_mat)
    sol = jk_obj.modifiers.new("FabricThickness", "SOLIDIFY")
    sol.thickness = 0.004
    sol.offset = -1.0
    bpy.context.view_layer.objects.active = jk_obj
    bpy.ops.object.modifier_apply(modifier="FabricThickness")
    transfer_weights_from_body(jk_obj, body_obj, arm_obj, smooth_iters=8)
    add_subtle_outline(jk_obj, thickness=0.0018, mat=outline_mat)

    # --- B. 3D CRISP WHITE SQUARE SAILOR COLLAR WITH BRIGHT CYAN BORDER STRIPES (drapes cleanly OVER jacket back!) ---
    bm_sc = bmesh.new()
    # Curved square sailor flap draping over upper back (Z=1.185..1.355, Y=-0.105..-0.118) + wrapping over shoulders to front V!
    nx, nz = 16, 12
    grid = []
    for iz in range(nz):
        tz = iz / float(nz - 1)  # 0 = bottom square hem (Z=1.19), 1 = top shoulder crest (Z=1.365)
        z = 1.192 + 0.172 * tz
        row = []
        for ix in range(nx):
            tx = -1.0 + 2.0 * (ix / float(nx - 1))  # -1..+1
            w_half = 0.118 - 0.024 * (tz ** 1.6)
            x = tx * w_half
            # Curve cleanly OUTSIDE back bomber jacket (Y=-0.108 at bottom, curving forward to Y=-0.045 at neck top!)
            y = -0.118 + 0.072 * (tz ** 2.2) + 0.022 * (tx * tx)
            row.append(bm_sc.verts.new((x, y, z)))
        grid.append(row)
    for iz in range(nz - 1):
        for ix in range(nx - 1):
            f = bm_sc.faces.new((grid[iz][ix], grid[iz][ix + 1], grid[iz + 1][ix + 1], grid[iz + 1][ix]))
            f.smooth = True
            # Bright aqua-cyan border stripe 1 row inside hem & outer sides!
            is_border = (iz == 1) or (ix in (1, nx - 3) and iz >= 1)
            f.material_index = 1 if is_border else 0

    bmesh.ops.recalc_face_normals(bm_sc, faces=bm_sc.faces)
    sc_me = bpy.data.meshes.new("Luna_SailorCollarMesh")
    bm_sc.to_mesh(sc_me)
    bm_sc.free()
    sc_obj = bpy.data.objects.new("Luna_SailorCollar", sc_me)
    bpy.context.scene.collection.objects.link(sc_obj)
    sc_obj.data.materials.append(white_mat)
    sc_obj.data.materials.append(cyan_trim_mat)
    sol_sc = sc_obj.modifiers.new("Thick", "SOLIDIFY")
    sol_sc.thickness = 0.0045
    bpy.context.view_layer.objects.active = sc_obj
    bpy.ops.object.modifier_apply(modifier="Thick")
    transfer_weights_from_body(sc_obj, body_obj, arm_obj, smooth_iters=4)
    add_subtle_outline(sc_obj, thickness=0.0014, mat=outline_mat)

    # --- C. SCULPTED 3D OVERSIZED MINT-CYAN SAILOR BOW + GOLDEN CRESCENT MOON BROOCH! ---
    # Matching Luna concept: big adorable 16cm mint-cyan bow right on upper chest (Z=1.245, Y=+0.140)!
    bm_bw = bmesh.new()
    bow_c = Vector((0.0, 0.142, 1.246))

    # 1. Plump center knot pillow
    kn = bmesh.ops.create_uvsphere(bm_bw, u_segments=16, v_segments=12, radius=1.0)["verts"]
    for v in kn:
        v.co = bow_c + Vector((v.co.x * 0.020, v.co.y * 0.015, v.co.z * 0.022))

    # 2. Left & Right Sculpted Puffy Bow Loops (teardrop ribbon loops flaring cleanly outward!)
    for s in (-1.0, 1.0):
        lp = bmesh.ops.create_uvsphere(bm_bw, u_segments=20, v_segments=14, radius=1.0)["verts"]
        for v in lp:
            # Pinch inner end near knot, flare outer end wide!
            u_x = max(0.0, (v.co.x * s + 1.0) * 0.5)  # 0 at inner knot, 1 at outer wing
            flare = 0.42 + 0.85 * (u_x ** 0.8)
            x = bow_c.x + s * (0.014 + u_x * 0.068)
            y = bow_c.y - 0.008 * u_x + v.co.y * 0.014 * flare
            z = bow_c.z + 0.006 * u_x + v.co.z * 0.036 * flare
            v.co = Vector((x, y, z))

        # 3. Dangling Mint-Cyan Ribbon Tails (sweeping slightly outward down chest to Z=1.155!)
        t_rows = []
        for iz in range(8):
            t = iz / 7.0
            cx_t = bow_c.x + s * (0.014 + 0.030 * t)
            cy_t = bow_c.y + 0.004 - 0.008 * t
            cz_t = bow_c.z - 0.014 - 0.078 * t
            hw = 0.014 + 0.012 * t
            row = [
                bm_bw.verts.new((cx_t - hw, cy_t, cz_t)),
                bm_bw.verts.new((cx_t,      cy_t + 0.004, cz_t - (0.008 if iz == 7 else 0.0))),  # V-notch swallowtail? Actually subtle diagonal cut!
                bm_bw.verts.new((cx_t + hw, cy_t, cz_t)),
            ]
            t_rows.append(row)
        for iz in range(7):
            for ix in range(2):
                f = bm_bw.faces.new((t_rows[iz][ix], t_rows[iz][ix + 1], t_rows[iz + 1][ix + 1], t_rows[iz + 1][ix]))
                f.smooth = True

    for f in bm_bw.faces:
        f.smooth = True
    bmesh.ops.recalc_face_normals(bm_bw, faces=bm_bw.faces)
    bw_me = bpy.data.meshes.new("Luna_SailorBow3DMesh")
    bm_bw.to_mesh(bw_me)
    bm_bw.free()
    bw_obj = bpy.data.objects.new("Luna_SailorBow3D", bw_me)
    bpy.context.scene.collection.objects.link(bw_obj)
    bw_obj.data.materials.append(bow_mat)
    sol_bw = bw_obj.modifiers.new("Thick", "SOLIDIFY")
    sol_bw.thickness = 0.0035
    bpy.context.view_layer.objects.active = bw_obj
    bpy.ops.object.modifier_apply(modifier="Thick")
    add_subtle_outline(bw_obj, thickness=0.0014, mat=outline_mat)
    vg_bw = bw_obj.vertex_groups.new(name="J_Bip_C_UpperChest")
    vg_bw.add(list(range(len(bw_obj.data.vertices))), 1.0, "REPLACE")
    bw_obj.parent = arm_obj
    am_bw = bw_obj.modifiers.new("Armature", "ARMATURE")
    am_bw.object = arm_obj
    bpy.context.view_layer.objects.active = bw_obj
    bpy.ops.object.modifier_move_up(modifier="Armature")

    # 4. Golden Crescent Moon Brooch right in front of the Oversized Bow Knot!
    bm_m = bmesh.new()
    n_arc = 22
    r_out, r_in = 0.022, 0.016
    f_pts = []
    for i in range(n_arc):
        ang = math.radians(-125.0 + 250.0 * (i / float(n_arc - 1)))
        f_pts.append(bm_m.verts.new((r_out * math.cos(ang), 0.005, r_out * math.sin(ang))))
    for i in range(n_arc - 1, -1, -1):
        ang = math.radians(-118.0 + 236.0 * (i / float(n_arc - 1)))
        f_pts.append(bm_m.verts.new((0.008 + r_in * math.cos(ang), 0.005, r_in * math.sin(ang))))
    face_f = bm_m.faces.new(f_pts)
    ret = bmesh.ops.extrude_face_region(bm_m, geom=[face_f])
    ext_v = [g for g in ret["geom"] if isinstance(g, bmesh.types.BMVert)]
    bmesh.ops.translate(bm_m, verts=ext_v, vec=(0.0, -0.010, 0.0))
    bmesh.ops.recalc_face_normals(bm_m, faces=bm_m.faces)
    moon_me = bpy.data.meshes.new("Luna_MoonBroochMesh")
    bm_m.to_mesh(moon_me)
    bm_m.free()
    moon_obj = bpy.data.objects.new("Luna_MoonBrooch", moon_me)
    bpy.context.scene.collection.objects.link(moon_obj)
    moon_obj.data.materials.append(gold_mat)
    moon_obj.location = Vector((0.0, 0.160, 1.246))
    add_subtle_outline(moon_obj, thickness=0.0012, mat=outline_mat)
    vg_m = moon_obj.vertex_groups.new(name="J_Bip_C_UpperChest")
    vg_m.add(list(range(len(moon_me.vertices))), 1.0, "REPLACE")
    moon_obj.parent = arm_obj
    am_m = moon_obj.modifiers.new("Armature", "ARMATURE")
    am_m.object = arm_obj
    bpy.context.view_layer.objects.active = moon_obj
    bpy.ops.object.modifier_move_up(modifier="Armature")

    print("BOMBER_JACKET_SAILOR_COLLAR_AND_BOW_BUILT")
    return jk_obj


# ==============================================================================
# 4. DELICATE SKIRT LACE, CYBER BELT, SWINGING GOLD STAR CHARMS
# ==============================================================================
def create_star_mesh(name, outer_r=0.025, inner_r=0.011, depth=0.007, hollow=False):
    bm = bmesh.new()
    n_pts = 10
    if not hollow:
        ring = []
        for i in range(n_pts):
            ang = math.radians(90.0 + i * 36.0)
            r = outer_r if i % 2 == 0 else inner_r
            ring.append(bm.verts.new((r * math.cos(ang), 0.0, r * math.sin(ang))))
        vf = bm.verts.new((0.0,  depth, 0.0))
        vb = bm.verts.new((0.0, -depth, 0.0))
        for i in range(n_pts):
            inxt = (i + 1) % n_pts
            bm.faces.new((ring[i], ring[inxt], vf))
            bm.faces.new((ring[inxt], ring[i], vb))
    else:
        s_in = 0.56
        f_out, b_out, f_in, b_in = [], [], [], []
        for i in range(n_pts):
            ang = math.radians(90.0 + i * 36.0)
            r = outer_r if i % 2 == 0 else inner_r
            x, z = r * math.cos(ang), r * math.sin(ang)
            f_out.append(bm.verts.new((x,  depth, z)))
            b_out.append(bm.verts.new((x, -depth, z)))
            f_in.append(bm.verts.new((x * s_in,  depth, z * s_in)))
            b_in.append(bm.verts.new((x * s_in, -depth, z * s_in)))
        for i in range(n_pts):
            j = (i + 1) % n_pts
            bm.faces.new((f_out[i], f_out[j], f_in[j], f_in[i]))
            bm.faces.new((b_in[i], b_in[j], b_out[j], b_out[i]))
            bm.faces.new((b_out[i], b_out[j], f_out[j], f_out[i]))
            bm.faces.new((f_in[i], f_in[j], b_in[j], b_in[i]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new(name + "Mesh")
    bm.to_mesh(me)
    bm.free()
    obj = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def build_skirt_details(body_obj, arm_obj, lav_mat, belt_mat, gold_mat, outline_mat):
    # --- A. DELICATE 1.5cm SCALLOPED PASTEL-LAVENDER UNDERSKIRT LACE ---
    bm = bmesh.new()
    n_sc = 80
    r_top, r_bot = 0.188, 0.204
    yc = 0.005
    top_r, bot_r = [], []
    for i in range(n_sc):
        ang = (i / float(n_sc)) * 2.0 * math.pi
        ruffle = 0.006 * math.sin(ang * 20.0)
        scallop_z = 0.005 * abs(math.sin(ang * 20.0))
        x0, y0 = (r_top + ruffle * 0.4) * math.cos(ang), yc + (r_top * 0.88 + ruffle * 0.4) * math.sin(ang)
        x1, y1 = (r_bot + ruffle) * math.cos(ang), yc + (r_bot * 0.88 + ruffle) * math.sin(ang)
        top_r.append(bm.verts.new((x0, y0, 0.768)))
        bot_r.append(bm.verts.new((x1, y1, 0.728 + scallop_z)))
    for i in range(n_sc):
        jn = (i + 1) % n_sc
        f = bm.faces.new((top_r[i], top_r[jn], bot_r[jn], bot_r[i]))
        f.smooth = True
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    lace_me = bpy.data.meshes.new("Luna_SkirtLaceMesh")
    bm.to_mesh(lace_me)
    bm.free()
    lace_obj = bpy.data.objects.new("Luna_SkirtLace", lace_me)
    bpy.context.scene.collection.objects.link(lace_obj)
    lace_obj.data.materials.append(lav_mat)
    sol = lace_obj.modifiers.new("Thick", "SOLIDIFY")
    sol.thickness = 0.0022
    bpy.context.view_layer.objects.active = lace_obj
    bpy.ops.object.modifier_apply(modifier="Thick")
    transfer_weights_from_body(lace_obj, body_obj, arm_obj, smooth_iters=4)

    # --- B. DIAGONAL CYBER-PASTEL WAIST BELT + GOLD STAR BUCKLE (sits cleanly on skirt right below bomber waistband!) ---
    bm_b = bmesh.new()
    n_b = 48
    b_top, b_bot = [], []
    for i in range(n_b):
        ang = (i / float(n_b)) * 2.0 * math.pi
        z_mid = 0.922 + 0.036 * math.cos(ang - 0.35)
        rx = 0.148 + (0.960 - z_mid) * 0.25
        ry = rx * 0.84
        x, y = rx * math.cos(ang), 0.012 + ry * math.sin(ang)
        b_top.append(bm_b.verts.new((x, y, z_mid + 0.010)))
        b_bot.append(bm_b.verts.new((x, y, z_mid - 0.010)))
    for i in range(n_b):
        jn = (i + 1) % n_b
        f = bm_b.faces.new((b_top[i], b_top[jn], b_bot[jn], b_bot[i]))
        f.smooth = True
    bmesh.ops.recalc_face_normals(bm_b, faces=bm_b.faces)
    belt_me = bpy.data.meshes.new("Luna_WaistBeltMesh")
    bm_b.to_mesh(belt_me)
    bm_b.free()
    belt_obj = bpy.data.objects.new("Luna_WaistBelt", belt_me)
    bpy.context.scene.collection.objects.link(belt_obj)
    belt_obj.data.materials.append(belt_mat)
    sol_b = belt_obj.modifiers.new("Thick", "SOLIDIFY")
    sol_b.thickness = 0.005
    bpy.context.view_layer.objects.active = belt_obj
    bpy.ops.object.modifier_apply(modifier="Thick")
    transfer_weights_from_body(belt_obj, body_obj, arm_obj, smooth_iters=4)

    buckle = create_star_mesh("Luna_BeltBuckle", outer_r=0.020, inner_r=0.009, depth=0.005, hollow=False)
    buckle.location = Vector((-0.056, 0.136, 0.922))
    buckle.rotation_euler = Euler((0.0, 0.0, math.radians(-18.0)))
    buckle.data.materials.append(gold_mat)
    add_subtle_outline(buckle, thickness=0.0010, mat=outline_mat)
    vg_bk = buckle.vertex_groups.new(name="J_Bip_C_Hips")
    vg_bk.add(list(range(len(buckle.data.vertices))), 1.0, "REPLACE")
    buckle.parent = arm_obj
    am_bk = buckle.modifiers.new("Armature", "ARMATURE")
    am_bk.object = arm_obj
    bpy.context.view_layer.objects.active = buckle
    bpy.ops.object.modifier_move_up(modifier="Armature")

    # --- C. FREELY SWINGING 3D GOLD STAR CHARMS ON CHAINS ---
    for s, sfx in ((-1.0, "L"), (1.0, "R")):
        charm = create_star_mesh(f"Luna_StarCharm_{sfx}", outer_r=0.022, inner_r=0.010, depth=0.006, hollow=False)
        bm_c = bmesh.new()
        bm_c.from_mesh(charm.data)
        for ci in range(4):
            res = bmesh.ops.create_icosphere(bm_c, subdivisions=1, radius=0.0035)
            for v in res["verts"]:
                v.co.z += 0.022 + ci * 0.010
        bm_c.to_mesh(charm.data)
        bm_c.free()
        charm.data.materials.append(gold_mat)
        add_subtle_outline(charm, thickness=0.0010, mat=outline_mat)
        charm.location = Vector((s * 0.205, 0.018, 0.708))
        charm.rotation_euler = Euler((0.0, 0.0, math.radians(s * 12.0)))
        vg_c = charm.vertex_groups.new(name=f"Luna_StarCharm.{sfx}")
        vg_c.add(list(range(len(charm.data.vertices))), 1.0, "REPLACE")
        charm.parent = arm_obj
        am = charm.modifiers.new("Armature", "ARMATURE")
        am.object = arm_obj
        bpy.context.view_layer.objects.active = charm
        bpy.ops.object.modifier_move_up(modifier="Armature")
    print("SKIRT_LACE_BELT_CHARMS_BUILT")


# ==============================================================================
# 5. CHUNKY WHITE/NAVY/CYAN-LED TECHWEAR PLATFORM SNEAKERS!
# ==============================================================================
def build_platform_boots(body_obj, arm_obj, white_mat, navy_mat, cyan_led_mat, metal_mat, outline_mat):
    for s, sfx in ((-1.0, "L"), (1.0, "R")):
        fx = s * 0.046
        bm = bmesh.new()

        def add_shoe_shell(z0, z1, r_scale_x, r_scale_y_f, r_scale_y_b, mat_idx, y_off=0.0):
            n_c = 28
            r0, r1 = [], []
            for i in range(n_c):
                ang = (i / float(n_c)) * 2.0 * math.pi
                cx, cy = math.cos(ang), math.sin(ang)
                ry = r_scale_y_f if cy >= 0 else r_scale_y_b
                rx = r_scale_x * (1.0 + 0.08 * math.cos(2.0 * ang))
                x = fx + cx * rx
                y = -0.015 + y_off + cy * ry
                r0.append(bm.verts.new((x, y, z0)))
                r1.append(bm.verts.new((x, y, z1)))
            for i in range(n_c):
                j = (i + 1) % n_c
                f = bm.faces.new((r0[i], r0[j], r1[j], r1[i]))
                f.material_index = mat_idx
                f.smooth = True
            return r0, r1

        r_bot, _ = add_shoe_shell(0.000, 0.018, 0.052, 0.148, 0.072, 1)
        bm.faces.new(list(reversed(r_bot))).material_index = 1
        add_shoe_shell(0.018, 0.030, 0.052, 0.147, 0.071, 2)  # Crisp Cyan LED midsole strip!
        add_shoe_shell(0.030, 0.056, 0.050, 0.142, 0.068, 0)
        n_c = 28
        v_lo, v_hi = [], []
        for i in range(n_c):
            ang = (i / float(n_c)) * 2.0 * math.pi
            cx, cy = math.cos(ang), math.sin(ang)
            y0 = -0.015 + (0.140 if cy >= 0 else 0.066) * cy
            y1 = -0.024 + (0.072 if cy >= 0 else 0.054) * cy
            v_lo.append(bm.verts.new((fx + cx * 0.049, y0, 0.056)))
            v_hi.append(bm.verts.new((fx + cx * 0.044, y1, 0.092)))
        for i in range(n_c):
            j = (i + 1) % n_c
            f = bm.faces.new((v_lo[i], v_lo[j], v_hi[j], v_hi[i]))
            f.material_index = 0
            f.smooth = True
        _, r_top = add_shoe_shell(0.092, 0.168, 0.046, 0.058, 0.052, 0, y_off=-0.010)
        inner_top = [bm.verts.new((fx + (v.co.x - fx) * 0.76, -0.025 + (v.co.y + 0.025) * 0.76, 0.162)) for v in r_top]
        for i in range(n_c):
            j = (i + 1) % n_c
            f = bm.faces.new((r_top[i], r_top[j], inner_top[j], inner_top[i]))
            f.material_index = 1
            f.smooth = True
        add_shoe_shell(0.068, 0.088, 0.051, 0.096, 0.062, 1, y_off=-0.005)
        add_shoe_shell(0.122, 0.144, 0.050, 0.063, 0.056, 1, y_off=-0.010)
        for bz, by in [(0.078, 0.048), (0.133, 0.022)]:
            res = bmesh.ops.create_cube(bm, size=1.0)
            for v in res["verts"]:
                v.co.x = fx + s * 0.052 + v.co.x * 0.010
                v.co.y = by + v.co.y * 0.024
                v.co.z = bz + v.co.z * 0.022
            for f in {f for v in res["verts"] for f in v.link_faces}:
                f.material_index = 3

        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        bme = bpy.data.meshes.new(f"Luna_Boot_{sfx}Mesh")
        bm.to_mesh(bme)
        bm.free()
        bobj = bpy.data.objects.new(f"Luna_Boot_{sfx}", bme)
        bpy.context.scene.collection.objects.link(bobj)
        bobj.data.materials.append(white_mat)
        bobj.data.materials.append(navy_mat)
        bobj.data.materials.append(cyan_led_mat)
        bobj.data.materials.append(metal_mat)
        add_subtle_outline(bobj, thickness=0.0016, mat=outline_mat)

        vg_f = bobj.vertex_groups.new(name=f"J_Bip_{sfx}_Foot")
        vg_t = bobj.vertex_groups.new(name=f"J_Bip_{sfx}_ToeBase")
        for vi, v in enumerate(bme.vertices):
            if v.co.y < 0.055 or v.co.z > 0.085:
                vg_f.add([vi], 1.0, "REPLACE")
            else:
                wt = min(1.0, (v.co.y - 0.055) / 0.055)
                vg_f.add([vi], 1.0 - wt, "REPLACE")
                vg_t.add([vi], wt, "REPLACE")
        bobj.parent = arm_obj
        am = bobj.modifiers.new("Armature", "ARMATURE")
        am.object = arm_obj
        bpy.context.view_layer.objects.active = bobj
        bpy.ops.object.modifier_move_up(modifier="Armature")
    print("PLATFORM_LED_BOOTS_BUILT")


# ==============================================================================
# 6. REFINED CURVED CAT-EAR GAMING HEADPHONES, CRISP TORUS LED RINGS & STARS!
# ==============================================================================
def build_headphones_and_stars(arm_obj, white_mat, navy_mat, cyan_led_mat, outline_mat):
    bm = bmesh.new()

    # 1. Sleek curved metallic silver-white headband + dark-navy inner cushion band
    n_hb = 28
    hb_rings = []
    for i in range(n_hb):
        ang = math.radians(-84.0 + 168.0 * (i / float(n_hb - 1)))
        cx = math.sin(ang) * 0.120
        cz = 1.505 + math.cos(ang) * 0.145
        cy = -0.006
        out_v = Vector((math.sin(ang), 0.0, math.cos(ang))).normalized()
        ring = [bm.verts.new(Vector((cx, cy + dy, cz)) + out_v * dx) for dx, dy in [(0.008, -0.014), (0.008, 0.014), (-0.004, 0.015), (-0.004, -0.015)]]
        hb_rings.append(ring)
    for i in range(n_hb - 1):
        for j in range(4):
            jn = (j + 1) % 4
            f = bm.faces.new((hb_rings[i][j], hb_rings[i][jn], hb_rings[i + 1][jn], hb_rings[i + 1][j]))
            f.material_index = 1 if j == 2 else 0
            f.smooth = True

    # 2. Techwear Earcups + Crisp Hollow Glowing Cyan LED Torus Ring!
    for s in (-1.0, 1.0):
        for rx_off, thick, rad, mid in [
            (0.110, 0.012, 0.044, 1),  # Dark cushion pad
            (0.121, 0.015, 0.046, 0),  # Silver-white housing
            (0.129, 0.005, 0.039, 1),  # Contrasting dark bezel groove!
            (0.132, 0.005, 0.027, 0),  # Center glossy white cap
        ]:
            n_ec = 28
            r_in, r_out = [], []
            for j in range(n_ec):
                a = (j / float(n_ec)) * 2.0 * math.pi
                y, z = -0.006 + rad * math.cos(a), 1.486 + rad * math.sin(a)
                r_in.append(bm.verts.new((s * (rx_off - thick * 0.5), y, z)))
                r_out.append(bm.verts.new((s * (rx_off + thick * 0.5), y, z)))
            for j in range(n_ec):
                jn = (j + 1) % n_ec
                verts = (r_in[j], r_in[jn], r_out[jn], r_out[j]) if s > 0 else (r_in[jn], r_in[j], r_out[j], r_out[jn])
                f = bm.faces.new(verts)
                f.material_index = mid
                f.smooth = True
            cap = bm.faces.new(r_out if s > 0 else list(reversed(r_out)))
            cap.material_index = mid

        # Crisp hollow glowing cyan LED torus ring inset at radius 0.033!
        n_maj, n_min = 28, 10
        R_maj, r_min = 0.033, 0.0038
        t_rings = []
        for i in range(n_maj):
            a = (i / float(n_maj)) * 2.0 * math.pi
            cy, cz = -0.006 + R_maj * math.cos(a), 1.486 + R_maj * math.sin(a)
            ny, nz = math.cos(a), math.sin(a)
            ring = []
            for j in range(n_min):
                b = (j / float(n_min)) * 2.0 * math.pi
                px = s * (0.131 + r_min * math.sin(b))
                py = cy + ny * r_min * math.cos(b)
                pz = cz + nz * r_min * math.cos(b)
                ring.append(bm.verts.new((px, py, pz)))
            t_rings.append(ring)
        for i in range(n_maj):
            inxt = (i + 1) % n_maj
            for j in range(n_min):
                jn = (j + 1) % n_min
                f = bm.faces.new((t_rings[i][j], t_rings[inxt][j], t_rings[inxt][jn], t_rings[i][jn]))
                f.material_index = 2
                f.smooth = True

        # 3. Curved Rounded Anime Cat-Ear Housings (12-point organic rounded cat-ear silhouette!)
        base_c = Vector((s * 0.072, -0.006, 1.622))
        R_ear = Matrix.Rotation(math.radians(-s * 26.0), 3, "Y")

        def add_curved_cat_ear(scale, y_thick, y_shift, mid):
            pts2 = [
                (-0.034, 0.000), (-0.032, 0.022), (-0.022, 0.048),
                (-0.008, 0.068), ( 0.004 * s, 0.074), ( 0.014, 0.066),
                ( 0.026, 0.044), ( 0.034, 0.020), ( 0.034, 0.000),
            ]
            pts2 = [(px * scale, pz * scale) for px, pz in pts2]
            vf = [bm.verts.new(base_c + R_ear @ Vector((px, y_shift + y_thick, pz))) for px, pz in pts2]
            vb = [bm.verts.new(base_c + R_ear @ Vector((px, y_shift - y_thick, pz))) for px, pz in pts2]
            bm.faces.new(vf).material_index = mid
            bm.faces.new(list(reversed(vb))).material_index = mid
            for i in range(len(pts2)):
                j = (i + 1) % len(pts2)
                fs = bm.faces.new((vb[i], vb[j], vf[j], vf[i]))
                fs.material_index = mid
                fs.smooth = True

        add_curved_cat_ear(1.00, 0.013, 0.000, 0)  # Smooth white cat-ear shell
        add_curved_cat_ear(0.75, 0.004, 0.012, 1)  # Contrasting dark navy bezel
        add_curved_cat_ear(0.50, 0.003, 0.015, 2)  # Crisp glowing cyan inner cat ear LED!

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    hp_me = bpy.data.meshes.new("Luna_HeadphonesMesh")
    bm.to_mesh(hp_me)
    bm.free()
    hp_obj = bpy.data.objects.new("Luna_Headphones", hp_me)
    bpy.context.scene.collection.objects.link(hp_obj)
    hp_obj.data.materials.append(white_mat)
    hp_obj.data.materials.append(navy_mat)
    hp_obj.data.materials.append(cyan_led_mat)
    add_subtle_outline(hp_obj, thickness=0.0014, mat=outline_mat)
    vg_h = hp_obj.vertex_groups.new(name="J_Bip_C_Head")
    vg_h.add(list(range(len(hp_me.vertices))), 1.0, "REPLACE")
    hp_obj.parent = arm_obj
    am = hp_obj.modifiers.new("Armature", "ARMATURE")
    am.object = arm_obj
    bpy.context.view_layer.objects.active = hp_obj
    bpy.ops.object.modifier_move_up(modifier="Armature")

    # 4. Glowing Cyan Star Hairpins sitting cleanly OUTSIDE left bangs (ZERO hair clipping!)
    for idx, (loc, rad, rot) in enumerate([
        ((-0.058, 0.118, 1.560), 0.017, (0.24, -0.45, -0.15)),
        ((-0.078, 0.104, 1.538), 0.013, (0.18, -0.62,  0.22)),
    ]):
        st = create_star_mesh(f"Luna_StarHairpin_{idx}", outer_r=rad, inner_r=rad * 0.48, depth=0.0035, hollow=True)
        st.location = Vector(loc)
        st.rotation_euler = Euler(rot)
        st.data.materials.append(cyan_led_mat)
        vg = st.vertex_groups.new(name="J_Bip_C_Head")
        vg.add(list(range(len(st.data.vertices))), 1.0, "REPLACE")
        st.parent = arm_obj
        am = st.modifiers.new("Armature", "ARMATURE")
        am.object = arm_obj

    # 5. Glowing Cyan Hollow Star Twin-Tail Hair-Ties
    for s, sfx in ((-1.0, "L"), (1.0, "R")):
        tie = create_star_mesh(f"Luna_StarHairTie_{sfx}", outer_r=0.042, inner_r=0.020, depth=0.006, hollow=True)
        tie.location = Vector((s * 0.110, -0.024, 1.550))
        tie.rotation_euler = Euler((math.radians(14.0), math.radians(s * 54.0), math.radians(s * 18.0)))
        tie.data.materials.append(cyan_led_mat)
        vg = tie.vertex_groups.new(name="J_Bip_C_Head")
        vg.add(list(range(len(tie.data.vertices))), 1.0, "REPLACE")
        tie.parent = arm_obj
        am = tie.modifiers.new("Armature", "ARMATURE")
        am.object = arm_obj
    print("HEADPHONES_AND_STARS_V52_BUILT")


def build_poko_mascot(arm_obj, cyan_led_mat):
    poko_root = bpy.data.objects.new("Poko_Root", None)
    bpy.context.scene.collection.objects.link(poko_root)
    poko_root.location = Vector((0.48, -0.02, 1.54))

    mochi_mat = make_anime_cel_mat("Poko_Mochi", base_color=(0.95, 0.98, 1.0, 1.0), shadow_tint=(0.76, 0.88, 0.98, 1.0), shadow_mix=0.55, rim_strength=0.28, rim_color=(0.45, 0.94, 1.0, 1.0))
    eye_mat = make_anime_cel_mat("Poko_Eye", base_color=(0.14, 0.30, 0.60, 1.0), unlit=True)
    hi_mat = make_anime_cel_mat("Poko_Hi", base_color=(1.0, 1.0, 1.0, 1.0), unlit=True, emit_strength=1.35)
    blush_mat = make_anime_cel_mat("Poko_Blush", base_color=(1.0, 0.68, 0.78, 1.0), unlit=True)

    def add_part(name, kind, loc, scale, rot=(0, 0, 0), mat=mochi_mat):
        bm = bmesh.new()
        if kind == "sphere":
            bmesh.ops.create_uvsphere(bm, u_segments=24, v_segments=16, radius=1.0)
        elif kind == "cone":
            bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=False, segments=16, radius1=1.0, radius2=0.12, depth=2.0)
        for f in bm.faces:
            f.smooth = True
        me = bpy.data.meshes.new(name + "M")
        bm.to_mesh(me)
        bm.free()
        o = bpy.data.objects.new(name, me)
        bpy.context.scene.collection.objects.link(o)
        o.location = Vector(loc)
        o.scale = Vector(scale)
        o.rotation_euler = Euler(rot)
        o.data.materials.append(mat)
        o.parent = poko_root
        return o

    add_part("Poko_Body", "sphere", (0, 0, 0), (0.092, 0.080, 0.076), mat=mochi_mat)
    for s in (-1.0, 1.0):
        add_part(f"Poko_Ear_{s}", "cone", (s * 0.055, 0.0, 0.066), (0.027, 0.023, 0.031), (0.0, s * 0.34, 0.0), mochi_mat)
        add_part(f"Poko_EarIn_{s}", "cone", (s * 0.054, 0.012, 0.064), (0.014, 0.009, 0.019), (0.0, s * 0.34, 0.0), cyan_led_mat)
        add_part(f"Poko_Paw_{s}", "sphere", (s * 0.070, 0.036, -0.026), (0.021, 0.021, 0.017), mat=mochi_mat)
        add_part(f"Poko_Eye_{s}", "sphere", (s * 0.033, 0.072, 0.010), (0.013, 0.008, 0.017), mat=eye_mat)
        add_part(f"Poko_Hi_{s}", "sphere", (s * 0.030, 0.078, 0.016), (0.005, 0.004, 0.006), mat=hi_mat)
        add_part(f"Poko_Blush_{s}", "sphere", (s * 0.052, 0.066, -0.008), (0.014, 0.006, 0.008), mat=blush_mat)

    cd = bpy.data.curves.new("Poko_MouthC", "CURVE")
    cd.dimensions = "3D"
    cd.bevel_depth = 0.0024
    sp = cd.splines.new("POLY")
    mpts = [(-0.016, 0.079, -0.006), (-0.009, 0.081, -0.013), (0.0, 0.081, -0.005), (0.009, 0.081, -0.013), (0.016, 0.079, -0.006)]
    sp.points.add(len(mpts) - 1)
    for i, pt in enumerate(mpts):
        sp.points[i].co = (pt[0], pt[1], pt[2], 1.0)
    mo = bpy.data.objects.new("Poko_Mouth", cd)
    bpy.context.scene.collection.objects.link(mo)
    mo.data.materials.append(eye_mat)
    mo.parent = poko_root

    bpy.context.view_layer.update()
    mat_w = poko_root.matrix_world.copy()
    poko_root.parent = arm_obj
    poko_root.parent_type = "BONE"
    poko_root.parent_bone = "Luna_Poko_Bob"
    poko_root.matrix_world = mat_w
    return poko_root


# ==============================================================================
# 7. BALANCED STUDIO LIGHTING, CYCLORAMA STAGE & BLENDER 5.3 BLOOM
# ==============================================================================
def build_studio_stage_and_lights(cyan_led_mat):
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    scene.eevee.taa_render_samples = 28
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = -0.04

    world = bpy.data.worlds.new("LunaV5_StudioWorld")
    scene.world = world
    nt = world.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Color"].default_value = (0.14, 0.16, 0.25, 1.0)
    bg.inputs["Strength"].default_value = 0.85
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])

    # Infinite radial-fade cyclorama studio floor at Z=0.000
    bpy.ops.mesh.primitive_circle_add(vertices=64, radius=7.0, fill_type="NGON", location=(0.0, 0.0, -0.002))
    floor = bpy.context.active_object
    floor.name = "Stage_Cyclorama"
    fmat = bpy.data.materials.new("Stage_CycloMat")
    fnt = fmat.node_tree
    fnt.nodes.clear()
    fout = fnt.nodes.new("ShaderNodeOutputMaterial")
    tc = fnt.nodes.new("ShaderNodeTexCoord")
    vlen = fnt.nodes.new("ShaderNodeVectorMath")
    vlen.operation = "LENGTH"
    fnt.links.new(tc.outputs["Object"], vlen.inputs[0])
    cr = fnt.nodes.new("ShaderNodeValToRGB")
    cr.color_ramp.elements[0].position = 0.12
    cr.color_ramp.elements[0].color = (1.0, 1.0, 1.0, 1.0)
    cr.color_ramp.elements[1].position = 0.52
    cr.color_ramp.elements[1].color = (0.0, 0.0, 0.0, 1.0)
    fnt.links.new(vlen.outputs["Value"], cr.inputs["Fac"])
    bsdf = fnt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Base Color"].default_value = (0.13, 0.15, 0.24, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.72
    trans = fnt.nodes.new("ShaderNodeBsdfTransparent")
    mix_s = fnt.nodes.new("ShaderNodeMixShader")
    fnt.links.new(cr.outputs["Color"], mix_s.inputs["Fac"])
    fnt.links.new(trans.outputs["BSDF"], mix_s.inputs[1])
    fnt.links.new(bsdf.outputs["BSDF"], mix_s.inputs[2])
    fnt.links.new(mix_s.outputs["Shader"], fout.inputs["Surface"])
    floor.data.materials.append(fmat)

    bpy.ops.mesh.primitive_cylinder_add(vertices=64, radius=0.52, depth=0.036, location=(0.0, 0.0, -0.018))
    pod = bpy.context.active_object
    pod.name = "Stage_Podium"
    pod.data.materials.append(make_anime_cel_mat("Stage_PodiumMat", base_color=(0.12, 0.13, 0.22, 1.0), shadow_tint=(0.08, 0.09, 0.16, 1.0), rim_strength=0.14))

    bpy.ops.mesh.primitive_torus_add(major_segments=64, minor_segments=16, major_radius=0.505, minor_radius=0.0055, location=(0.0, 0.0, 0.001))
    ring = bpy.context.active_object
    ring.name = "Stage_NeonRing"
    ring.data.materials.append(cyan_led_mat)

    for i, loc in enumerate([(0.60, 0.05, 1.56), (-0.54, 0.02, 1.38), (0.58, -0.08, 1.18), (-0.48, 0.10, 1.66)]):
        bm_s = bmesh.new()
        bmesh.ops.create_icosphere(bm_s, subdivisions=1, radius=0.013)
        for v in bm_s.verts:
            v.co.z *= 1.8
            v.co.x *= 0.65
            v.co.y *= 0.65
        me_s = bpy.data.meshes.new(f"Sparkle_{i}M")
        bm_s.to_mesh(me_s)
        bm_s.free()
        so = bpy.data.objects.new(f"Sparkle_{i}", me_s)
        bpy.context.scene.collection.objects.link(so)
        so.location = Vector(loc)
        so.data.materials.append(cyan_led_mat)

    def add_light(name, ltype, energy, loc, tgt, size=1.5, color=(1.0, 0.99, 0.98)):
        ld = bpy.data.lights.new(name, ltype)
        ld.energy = energy
        ld.color = color
        if ltype == "AREA":
            ld.size = size
        lo = bpy.data.objects.new(name, ld)
        scene.collection.objects.link(lo)
        lo.location = Vector(loc)
        lo.rotation_euler = (Vector(tgt) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
        return lo

    # Balanced anime studio lighting (rich contrast, zero blown-out white clipping!)
    add_light("Key_Sun", "SUN", 1.75, (1.1, 2.2, 2.4), (0.0, 0.0, 1.1), color=(1.0, 0.98, 0.96))
    add_light("Fill_Area", "AREA", 26.0, (-2.0, 2.0, 1.4), (0.0, 0.0, 1.0), size=2.4, color=(0.86, 0.90, 1.0))
    add_light("Rim_Area", "AREA", 65.0, (0.4, -2.2, 1.9), (0.0, 0.0, 1.15), size=1.8, color=(0.70, 0.92, 1.0))

    try:
        ng = bpy.data.node_groups.new("LunaV5_Bloom", "CompositorNodeTree")
        ng.interface.new_socket("Image", in_out="INPUT", socket_type="NodeSocketColor")
        ng.interface.new_socket("Image", in_out="OUTPUT", socket_type="NodeSocketColor")
        gi = ng.nodes.new("NodeGroupInput")
        go = ng.nodes.new("NodeGroupOutput")
        glare = ng.nodes.new("CompositorNodeGlare")
        glare.inputs["Type"].default_value = "Bloom"
        glare.inputs["Quality"].default_value = "High"
        glare.inputs["Threshold"].default_value = 1.25
        glare.inputs["Strength"].default_value = 0.24
        glare.inputs["Size"].default_value = 0.58
        ng.links.new(gi.outputs["Image"], glare.inputs["Image"])
        ng.links.new(glare.outputs["Image"], go.inputs["Image"])
        eff = scene.compositor_effects.new("StarlightBloom")
        eff.node_group = ng
    except Exception as e:
        print(f"BLOOM_WARN: {e}")


# ==============================================================================
# 8. MASTER V5.2 ASSEMBLY & 6-PANEL A-POSE AUDIT RENDERER
# ==============================================================================
def build_luna_v5():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    tmp = BASE_VRM.with_suffix(".build_tmp.glb")
    shutil.copy(BASE_VRM, tmp)
    bpy.ops.import_scene.gltf(filepath=str(tmp))
    tmp.unlink(missing_ok=True)

    arm_obj = next(o for o in bpy.data.objects if o.type == "ARMATURE")
    arm_obj.name = "Luna_V5_Rig"
    face_obj = bpy.data.objects["Face"]
    body_obj = bpy.data.objects["Body"]

    for rm_name in ("Hair001", "Icosphere"):
        o = bpy.data.objects.get(rm_name)
        if o:
            bpy.data.objects.remove(o, do_unlink=True)

    # Remove Shino's brown loafers, old tiny neck ribbon, hidden short blouse sleeves/hem,
    # AND hidden skin upper/forearm polygons strictly inside the opaque long bomber sleeves (standard game-engine culling!)
    rm_mis = {i for i, m in enumerate(body_obj.data.materials) if m and ("Shoes" in m.name or "AccessoryNeck" in m.name)}
    top_mi = next((i for i, m in enumerate(body_obj.data.materials) if m and "Tops" in m.name), None)
    skin_mi = next((i for i, m in enumerate(body_obj.data.materials) if m and "Body_00_SKIN" in m.name), None)
    bm = bmesh.new()
    bm.from_mesh(body_obj.data)
    rm_faces = []
    for f in bm.faces:
        if f.material_index in rm_mis:
            rm_faces.append(f)
        elif f.material_index == top_mi:
            c = f.calc_center_median()
            if abs(c.x) > 0.138 or c.z < 0.985:
                rm_faces.append(f)
        elif f.material_index == skin_mi:
            c = f.calc_center_median()
            # Cull ONLY arm skin strictly hidden inside opaque bomber sleeves (|X| in [0.165..0.468], Z > 1.18 -> keeps bare off-shoulder + wrists + hands 100% intact!)
            if 0.165 < abs(c.x) < 0.468 and c.z > 1.18:
                rm_faces.append(f)
    bmesh.ops.delete(bm, geom=rm_faces, context="FACES")
    # Keep front of white sailor blouse 100% untouched (NEVER clips into dark chest/skirt underneath!);
    # only tuck strictly rear-back blouse verts (y < -0.02) by 3% inside the bomber jacket!
    if top_mi is not None:
        top_verts = {v for f in bm.faces if f.material_index == top_mi for v in f.verts}
        for v in top_verts:
            if 0.985 < v.co.z < 1.30 and v.co.y < -0.02:
                v.co.x *= 0.96
                v.co.y = 0.015 + (v.co.y - 0.015) * 0.95
    bm.to_mesh(body_obj.data)
    bm.free()
    print(f"CLEANED_BASE_MESH: removed {len(rm_faces)} shoe/old-bow/blouse-sleeve/inner-arm-skin faces")

    # Unified Studio Anime NPR Materials
    mat_face = make_anime_cel_mat("Luna_FaceSkin", image=load_tex("luna_v5_face.png"), shadow_tint=(0.94, 0.85, 0.88, 1.0), shadow_mix=0.40, ramp_pos=(0.30, 0.55), rim_strength=0.05)
    mat_body = make_anime_cel_mat("Luna_BodySkin", image=load_tex("luna_v5_body.png"), shadow_tint=(0.86, 0.83, 0.92, 1.0), shadow_mix=0.58, ramp_pos=(0.35, 0.56), rim_strength=0.10)
    mat_iris = make_anime_cel_mat("Luna_EyeIris", image=load_tex("luna_v5_iris.png"), unlit=True, emit_strength=1.06, alpha_mode="BLEND")
    mat_ewh  = make_anime_cel_mat("Luna_EyeWhite", base_color=(0.98, 0.98, 1.0, 1.0), shadow_tint=(0.86, 0.86, 0.94, 1.0), shadow_mix=0.28, rim_strength=0.0)
    mat_ehi  = make_anime_cel_mat("Luna_EyeHi", image=load_tex("luna_v5_eye_highlight.png"), unlit=True, emit_strength=1.20, alpha_mode="BLEND")
    mat_elin = make_anime_cel_mat("Luna_Eyeline", image=load_tex("luna_v5_eyeline.png"), unlit=True, alpha_mode="BLEND")
    mat_elas = make_anime_cel_mat("Luna_Eyelash", image=load_tex("luna_v5_eyelash.png"), unlit=True, alpha_mode="BLEND")
    mat_brow = make_anime_cel_mat("Luna_Eyebrow", image=load_tex("luna_v5_eyebrow.png"), unlit=True, alpha_mode="BLEND")
    mat_mth  = make_anime_cel_mat("Luna_Mouth", base_color=(0.92, 0.52, 0.58, 1.0), shadow_tint=(0.74, 0.36, 0.44, 1.0), shadow_mix=0.48, rim_strength=0.0)
    mat_blse = make_anime_cel_mat("Luna_Blouse", image=load_tex("luna_v5_blouse.png"), shadow_tint=(0.82, 0.84, 0.95, 1.0), shadow_mix=0.58, rim_strength=0.08)
    mat_bow  = make_anime_cel_mat("Luna_SailorBow", base_color=(0.40, 0.88, 0.96, 1.0), shadow_tint=(0.50, 0.72, 0.92, 1.0), shadow_mix=0.72, rim_strength=0.16)
    mat_ctrm = make_anime_cel_mat("Luna_CyanTrim", base_color=(0.38, 0.90, 0.98, 1.0), shadow_tint=(0.48, 0.76, 0.92, 1.0), shadow_mix=0.55, rim_strength=0.12)
    mat_skrt = make_anime_cel_mat("Luna_PleatedSkirt", image=load_tex("luna_v5_skirt.png"), shadow_tint=(0.72, 0.72, 0.88, 1.0), shadow_mix=0.70, rim_strength=0.12)
    mat_sclp = make_anime_cel_mat("Luna_Scalp", image=load_tex("luna_v5_scalp.png"), shadow_tint=(0.84, 0.84, 0.95, 1.0), shadow_mix=0.48, rim_strength=0.08)
    mat_hair = make_anime_cel_mat("Luna_Hair", image=load_tex("luna_v5_hair_grad.png"), shadow_tint=(0.84, 0.82, 0.95, 1.0), shadow_mix=0.55, ramp_pos=(0.34, 0.56), rim_strength=0.14, rim_color=(0.88, 0.96, 1.0, 1.0))

    mat_navy  = make_anime_cel_mat("Luna_JacketNavy", base_color=(0.16, 0.165, 0.27, 1.0), shadow_tint=(0.64, 0.64, 0.82, 1.0), shadow_mix=0.76, rim_strength=0.14, rim_color=(0.78, 0.84, 1.0, 1.0))
    mat_lav   = make_anime_cel_mat("Luna_PastelLav", base_color=(0.74, 0.65, 0.96, 1.0), shadow_tint=(0.66, 0.60, 0.88, 1.0), shadow_mix=0.68, rim_strength=0.12)
    mat_zip   = make_anime_cel_mat("Luna_ZipperWhite", base_color=(0.88, 0.90, 0.97, 1.0), shadow_tint=(0.72, 0.74, 0.88, 1.0), shadow_mix=0.45, rim_strength=0.08)
    mat_belt  = make_anime_cel_mat("Luna_CyberBelt", base_color=(0.62, 0.78, 0.98, 1.0), shadow_tint=(0.56, 0.68, 0.90, 1.0), shadow_mix=0.68, rim_strength=0.18)
    mat_gold  = make_anime_cel_mat("Luna_StarGold", base_color=(0.98, 0.82, 0.34, 1.0), shadow_tint=(0.80, 0.58, 0.22, 1.0), shadow_mix=0.72, rim_strength=0.22, rim_color=(1.0, 0.96, 0.78, 1.0))
    mat_white = make_anime_cel_mat("Luna_TechWhite", base_color=(0.94, 0.95, 0.99, 1.0), shadow_tint=(0.78, 0.80, 0.92, 1.0), shadow_mix=0.62, rim_strength=0.12)
    mat_metal = make_anime_cel_mat("Luna_MetalSilver", base_color=(0.76, 0.80, 0.90, 1.0), shadow_tint=(0.56, 0.60, 0.76, 1.0), shadow_mix=0.72, rim_strength=0.22)
    # Crisp saturated cyan LED (glows rich cyan, NOT washed-out pure white!)
    mat_cled  = make_anime_cel_mat("Luna_CyanLED", base_color=(0.20, 0.90, 1.0, 1.0), unlit=True, emit_strength=1.95)
    mat_outl  = make_outline_mat("Luna_AnimeOutline", color=(0.17, 0.14, 0.29, 1.0))
    # Soft mid-lavender hair outline (Genshin/Hololive secret for silky non-spiky silver hair!)
    mat_houtl = make_outline_mat("Luna_HairOutline", color=(0.54, 0.51, 0.72, 1.0))

    for i, m in enumerate(face_obj.data.materials):
        if not m:
            continue
        nm = m.name
        if "Face_00_SKIN" in nm: face_obj.data.materials[i] = mat_face
        elif "EyeIris" in nm: face_obj.data.materials[i] = mat_iris
        elif "EyeWhite" in nm: face_obj.data.materials[i] = mat_ewh
        elif "EyeHighlight" in nm or "EyeExtra" in nm: face_obj.data.materials[i] = mat_ehi
        elif "FaceEyeline" in nm: face_obj.data.materials[i] = mat_elin
        elif "FaceEyelash" in nm: face_obj.data.materials[i] = mat_elas
        elif "FaceBrow" in nm: face_obj.data.materials[i] = mat_brow
        elif "FaceMouth" in nm: face_obj.data.materials[i] = mat_mth

    for i, m in enumerate(body_obj.data.materials):
        if not m:
            continue
        nm = m.name
        if "Body_00_SKIN" in nm: body_obj.data.materials[i] = mat_body
        elif "Tops" in nm: body_obj.data.materials[i] = mat_blse
        elif "Bottoms" in nm: body_obj.data.materials[i] = mat_skrt
        elif "HairBack" in nm: body_obj.data.materials[i] = mat_sclp

    # Spherical Anime Face Normal Proxy (tracks J_Bip_C_Head, Face_00_SKIN ONLY!)
    bpy.ops.mesh.primitive_uv_sphere_add(segments=32, ring_count=20, radius=0.115, location=(0.0, 0.015, 1.485))
    proxy = bpy.context.active_object
    proxy.name = "_FaceNormalProxy"
    proxy.scale = Vector((1.0, 0.92, 1.12))
    bpy.ops.object.transform_apply(scale=True)
    proxy.data.polygons.foreach_set("use_smooth", [True] * len(proxy.data.polygons))
    proxy.hide_viewport = True
    proxy.hide_render = True
    mat_pw = proxy.matrix_world.copy()
    proxy.parent = arm_obj
    proxy.parent_type = "BONE"
    proxy.parent_bone = "J_Bip_C_Head"
    proxy.matrix_world = mat_pw

    fskin_mi = next(i for i, m in enumerate(face_obj.data.materials) if m == mat_face)
    fskin_verts = sorted({vi for p in face_obj.data.polygons if p.material_index == fskin_mi for vi in p.vertices})
    vg_fn = face_obj.vertex_groups.new(name="FaceSkinNormals")
    vg_fn.add(fskin_verts, 1.0, "REPLACE")
    dt_fn = face_obj.modifiers.new("AnimeFaceNormals", "DATA_TRANSFER")
    dt_fn.object = proxy
    dt_fn.vertex_group = "FaceSkinNormals"
    dt_fn.use_loop_data = True
    dt_fn.data_types_loops = {"CUSTOM_NORMAL"}
    dt_fn.loop_mapping = "POLYINTERP_NEAREST"
    dt_fn.mix_factor = 0.65

    build_luna_custom_hair(arm_obj, mat_hair, mat_houtl)
    build_bomber_jacket_and_sailor_collar(body_obj, arm_obj, mat_navy, mat_lav, mat_zip, mat_white, mat_ctrm, mat_bow, mat_gold, mat_outl)
    build_skirt_details(body_obj, arm_obj, mat_lav, mat_belt, mat_gold, mat_outl)
    build_platform_boots(body_obj, arm_obj, mat_white, mat_navy, mat_cled, mat_metal, mat_outl)
    build_headphones_and_stars(arm_obj, mat_white, mat_navy, mat_cled, mat_outl)
    build_poko_mascot(arm_obj, mat_cled)
    build_studio_stage_and_lights(mat_cled)

    bpy.ops.file.pack_all()
    bpy.ops.wm.save_as_mainfile(filepath=str(OUT_BLEND))
    print(f"SAVED_LUNA_V5_BASE_BLEND: {OUT_BLEND}")
    return arm_obj, face_obj


def render_v5_static_audit(arm_obj, face_obj, out_sheet: Path):
    """Pose Luna into a charming real VRMA relaxed pose (`Relax.vrma` frame 20) + cute smile,
    then render a 6-panel ruthless audit (Front, Face Front, 90-deg Side Face, 90-deg Side Full, Inner Legs, Back)!
    """
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import v5_vrma_retarget as vr

    vrm_map = vr.get_vrm_humanoid_map(BASE_VRM)
    clip_rel = vr.sample_vrma_world_deltas(V5_DIR / "vrma" / "Relax.vrma", 1, 30, True)
    vr.apply_world_deltas_to_vrm_armature(arm_obj, vrm_map, clip_rel, frame_offset=1, keyframe=True)
    bpy.context.scene.frame_set(15)
    if face_obj.data.shape_keys:
        face_obj.data.shape_keys.key_blocks[1 + 1].value = 0.42  # Cute gentle anime smile (Fun)
    bpy.context.view_layer.update()

    scene = bpy.context.scene
    cd = bpy.data.cameras.new("AuditCam")
    cam = bpy.data.objects.new("AuditCam", cd)
    scene.collection.objects.link(cam)
    scene.camera = cam
    scene.render.resolution_x = 640
    scene.render.resolution_y = 640
    scene.eevee.taa_render_samples = 22

    def aim(pos, tgt, lens=55.0):
        cam.location = Vector(pos)
        cam.rotation_euler = (Vector(tgt) - Vector(pos)).to_track_quat("-Z", "Y").to_euler()
        cd.lens = lens

    tmp_dir = V5_DIR / "renders" / "_v5_static_audit"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    panels = [
        ("01_front",      (0.0,  2.55, 0.96), (0.0, 0.0, 0.88), 52.0),
        ("02_face_front", (0.0,  0.86, 1.50), (0.0, 0.02, 1.49), 80.0),
        ("03_side_face",  (-0.82, 0.06, 1.50), (0.0, 0.02, 1.49), 80.0),
        ("04_side_full",  (-2.50, 0.05, 0.94), (0.0, 0.0, 0.88), 52.0),
        ("05_inner_legs", (0.28, 1.55, 0.52), (0.0, 0.0, 0.48), 58.0),
        ("06_back",       (0.0, -2.55, 0.96), (0.0, 0.0, 0.88), 52.0),
    ]
    pw, ph, pad = 640, 640, 12
    sw, sh = pw * 3 + pad * 4, ph * 2 + pad * 3
    canvas = np.zeros((sh, sw, 4), dtype=np.float32)
    canvas[:, :, :3] = 0.10
    canvas[:, :, 3] = 1.0
    for idx, (nm, pos, tgt, lens) in enumerate(panels):
        aim(pos, tgt, lens)
        out = tmp_dir / f"{nm}.png"
        scene.render.filepath = str(out)
        bpy.ops.render.render(write_still=True)
        im = bpy.data.images.load(str(out))
        arr = np.empty(pw * ph * 4, dtype=np.float32)
        im.pixels.foreach_get(arr)
        bpy.data.images.remove(im)
        arr = arr.reshape((ph, pw, 4))
        row = 1 - (idx // 3)
        col = idx % 3
        x0 = pad + col * (pw + pad)
        y0 = pad + row * (ph + pad)
        canvas[y0:y0 + ph, x0:x0 + pw] = arr

    res_im = bpy.data.images.new("V5StaticAudit", width=sw, height=sh, alpha=True)
    res_im.pixels.foreach_set(canvas.ravel())
    res_im.filepath_raw = str(out_sheet)
    res_im.file_format = "PNG"
    res_im.save()
    print(f"V5_STATIC_AUDIT_SAVED: {out_sheet}")


if __name__ == "__main__":
    import sys
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", type=Path, default=V5_DIR)
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    args = ap.parse_args(argv)
    V5_DIR = args.work_dir
    BASE_VRM = V5_DIR / "base" / "Sendagaya_Shino.vrm"
    TEX_DIR = V5_DIR / "textures"
    OUT_BLEND = V5_DIR / "luna_vtuber_v5_base.blend"
    (V5_DIR / "renders").mkdir(parents=True, exist_ok=True)
    arm, face = build_luna_v5()
    render_v5_static_audit(arm, face, V5_DIR / "renders" / "01_v5_static_6panel_audit.png")
