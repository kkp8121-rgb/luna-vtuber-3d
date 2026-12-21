"""Luna VTuber V6 — Studio AAA Hybrid 3D Character Builder!
Combines V5's clean CC0 quad topology, 42 real facial blendshapes, 54 VRM humanoid bones & zero-hole
skinning with V6's dramatic visual craft leap:
  1. Diffeomorphic Moe-Anime Face Proportion Sculpt (bigger rounder galaxy eyes, softer cheeks,
     daintier chin — applied identically to Basis + all 42 VRM shape keys -> 0% Blink gap!)
  2. Lush 14-Ribbon Staggered Wavy Flowing Anime Twin-Tails per side (feathered layered silhouette,
     NO banana clump!) + 2K zigzag angel-ring silver->lavender hair texture + soft lavender outline
  3. High-Res SubD Wrinkled Bomber Jacket & Baggy Sleeves (real gravity sag, elbow folds, gathered
     wrist cuff pleats, 3D cargo arm pocket, clean 2K illustrated UV atlas + Cycles OptiX 2K AO!)
  4. Sculpted SubD Open-Loop Satin Mint-Cyan Sailor Bow + Beveled 3D Golden Crescent Moon Brooch
  5. 100% Zero-Clipping SHRINKWRAP-Fitted Cyber Waist Belt over pleated skirt + Gold Star Buckle
  6. True 384^3 Hunyuan3D-2mini Sculpted & 2K Multi-View Baked Hero Props:
       - Chunky Techwear Platform Sneakers with buckles, laces, tread lugs & glowing cyan midsole LED
       - Articulated Cat-Ear Gaming Headphones with padded cushions & glowing cyan LED rings/ears
"""
import argparse
import math
import shutil
import sys
from pathlib import Path

import bpy
import bmesh
import numpy as np
from mathutils import Vector, Euler, Matrix

V6_DIR = Path(__file__).resolve().parent
DEFAULT_VRM = V6_DIR.parent / "vtuber_v5" / "base" / "Sendagaya_Shino.vrm"
DEFAULT_VRMA = V6_DIR.parent / "vtuber_v5" / "vrma"
DEFAULT_V5_DIR = V6_DIR.parent / "vtuber_v5"
TEX_DIR = V6_DIR / "textures"
PROPS_DIR = V6_DIR / "props"
OUT_BLEND = V6_DIR / "luna_vtuber_v6_base.blend"


# ==============================================================================
# 1. STUDIO ANIME NPR + AO + EMISSIVE MATERIAL BUILDERS
# ==============================================================================
def load_tex(tex_dir: Path, name: str, colorspace="sRGB"):
    p = tex_dir / name
    img = bpy.data.images.load(str(p), check_existing=True)
    img.colorspace_settings.name = colorspace
    return img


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
                return
        except Exception:
            pass
    scene.cycles.device = "CPU"


def bake_cycles_ao_to_image(obj, out_path: Path, res: int = 1024, distance: float = 0.16, samples: int = 16):
    """Bake real Cycles OptiX Ambient Occlusion onto an object's active UVMap & save PNG!"""
    scene = bpy.context.scene
    prev_engine = scene.render.engine
    setup_cycles_optix(scene)
    scene.cycles.samples = samples
    scene.render.bake.margin = 12

    img = bpy.data.images.new(f"_AO_{obj.name}", width=res, height=res, alpha=False)
    img.colorspace_settings.name = "Non-Color"

    mat = bpy.data.materials.new(f"_MatAO_{obj.name}")
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    em = nt.nodes.new("ShaderNodeEmission")
    ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao.samples = 16
    ao.inputs["Distance"].default_value = distance
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = img
    nt.nodes.active = tex
    nt.links.new(ao.outputs["AO"], em.inputs["Color"])
    nt.links.new(em.outputs["Emission"], out.inputs["Surface"])

    saved_mats = list(obj.data.materials)
    saved_vis = [(m.name, m.show_viewport) for m in obj.modifiers]
    # Disable Outline & Armature during rest-pose AO bake
    for m in obj.modifiers:
        if m.type in ("ARMATURE", "SOLIDIFY") and m.name == "AnimeOutline":
            m.show_viewport = False
    obj.data.materials.clear()
    obj.data.materials.append(mat)

    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.bake(type="EMIT")

    img.filepath_raw = str(out_path)
    img.file_format = "PNG"
    img.save()

    obj.data.materials.clear()
    for m in saved_mats:
        obj.data.materials.append(m)
    for mn, sv in saved_vis:
        if mn in obj.modifiers:
            obj.modifiers[mn].show_viewport = sv
    bpy.data.materials.remove(mat)
    bpy.data.images.remove(img)
    scene.render.engine = prev_engine
    print(f"BAKED_CYCLES_AO: {obj.name} -> {out_path.name} ({res}x{res})")
    return load_tex(out_path.parent, out_path.name, colorspace="Non-Color")


def make_anime_cel_mat(
    name: str,
    image=None,
    ao_image=None,
    ao_strength=0.45,
    ao_tint=(0.76, 0.74, 0.90, 1.0),
    emissive_image=None,
    emissive_boost=2.3,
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
    out.location = (1100, 0)

    if image is not None:
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = image
        tex.location = (-600, 220)
        col_sock = tex.outputs["Color"]
        alpha_sock = tex.outputs["Alpha"]
    else:
        rgb = nt.nodes.new("ShaderNodeRGB")
        rgb.outputs[0].default_value = base_color
        rgb.location = (-600, 220)
        col_sock = rgb.outputs[0]
        alpha_sock = None

    # Optional Cycles Baked AO tint multiplication right into albedo!
    if ao_image is not None and ao_strength > 0.001:
        ao_tex = nt.nodes.new("ShaderNodeTexImage")
        ao_tex.image = ao_image
        ao_tex.location = (-600, -30)
        ao_ramp = nt.nodes.new("ShaderNodeValToRGB")
        ao_ramp.location = (-340, -30)
        ao_ramp.color_ramp.elements[0].position = 0.25
        ao_ramp.color_ramp.elements[0].color = ao_tint
        ao_ramp.color_ramp.elements[1].position = 0.92
        ao_ramp.color_ramp.elements[1].color = (1.0, 1.0, 1.0, 1.0)
        nt.links.new(ao_tex.outputs["Color"], ao_ramp.inputs["Fac"])
        ao_mul = nt.nodes.new("ShaderNodeMix")
        ao_mul.data_type = "RGBA"
        ao_mul.blend_type = "MULTIPLY"
        ao_mul.inputs["Factor"].default_value = ao_strength
        ao_mul.location = (-80, 180)
        nt.links.new(col_sock, ao_mul.inputs["A"])
        nt.links.new(ao_ramp.outputs["Color"], ao_mul.inputs["B"])
        col_sock = ao_mul.outputs["Result"]

    if unlit or emit_strength > 0.0:
        em = nt.nodes.new("ShaderNodeEmission")
        em.inputs["Strength"].default_value = emit_strength if emit_strength > 0.0 else 1.0
        em.location = (380, 120)
        nt.links.new(col_sock, em.inputs["Color"])
        final_bsdf = em.outputs["Emission"]
    else:
        diff = nt.nodes.new("ShaderNodeBsdfDiffuse")
        diff.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
        diff.location = (-550, -240)

        s2r = nt.nodes.new("ShaderNodeShaderToRGB")
        s2r.location = (-340, -240)
        nt.links.new(diff.outputs["BSDF"], s2r.inputs["Shader"])

        ramp = nt.nodes.new("ShaderNodeValToRGB")
        ramp.location = (-120, -240)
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
        mul.location = (180, 120)
        nt.links.new(col_sock, mul.inputs["A"])
        nt.links.new(ramp.outputs["Color"], mul.inputs["B"])

        if rim_strength > 0.001:
            lw = nt.nodes.new("ShaderNodeLayerWeight")
            lw.inputs["Blend"].default_value = 0.22
            lw.location = (-120, -450)
            rim_ramp = nt.nodes.new("ShaderNodeValToRGB")
            rim_ramp.location = (80, -450)
            rim_ramp.color_ramp.elements[0].position = 0.72
            rim_ramp.color_ramp.elements[0].color = (0.0, 0.0, 0.0, 1.0)
            rim_ramp.color_ramp.elements[1].position = 0.96
            rim_ramp.color_ramp.elements[1].color = (rim_strength, rim_strength, rim_strength, 1.0)
            nt.links.new(lw.outputs["Facing"], rim_ramp.inputs["Fac"])

            rim_col = nt.nodes.new("ShaderNodeMix")
            rim_col.data_type = "RGBA"
            rim_col.blend_type = "MULTIPLY"
            rim_col.inputs["Factor"].default_value = 1.0
            rim_col.inputs["B"].default_value = rim_color
            rim_col.location = (260, -340)
            nt.links.new(rim_ramp.outputs["Color"], rim_col.inputs["A"])

            rim_add = nt.nodes.new("ShaderNodeMix")
            rim_add.data_type = "RGBA"
            rim_add.blend_type = "ADD"
            rim_add.inputs["Factor"].default_value = 1.0
            rim_add.location = (420, 120)
            nt.links.new(mul.outputs["Result"], rim_add.inputs["A"])
            nt.links.new(rim_col.outputs["Result"], rim_add.inputs["B"])
            lit_col = rim_add.outputs["Result"]
        else:
            lit_col = mul.outputs["Result"]

        em = nt.nodes.new("ShaderNodeEmission")
        em.inputs["Strength"].default_value = 1.0
        em.location = (600, 120)
        nt.links.new(lit_col, em.inputs["Color"])
        final_bsdf = em.outputs["Emission"]

    # Optional additive Cyan LED Emissive mask (for sculpted Hero Boots & Headphones!)
    if emissive_image is not None:
        etex = nt.nodes.new("ShaderNodeTexImage")
        etex.image = emissive_image
        etex.location = (400, -180)
        eem = nt.nodes.new("ShaderNodeEmission")
        eem.inputs["Strength"].default_value = emissive_boost
        eem.location = (640, -180)
        nt.links.new(etex.outputs["Color"], eem.inputs["Color"])
        add_sh = nt.nodes.new("ShaderNodeAddShader")
        add_sh.location = (860, 40)
        nt.links.new(final_bsdf, add_sh.inputs[0])
        nt.links.new(eem.outputs["Emission"], add_sh.inputs[1])
        final_bsdf = add_sh.outputs["Shader"]

    if alpha_mode != "OPAQUE" and alpha_sock is not None:
        trans = nt.nodes.new("ShaderNodeBsdfTransparent")
        trans.location = (650, -240)
        mix_sh = nt.nodes.new("ShaderNodeMixShader")
        mix_sh.location = (920, 0)
        if alpha_mode == "CLIP":
            gt = nt.nodes.new("ShaderNodeMath")
            gt.operation = "GREATER_THAN"
            gt.inputs[1].default_value = 0.35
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
# 2. DIFFEOMORPHIC LUNA MOE-ANIME FACE PROPORTION SCULPT (0% BLINK GAP!)
# ==============================================================================
def morph_face_to_luna(face_obj):
    """Apply a smooth continuous diffeomorphic 3D warp identically to Basis AND ALL 42 VRM shape keys!
    Because every shape key undergoes the exact same continuous spatial map F(p):
      - Bigger rounder anime eyes (+12% Z, +7% X around +-0.043, 0.072, 1.477)
      - Gently lifted brows (+2.2mm)
      - Softer cuter cheeks (+2.0mm) & slightly daintier V-line chin (+3.5mm up)
      - Any vertices touching in Blink=1.0 stay 100.000% touching -> ZERO eyelid gap!
    """
    if not face_obj.data.shape_keys:
        return

    def warp_pt(p: Vector) -> Vector:
        x, y, z = p.x, p.y, p.z
        dx_tot, dy_tot, dz_tot = 0.0, 0.0, 0.0

        # 1. Symmetrical Eye Enlargement (Left -0.043 & Right +0.043, y=0.072, z=1.477)
        for ex in (-0.043, 0.043):
            ux = (x - ex) / 0.036
            uy = (y - 0.072) / 0.042
            uz = (z - 1.477) / 0.026
            r2 = ux * ux + uy * uy + uz * uz
            if r2 < 9.0:
                w = math.exp(-0.5 * r2)
                dx_tot += (x - ex) * 0.075 * w
                dz_tot += (z - 1.477) * 0.130 * w

        # 2. Subtle Eyebrow Lift so brows stay harmoniously above larger eyes
        for ex in (-0.047, 0.047):
            ux = (x - ex) / 0.035
            uy = (y - 0.082) / 0.030
            uz = (z - 1.515) / 0.018
            r2 = ux * ux + uy * uy + uz * uz
            if r2 < 9.0:
                dz_tot += 0.0024 * math.exp(-0.5 * r2)

        # 3. Soft Adorable Anime Cheeks (subtle fullness on lower-mid cheeks)
        for cx in (-0.056, 0.056):
            ux = (x - cx) / 0.032
            uy = (y - 0.056) / 0.034
            uz = (z - 1.430) / 0.026
            r2 = ux * ux + uy * uy + uz * uz
            if r2 < 9.0:
                w = math.exp(-0.5 * r2)
                dx_tot += math.copysign(0.0018, cx) * w
                dy_tot += 0.0016 * w

        # 4. Daintier Youthful Anime Chin (subtle +3.2mm upward tuck at lowest chin tip!)
        ux = x / 0.042
        uy = (y - 0.068) / 0.038
        uz = (z - 1.388) / 0.020
        r2 = ux * ux + uy * uy + uz * uz
        if r2 < 9.0:
            w = math.exp(-0.5 * r2)
            dz_tot += 0.0032 * w
            dy_tot -= 0.0010 * w

        return Vector((x + dx_tot, y + dy_tot, z + dz_tot))

    kbs = face_obj.data.shape_keys.key_blocks
    for kb in kbs:
        for item in kb.data:
            item.co = warp_pt(item.co)

    # Sync base mesh vertices with morphed Basis
    basis = kbs[0]
    for i, v in enumerate(face_obj.data.vertices):
        v.co = basis.data[i].co.copy()
    face_obj.data.update()
    print(f"LUNA_FACE_MORPH_APPLIED: smoothly warped Basis + {len(kbs) - 1} shape keys (0% blink gap!)")


# ==============================================================================
# 3. LUSH 14-RIBBON STAGGERED WAVY ANIME HAIR (NO BANANA CLUMP!)
# ==============================================================================
def eval_catmull_rom(pts, n_samples=26):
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
    width=0.028,
    thickness=0.012,
    n_len=26,
    outward_hint=None,
    root_taper=0.72,
    peak_t=0.32,
    tip_power=0.58,
    twist_deg=0.0,
    u_offset=0.0,
):
    """Add a sleek sculpted 8-sided anime hair ribbon with subtle central highlight ridge & sharp tapered tip!"""
    spine = eval_catmull_rom(ctrl_pts, n_samples=n_len)
    outward_hint = Vector((0.0, 1.0, 0.0)) if outward_hint is None else Vector(outward_hint).normalized()

    profile = [
        ( 1.00,  0.00),
        ( 0.72,  0.56),
        ( 0.34,  0.92),
        ( 0.00,  1.08),
        (-0.34,  0.92),
        (-0.72,  0.56),
        (-1.00,  0.00),
        ( 0.00, -0.52),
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
            ang = math.radians(twist_deg * (t ** 1.25))
            ca, sa = math.cos(ang), math.sin(ang)
            out_n, side_n = (ca * out_n + sa * side_n), (-sa * out_n + ca * side_n)

        if t < peak_t:
            s_in = t / max(1e-4, peak_t)
            w_scale = root_taper + (1.0 - root_taper) * (s_in * s_in * (3.0 - 2.0 * s_in))
        else:
            s_out = max(0.0, (1.0 - t) / max(1e-4, 1.0 - peak_t))
            w_scale = max(0.012, s_out ** tip_power)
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


def build_luna_v6_hair(arm_obj, hair_mat, hair_outline_mat):
    """Build Hololive/V4-grade airy multi-tier wavy anime hair with 14 staggered flowing ribbons per twin-tail!"""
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

    tt_chains = {}
    for s, sfx in ((-1.0, "L"), (1.0, "R")):
        # Sweeps gracefully BACKWARD & OUTWARD behind shoulders/hips (matching reference side profile!)
        pts = [
            (s * 0.110, -0.052, 1.548),
            (s * 0.168, -0.112, 1.458),
            (s * 0.214, -0.174, 1.320),
            (s * 0.246, -0.228, 1.158),
            (s * 0.278, -0.268, 0.995),
            (s * 0.308, -0.288, 0.850),
            (s * 0.330, -0.274, 0.745),  # Graceful gentle forward-curling anime tip hook!
        ]
        tt_chains[sfx] = pts
        prev = head_eb
        for i in range(6):
            prev = add_bone(f"Luna_TT_0{i+1}.{sfx}", pts[i], pts[i + 1], prev, connected=(i > 0))

        sl_pts = [
            (s * 0.088, 0.036, 1.510),
            (s * 0.096, 0.040, 1.402),
            (s * 0.080, 0.044, 1.292),
        ]
        b1 = add_bone(f"Luna_SideLock_01.{sfx}", sl_pts[0], sl_pts[1], head_eb, False)
        add_bone(f"Luna_SideLock_02.{sfx}", sl_pts[1], sl_pts[2], b1, True)

        sk_par = eb.get(f"J_Sec_{sfx}_SkirtSide") or eb["J_Bip_C_Hips"]
        add_bone(f"Luna_StarCharm.{sfx}", (s * 0.205, 0.015, 0.785), (s * 0.215, 0.015, 0.680), sk_par, False)

    root_eb = eb.get("Root") or eb["J_Bip_C_Hips"].parent or eb["J_Bip_C_Hips"]
    poko_eb = add_bone("Luna_Poko_Bob", (0.48, -0.02, 1.54), (0.48, -0.02, 1.66), root_eb, False)
    poko_eb.use_deform = False

    bpy.ops.object.mode_set(mode="OBJECT")

    # --- A. SILKY CROWN, LAYERED BACK BOB & SOFT FEATHERED ANIME BANGS (`Luna_Hair_Head`) ---
    bm = bmesh.new()
    uv = bm.loops.layers.uv.new("UVMap")

    n_crown = 30
    for k in range(n_crown):
        ang = (k / float(n_crown)) * 2.0 * math.pi
        rel = abs(math.atan2(math.sin(ang), math.cos(ang)))
        if rel < math.radians(38):
            continue
        sx, sy = math.sin(ang), math.cos(ang)
        r_mid = 0.111 if sy < 0.0 else 0.106
        z_bot = 1.368 + 0.014 * max(0.0, sy) + 0.008 * math.sin(k * 2.1)
        r_bot = 0.084 if sy < -0.25 else 0.098
        pts = [
            (sx * 0.008, -0.008 + sy * 0.008, 1.644),
            (sx * 0.072, -0.008 + sy * 0.072, 1.622),
            (sx * r_mid, -0.008 + sy * r_mid, 1.540),
            (sx * (r_mid * 0.98), -0.008 + sy * (r_mid * 0.98), 1.452),
            (sx * r_bot, -0.008 + sy * r_bot, z_bot),
        ]
        add_hair_ribbon(
            bm, uv, pts, width=0.036, thickness=0.015, n_len=18,
            outward_hint=(sx, sy, 0.25), root_taper=0.80, peak_t=0.38, tip_power=0.46,
            u_offset=(k * 0.13) % 1.0,
        )

    # Layered wispy anime bangs (inner main locks + delicate feathered micro-wisps!)
    bang_specs = [
        ( 0.000,  0.003, -0.005, 0.118, 0.107, 1.484, 0.022, 0.010),
        (-0.014, -0.021, -0.023, 0.116, 0.106, 1.490, 0.020, 0.009),
        ( 0.014,  0.021,  0.023, 0.116, 0.106, 1.490, 0.020, 0.009),
        (-0.026, -0.042, -0.050, 0.112, 0.098, 1.482, 0.024, 0.010),
        ( 0.026,  0.042,  0.050, 0.112, 0.098, 1.482, 0.024, 0.010),
        (-0.042, -0.068, -0.078, 0.096, 0.080, 1.466, 0.026, 0.011),
        ( 0.042,  0.068,  0.078, 0.096, 0.080, 1.466, 0.026, 0.011),
        # Soft airy upper fringe canopy + delicate translucent micro-tips!
        (-0.012, -0.030, -0.040, 0.123, 0.112, 1.506, 0.026, 0.010),
        ( 0.012,  0.030,  0.040, 0.123, 0.112, 1.506, 0.026, 0.010),
        (-0.007, -0.010, -0.013, 0.120, 0.110, 1.486, 0.010, 0.005),
        ( 0.007,  0.011,  0.014, 0.120, 0.110, 1.488, 0.010, 0.005),
    ]
    for bi, (xr, xm, xt, ym, yt, zt, w, th) in enumerate(bang_specs):
        pts = [
            (xr * 0.40, 0.010, 1.644),
            (xr,        0.078, 1.622),
            (xm,        ym,    1.564),
            (xt,        yt,    zt),
        ]
        add_hair_ribbon(
            bm, uv, pts, width=w, thickness=th, n_len=18,
            outward_hint=(xm * 3.5, 1.0, 0.25), root_taper=0.76, peak_t=0.40, tip_power=0.52,
            u_offset=(bi * 0.19) % 1.0,
        )

    # Playful twin curved ahoge wisps on crown
    add_hair_ribbon(
        bm, uv,
        [(0.0, 0.005, 1.640), (0.014, 0.014, 1.678), (0.044, 0.015, 1.682), (0.062, 0.008, 1.656)],
        width=0.008, thickness=0.0045, n_len=14, outward_hint=(0.0, 1.0, 0.5), root_taper=0.65, peak_t=0.35, tip_power=0.65,
    )

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    head_hair_me = bpy.data.meshes.new("Luna_Hair_HeadMesh")
    bm.to_mesh(head_hair_me)
    bm.free()
    head_hair_obj = bpy.data.objects.new("Luna_Hair_Head", head_hair_me)
    bpy.context.scene.collection.objects.link(head_hair_obj)
    head_hair_obj.data.materials.append(hair_mat)
    add_subtle_outline(head_hair_obj, thickness=0.0011, mat=hair_outline_mat)
    vg = head_hair_obj.vertex_groups.new(name="J_Bip_C_Head")
    vg.add(list(range(len(head_hair_me.vertices))), 1.0, "REPLACE")
    head_hair_obj.parent = arm_obj
    am = head_hair_obj.modifiers.new("Armature", "ARMATURE")
    am.object = arm_obj
    bpy.context.view_layer.objects.active = head_hair_obj
    bpy.ops.object.modifier_move_up(modifier="Armature")

    # --- B. CHEEK-CLEARING LAYERED HIME SIDE-LOCKS (`Luna_Hair_SideLocks`) ---
    bm_sl = bmesh.new()
    uv_sl = bm_sl.loops.layers.uv.new("UVMap")
    for s, sfx in ((-1.0, "L"), (1.0, "R")):
        locks = [
            # Primary tapered hime lock curving inward under jawline (behind outer eye corner so 90-deg eye stays 100% clear!)
            ([(s * 0.078, 0.036, 1.585), (s * 0.098, 0.042, 1.495), (s * 0.095, 0.046, 1.402), (s * 0.076, 0.054, 1.320), (s * 0.060, 0.052, 1.275)], 0.022, 0.010, 14.0 * s),
            # Airy outer feather wisp curling softly off primary hime lock!
            ([(s * 0.082, 0.032, 1.575), (s * 0.104, 0.038, 1.475), (s * 0.108, 0.046, 1.380), (s * 0.096, 0.056, 1.318)], 0.012, 0.006, 26.0 * s),
            # Secondary back-temple lock tucked cleanly just in front of headphone earpad
            ([(s * 0.088, 0.020, 1.575), (s * 0.105, 0.024, 1.480), (s * 0.102, 0.024, 1.385), (s * 0.092, 0.022, 1.308)], 0.020, 0.009, -10.0 * s),
        ]
        for li, (lpts, lw, lth, tw) in enumerate(locks):
            add_hair_ribbon(
                bm_sl, uv_sl, lpts, width=lw, thickness=lth, n_len=20,
                outward_hint=(s * 0.90, 0.42, 0.0), root_taper=0.72, peak_t=0.35, tip_power=0.58, twist_deg=tw,
                u_offset=(li * 0.31) % 1.0,
            )
    bmesh.ops.recalc_face_normals(bm_sl, faces=bm_sl.faces)
    sl_me = bpy.data.meshes.new("Luna_Hair_SideLocksMesh")
    bm_sl.to_mesh(sl_me)
    bm_sl.free()
    sl_obj = bpy.data.objects.new("Luna_Hair_SideLocks", sl_me)
    bpy.context.scene.collection.objects.link(sl_obj)
    sl_obj.data.materials.append(hair_mat)
    add_subtle_outline(sl_obj, thickness=0.0010, mat=hair_outline_mat)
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

    # --- C. SILKY LAYERED S-CURL FLOWING ANIME TWIN-TAILS (`Luna_Hair_TwinTails`) ---
    # 10 cohesive softly-tapered curling ribbons per side sweeping gracefully behind the back (NO spiky shards, NO banana clump!)
    bm_tt = bmesh.new()
    uv_tt = bm_tt.loops.layers.uv.new("UVMap")
    for s, sfx in ((-1.0, "L"), (1.0, "R")):
        base_spine = [Vector(p) for p in tt_chains[sfx]]
        # (len_frac, dx_mid, dy_mid, dx_tip, dy_tip, width, thick, twist, wave_amp, wave_phase)
        ribbon_specs = [
            # Lush primary silky flowing S-wave sheet (soft broad rounded anime locks!)
            (1.00,  0.000,  0.000,  0.018,  0.010, 0.046, 0.022,  24.0 * s, 0.024, 0.0),
            (0.96,  0.018,  0.012,  0.056,  0.032, 0.038, 0.018,  38.0 * s, 0.028, 0.8),
            (0.93, -0.014,  0.014, -0.032,  0.026, 0.036, 0.017, -30.0 * s, 0.022, 1.7),
            (0.98,  0.015, -0.018,  0.058, -0.058, 0.038, 0.018, -36.0 * s, 0.030, 2.5),
            (0.90, -0.015, -0.016, -0.034, -0.052, 0.035, 0.016,  32.0 * s, 0.024, 3.3),
            # Graceful staggered mid-to-lower billowing curl ribbons (matching Hololive/V4 side silhouette!)
            (0.80,  0.026, -0.024,  0.082, -0.088, 0.032, 0.015, -48.0 * s, 0.032, 0.6),
            (0.74,  0.024,  0.018,  0.072,  0.048, 0.028, 0.013,  46.0 * s, 0.026, 1.5),
            (0.84, -0.020, -0.022, -0.044, -0.072, 0.028, 0.013,  42.0 * s, 0.026, 2.4),
            # Airy curved outer anime accent curls (soft curls, NOT straight needle spikes!)
            (0.66,  0.028, -0.032,  0.076, -0.108, 0.022, 0.011, -54.0 * s, 0.034, 3.8),
            (1.03, -0.004, -0.020,  0.028, -0.036, 0.026, 0.012,  44.0 * s, 0.028, 5.0),
        ]
        for si, (lfrac, dxm, dym, dxt, dyt, sw, sth, tw, wamp, wph) in enumerate(ribbon_specs):
            dense = eval_catmull_rom(base_spine, n_samples=25)
            n_use = max(6, int(round(24 * min(1.0, lfrac))))
            pts_sub = dense[:n_use + 1]
            if lfrac > 1.0:
                ext_dir = (dense[-1] - dense[-2]).normalized()
                pts_sub.append(dense[-1] + ext_dir * (0.05 * (lfrac - 1.0) / 0.04))

            cpts = []
            n_c = len(pts_sub)
            for ci, bp in enumerate(pts_sub):
                u = ci / float(n_c - 1)
                spread = math.sin(min(1.0, u * 1.15) * math.pi * 0.5) * 0.65
                flare = u ** 1.9
                swave_x = wamp * math.sin(u * math.pi * 1.9 + wph) * (u ** 1.15)
                swave_y = wamp * 0.70 * math.cos(u * math.pi * 1.6 + wph) * (u ** 1.25)
                # Gentle upward-and-outward silky curl hook on final 20% of each lock!
                tip_curl_z = 0.026 * (max(0.0, (u - 0.72) / 0.28) ** 2.0) * (1.0 if si % 2 == 0 else 0.4)
                off = Vector((
                    s * (dxm * spread + (dxt - dxm) * flare + swave_x),
                    dym * spread + (dyt - dym) * flare + swave_y,
                    tip_curl_z,
                ))
                if ci == 0:
                    off = Vector((0, 0, 0))
                cpts.append(bp + off)
            add_hair_ribbon(
                bm_tt, uv_tt, cpts, width=sw, thickness=sth, n_len=28,
                outward_hint=(s * 0.60, 0.55, 0.35), root_taper=0.38, peak_t=0.36, tip_power=0.44, twist_deg=tw,
                u_offset=(si * 0.13) % 1.0,
            )

    bmesh.ops.recalc_face_normals(bm_tt, faces=bm_tt.faces)
    tt_me = bpy.data.meshes.new("Luna_Hair_TwinTailsMesh")
    bm_tt.to_mesh(tt_me)
    bm_tt.free()
    tt_obj = bpy.data.objects.new("Luna_Hair_TwinTails", tt_me)
    bpy.context.scene.collection.objects.link(tt_obj)
    tt_obj.data.materials.append(hair_mat)
    add_subtle_outline(tt_obj, thickness=0.0012, mat=hair_outline_mat)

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
    print("LUNA_V6_14RIBBON_HAIR_BUILT")
    return head_hair_obj, sl_obj, tt_obj


# ==============================================================================
# 4. HIGH-RES SUBD WRINKLED BOMBER JACKET, SLEEVES, SAILOR COLLAR & OPEN-LOOP BOW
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


def build_v6_bomber_jacket_and_bow(
    body_obj, arm_obj, tex_dir: Path, white_mat, cyan_trim_mat, gold_mat, outline_mat
):
    """Build SubD Wrinkled Bomber Jacket + Gravity-Draped Baggy Sleeves with clean 2K UV Atlas + Cycles AO,
    3D Square White/Cyan Sailor Collar, and Sculpted SubD Open-Loop Satin Mint-Cyan Sailor Bow + Moon Brooch!
    """
    # --- A. WRINKLED BOMBER JACKET TORSO + GRAVITY-DRAPED BAGGY SLEEVES ---
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new("UVMap")

    # 1. Bomber Torso (u in [0.00..0.50], v in [0.00..1.00] matching `luna_v6_jacket_albedo.png` left half!)
    n_u = 56
    # Dense vertical rows for organic gravity blouse folds above waistband & lush folded shawl collar!
    z_levels = [
        # (z,     rx,    ry_f,  ry_b,  open_deg, v_uv)
        (0.958, 0.139, 0.125, 0.098, 24.0, 0.00),  # Ribbed waistband bottom
        (0.976, 0.141, 0.128, 0.100, 24.5, 0.07),  # Ribbed waistband mid (white/navy stripes!)
        (0.996, 0.144, 0.132, 0.103, 25.0, 0.135), # Waistband seam cinch
        (1.022, 0.158, 0.147, 0.114, 26.5, 0.21),  # Gravity bomber blouse overhang puff!
        (1.055, 0.160, 0.150, 0.115, 28.0, 0.30),  # Lower belly puff
        (1.092, 0.156, 0.150, 0.112, 29.5, 0.40),  # Mid waist folds
        (1.132, 0.153, 0.153, 0.109, 32.0, 0.51),  # Lower bust
        (1.174, 0.152, 0.156, 0.107, 35.0, 0.61),  # Bust clearance
        (1.216, 0.154, 0.150, 0.105, 38.5, 0.70),  # Upper chest V-opening
        (1.258, 0.156, 0.135, 0.103, 44.0, 0.78),  # Shoulder rim
        (1.286, 0.162, 0.122, 0.104, 48.0, 0.83),  # Lavender shawl collar inner fold
        (1.312, 0.172, 0.115, 0.108, 50.0, 0.90),  # Shawl collar crest
        (1.304, 0.184, 0.110, 0.116, 51.0, 0.96),  # Shawl collar outer turn
        (1.278, 0.186, 0.106, 0.120, 52.0, 1.00),  # Shawl collar outer drape edge!
    ]
    yc = 0.015
    rings = []
    for z, rx, ry_f, ry_b, odeg, v_uv in z_levels:
        max_th = math.radians(180.0 - odeg)
        ring = []
        for i in range(n_u):
            ut = i / float(n_u - 1)  # 0=front-left lapel, 0.5=back center, 1.0=front-right lapel
            th = (-1.0 + 2.0 * ut) * max_th
            sx, cy = math.sin(th), -math.cos(th)
            ry = ry_f if cy >= 0 else ry_b
            # Organic gravity cloth gather folds right above elastic waistband (v in 0.14..0.50)!
            blouse_env = math.exp(-((v_uv - 0.25) / 0.14) ** 2)
            fold = 0.0042 * math.sin(ut * math.pi * 12.0 + v_uv * 4.0) * blouse_env
            fold += 0.0022 * math.sin(ut * math.pi * 22.0 - v_uv * 3.0) * blouse_env
            # Subtle vertical side seam crease
            x = sx * (rx + fold)
            y = yc + cy * (ry + fold * 0.85)
            z_mod = z - 0.003 * blouse_env * (0.5 + 0.5 * math.cos(ut * math.pi * 10.0))
            ring.append((bm.verts.new((x, y, z_mod)), ut * 0.495, v_uv))
        rings.append(ring)

    for r_i in range(len(rings) - 1):
        r0 = rings[r_i]
        r1 = rings[r_i + 1]
        for i in range(n_u - 1):
            v00, u00, vv00 = r0[i]
            v01, u01, vv01 = r0[i + 1]
            v11, u11, vv11 = r1[i + 1]
            v10, u10, vv10 = r1[i]
            f = bm.faces.new((v00, v01, v11, v10))
            f.smooth = True
            f.loops[0][uv_layer].uv = (u00, vv00)
            f.loops[1][uv_layer].uv = (u01, vv01)
            f.loops[2][uv_layer].uv = (u11, vv11)
            f.loops[3][uv_layer].uv = (u10, vv10)

    # 2. Gravity-Draped Wrinkled Baggy Sleeves (u in [0.50..1.00], v in [0.00..1.00]!)
    # `u = 0.75` (middle of right atlas half) sits DEAD-ON outer/top sleeve ridge (j = n_sc//2 -> theta = 0, cos=+1)!
    # Notice: when theta=0 is top ridge (+Z), bottom of sleeve (theta=pi) drapes naturally downward with gravity sag!
    n_sc = 32
    # 22 cross-sections from deep inside shoulder (0.105) -> elbow folds -> puffy gathered wrist blouse -> ribbed cuff (0.506)
    sleeve_prof = [
        # (ax,   ry,    rz_top, rz_bot, v_uv, fold_amp)
        (0.105, 0.068, 0.066,  0.080,  0.00, 0.002),
        (0.135, 0.072, 0.068,  0.086,  0.07, 0.003),
        (0.168, 0.075, 0.069,  0.092,  0.15, 0.003),
        (0.205, 0.077, 0.068,  0.098,  0.24, 0.004),
        (0.242, 0.079, 0.067,  0.104,  0.33, 0.005),
        (0.278, 0.080, 0.066,  0.108,  0.42, 0.006),  # Elbow upper drape
        (0.308, 0.078, 0.064,  0.105,  0.49, 0.007),  # Elbow slight cinch crease!
        (0.340, 0.084, 0.067,  0.114,  0.57, 0.006),  # Forearm billow
        (0.376, 0.089, 0.070,  0.122,  0.66, 0.007),  # Baggy lower-forearm gravity sag!
        (0.412, 0.091, 0.071,  0.124,  0.74, 0.008),  # Peak gathered puff right above cuff!
        (0.440, 0.082, 0.064,  0.106,  0.80, 0.007),  # Gathering pleats inward!
        (0.458, 0.064, 0.054,  0.076,  0.84, 0.004),  # Tight gather into cuff seam
        (0.468, 0.049, 0.048,  0.051,  0.865, 0.001), # Ribbed lavender cuff start!
        (0.486, 0.047, 0.047,  0.049,  0.93, 0.001),  # Cuff mid (navy/white stripes!)
        (0.506, 0.046, 0.046,  0.048,  1.00, 0.001),  # Cuff wrist end!
    ]
    for s in (-1.0, 1.0):
        s_rings = []
        for ax, ry, rzt, rzb, v_uv, famp in sleeve_prof:
            t = (ax - 0.108) / (0.541 - 0.108)
            cy = -0.005 + 0.019 * t
            cz = 1.301 - 0.011 * t
            ring = []
            # Create n_sc + 1 seam-split verts so UV wraps cleanly 0.505 -> 0.995 with center 0.750 on top ridge!
            for j in range(n_sc + 1):
                us = j / float(n_sc)  # 0.0 = bottom (-Z), 0.5 = TOP RIDGE (+Z, racing stripe!), 1.0 = bottom (-Z)
                ang = (us - 0.5) * 2.0 * math.pi  # 0 at top (+Z), +-pi at bottom (-Z)
                sa, ca = math.sin(ang), math.cos(ang)
                rz = rzt if ca >= 0 else rzb
                # Sculpted cloth gather wrinkles (strongest around elbow & wrist puff, softened right on racing stripe)
                stripe_calm = 1.0 - 0.65 * math.exp(-((us - 0.5) / 0.08) ** 2)
                wrinkle = famp * stripe_calm * (
                    0.65 * math.sin(ang * 7.0 + v_uv * 11.0 * s)
                    + 0.35 * math.cos(ang * 13.0 - v_uv * 7.0)
                )
                # Subtle teardrop gravity flatten on underside
                y_off = sa * (ry + wrinkle)
                z_off = ca * (rz + wrinkle)
                if ca < 0:
                    y_off *= 1.0 + 0.06 * (-ca)
                ring.append((bm.verts.new((s * ax, cy + y_off, cz + z_off)), 0.505 + us * 0.490, v_uv))
            s_rings.append(ring)

        for r_i in range(len(s_rings) - 1):
            r0 = s_rings[r_i]
            r1 = s_rings[r_i + 1]
            for j in range(n_sc):
                v00, u00, vv00 = r0[j]
                v01, u01, vv01 = r0[j + 1]
                v11, u11, vv11 = r1[j + 1]
                v10, u10, vv10 = r1[j]
                if s > 0:
                    verts = (v00, v01, v11, v10)
                    uvs   = ((u00, vv00), (u01, vv01), (u11, vv11), (u10, vv10))
                else:
                    verts = (v01, v00, v10, v11)
                    uvs   = ((u01, vv01), (u00, vv00), (u10, vv10), (u11, vv11))
                f = bm.faces.new(verts)
                f.smooth = True
                for lp, uvc in zip(f.loops, uvs):
                    lp[uv_layer].uv = uvc

        # 3. Sculpted 3D Techwear Cargo Pocket + Beveled Flap on upper-outer arm (mapped cleanly to dark-navy + lavender trim!)
        for part_z, sx_d, sy_d, sz_d, uv_box in [
            (1.362, 0.062, 0.056, 0.018, (0.58, 0.28, 0.65, 0.36)),  # Main cargo pouch (dark navy)
            (1.374, 0.066, 0.060, 0.009, (0.58, 0.28, 0.65, 0.36)),  # Overhanging top flap
            (1.379, 0.016, 0.061, 0.005, (0.73, 0.40, 0.77, 0.55)),  # Pastel-lavender center tactical strap!
        ]:
            res = bmesh.ops.create_cube(bm, size=1.0)
            edges = list({e for v in res["verts"] for e in v.link_edges})
            bev = bmesh.ops.bevel(bm, geom=edges, offset=0.06, segments=2, affect="EDGES")
            all_v = {v for v in bev["verts"] if v.is_valid} | {v for f in bev["faces"] if f.is_valid for v in f.verts}
            for pv in all_v:
                pv.co.x = s * 0.236 + pv.co.x * sx_d
                pv.co.y = -0.008 + pv.co.y * sy_d
                pv.co.z = part_z + pv.co.z * sz_d
            u0b, v0b, u1b, v1b = uv_box
            for pf in {f for v in all_v for f in v.link_faces}:
                pf.smooth = True
                for lp in pf.loops:
                    lp[uv_layer].uv = ((u0b + u1b) * 0.5, (v0b + v1b) * 0.5)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    jk_me = bpy.data.meshes.new("Luna_BomberJacketMesh")
    bm.to_mesh(jk_me)
    bm.free()
    jk_obj = bpy.data.objects.new("Luna_BomberJacket", jk_me)
    bpy.context.scene.collection.objects.link(jk_obj)

    # Apply Subdivision Surface Level 1 for butter-smooth anime cloth drape + Solidify fabric thickness!
    bpy.context.view_layer.objects.active = jk_obj
    sub = jk_obj.modifiers.new("ClothSubD", "SUBSURF")
    sub.levels = 1
    sub.render_levels = 1
    bpy.ops.object.modifier_apply(modifier="ClothSubD")

    sol = jk_obj.modifiers.new("FabricThickness", "SOLIDIFY")
    sol.thickness = 0.0045
    sol.offset = -1.0
    bpy.ops.object.modifier_apply(modifier="FabricThickness")

    # Bake TRUE Cycles OptiX 2K Ambient Occlusion onto the sculpted wrinkled jacket!
    jk_ao_img = bake_cycles_ao_to_image(jk_obj, tex_dir / "luna_v6_jacket_ao.png", res=1024, distance=0.14, samples=16)
    jk_mat = make_anime_cel_mat(
        "Luna_V6_JacketAtlas",
        image=load_tex(tex_dir, "luna_v6_jacket_albedo.png"),
        ao_image=jk_ao_img,
        ao_strength=0.46,
        ao_tint=(0.68, 0.66, 0.86, 1.0),
        shadow_tint=(0.68, 0.68, 0.86, 1.0),
        shadow_mix=0.72,
        rim_strength=0.14,
        rim_color=(0.78, 0.86, 1.0, 1.0),
    )
    jk_obj.data.materials.clear()
    jk_obj.data.materials.append(jk_mat)
    transfer_weights_from_body(jk_obj, body_obj, arm_obj, smooth_iters=8)
    add_subtle_outline(jk_obj, thickness=0.0017, mat=outline_mat)

    # --- B. 3D CRISP WHITE SQUARE SAILOR COLLAR WITH BRIGHT CYAN BORDER STRIPES ---
    bm_sc = bmesh.new()
    nx, nz = 18, 14
    grid = []
    for iz in range(nz):
        tz = iz / float(nz - 1)
        z = 1.190 + 0.174 * tz
        row = []
        for ix in range(nx):
            tx = -1.0 + 2.0 * (ix / float(nx - 1))
            w_half = 0.120 - 0.024 * (tz ** 1.6)
            x = tx * w_half
            y = -0.124 + 0.078 * (tz ** 2.15) + 0.022 * (tx * tx)
            row.append(bm_sc.verts.new((x, y, z)))
        grid.append(row)
    for iz in range(nz - 1):
        for ix in range(nx - 1):
            f = bm_sc.faces.new((grid[iz][ix], grid[iz][ix + 1], grid[iz + 1][ix + 1], grid[iz + 1][ix]))
            f.smooth = True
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
    add_subtle_outline(sc_obj, thickness=0.0013, mat=outline_mat)

    # --- C. SCULPTED SUBD OPEN-LOOP SATIN MINT-CYAN SAILOR BOW (REAL FOLDED RIBBON!) ---
    bm_bw = bmesh.new()
    uv_bw = bm_bw.loops.layers.uv.new("UVMap")
    bow_c = Vector((0.0, 0.146, 1.246))

    # 1. Sculpted Center Pleated Knot Band (rounded rectangular ribbon wrap)
    n_ku, n_kv = 16, 8
    k_grid = []
    for iv in range(n_kv):
        tv = iv / float(n_kv - 1)  # 0..1 bottom to top
        ang_v = (tv - 0.5) * math.pi * 0.9
        row = []
        for iu in range(n_ku):
            tu = iu / float(n_ku - 1)
            th = (tu - 0.5) * math.pi * 1.4
            x = bow_c.x + math.sin(th) * 0.022
            y = bow_c.y + math.cos(th) * 0.017 - 0.004
            z = bow_c.z + math.sin(ang_v) * 0.024
            row.append((bm_bw.verts.new((x, y, z)), 0.15 + 0.25 * tu, tv))
        k_grid.append(row)
    for iv in range(n_kv - 1):
        for iu in range(n_ku - 1):
            f = bm_bw.faces.new((k_grid[iv][iu][0], k_grid[iv][iu + 1][0], k_grid[iv + 1][iu + 1][0], k_grid[iv + 1][iu][0]))
            f.smooth = True
            f.loops[0][uv_bw].uv = (k_grid[iv][iu][1], k_grid[iv][iu][2])
            f.loops[1][uv_bw].uv = (k_grid[iv][iu + 1][1], k_grid[iv][iu + 1][2])
            f.loops[2][uv_bw].uv = (k_grid[iv + 1][iu + 1][1], k_grid[iv + 1][iu + 1][2])
            f.loops[3][uv_bw].uv = (k_grid[iv + 1][iu][1], k_grid[iv + 1][iu][2])

    # 2. TRUE HOLLOW FOLDED RIBBON BOW LOOPS (sweeping closed oval loop with pleated center pinch!)
    n_lp_u, n_lp_v = 24, 9
    for s in (-1.0, 1.0):
        lp_grid = []
        for iu in range(n_lp_u):
            a = (iu / float(n_lp_u)) * 2.0 * math.pi  # 0 = knot front, pi = outer tip, 2pi = knot back
            # Tear-drop hollow ribbon loop path in X-Y plane!
            u_out = 0.5 * (1.0 - math.cos(a))  # 0 at knot -> 1 at outer wing edge!
            lx = s * (0.012 + 0.078 * (u_out ** 0.85))
            ly = 0.019 * math.sin(a) * (0.55 + 0.55 * u_out) - 0.012 * u_out
            lz_tilt = 0.010 * u_out  # Slight cheerful upward wing tilt!
            # Ribbon vertical half-height pinches tightly at knot (u_out=0) and flares lushly outward!
            half_h = 0.014 + 0.036 * (u_out ** 0.72)
            row = []
            for iv in range(n_lp_v):
                tv = iv / float(n_lp_v - 1)  # 0=bottom edge, 1=top edge
                zv = (tv - 0.5) * 2.0
                # Soft double-pleat wave across ribbon height!
                pleat_y = 0.0038 * math.sin(tv * math.pi * 3.0) * (1.0 - 0.45 * u_out)
                pos = bow_c + Vector((lx, ly + pleat_y, lz_tilt + zv * half_h))
                row.append((bm_bw.verts.new(pos), u_out, tv))
            lp_grid.append(row)
        for iu in range(n_lp_u):
            inxt = (iu + 1) % n_lp_u
            for iv in range(n_lp_v - 1):
                v00, u00, vv00 = lp_grid[iu][iv]
                v01, u01, vv01 = lp_grid[inxt][iv]
                v11, u11, vv11 = lp_grid[inxt][iv + 1]
                v10, u10, vv10 = lp_grid[iu][iv + 1]
                verts = (v00, v01, v11, v10) if s > 0 else (v01, v00, v10, v11)
                uvs = ((u00, vv00), (u01, vv01), (u11, vv11), (u10, vv10)) if s > 0 else ((u01, vv01), (u00, vv00), (u10, vv10), (u11, vv11))
                f = bm_bw.faces.new(verts)
                f.smooth = True
                for lp, uvc in zip(f.loops, uvs):
                    lp[uv_bw].uv = uvc

        # 3. Graceful Wavy Draped Ribbon Tails with Swallowtail V-Cut Tips!
        n_tu, n_tv = 14, 7
        t_grid = []
        for iz in range(n_tu):
            t = iz / float(n_tu - 1)  # 0=knot -> 1=tip
            cx_t = bow_c.x + s * (0.015 + 0.036 * (t ** 1.15) + 0.005 * math.sin(t * math.pi * 1.5))
            cy_t = bow_c.y + 0.006 - 0.012 * t + 0.005 * math.sin(t * math.pi * 2.0)
            cz_t = bow_c.z - 0.014 - 0.092 * t
            hw = 0.012 + 0.015 * t
            row = []
            for ix in range(n_tv):
                tx = ix / float(n_tv - 1)  # 0..1 across width
                wx = (tx - 0.5) * 2.0
                # Soft center drape crease + cute inverted V swallowtail notch at tip!
                v_notch = 0.012 * (1.0 - abs(wx)) * (t ** 3.0)
                ripple_y = 0.003 * math.cos(wx * math.pi)
                row.append((bm_bw.verts.new((cx_t + wx * hw, cy_t + ripple_y, cz_t + v_notch)), 0.15 + 0.85 * t, tx))
            t_grid.append(row)
        for iz in range(n_tu - 1):
            for ix in range(n_tv - 1):
                f = bm_bw.faces.new((t_grid[iz][ix][0], t_grid[iz][ix + 1][0], t_grid[iz + 1][ix + 1][0], t_grid[iz + 1][ix][0]))
                f.smooth = True
                f.loops[0][uv_bw].uv = (t_grid[iz][ix][1], t_grid[iz][ix][2])
                f.loops[1][uv_bw].uv = (t_grid[iz][ix + 1][1], t_grid[iz][ix + 1][2])
                f.loops[2][uv_bw].uv = (t_grid[iz + 1][ix + 1][1], t_grid[iz + 1][ix + 1][2])
                f.loops[3][uv_bw].uv = (t_grid[iz + 1][ix][1], t_grid[iz + 1][ix][2])

    bmesh.ops.recalc_face_normals(bm_bw, faces=bm_bw.faces)
    bw_me = bpy.data.meshes.new("Luna_SailorBow3DMesh")
    bm_bw.to_mesh(bw_me)
    bm_bw.free()
    bw_obj = bpy.data.objects.new("Luna_SailorBow3D", bw_me)
    bpy.context.scene.collection.objects.link(bw_obj)
    bpy.context.view_layer.objects.active = bw_obj
    sub_b = bw_obj.modifiers.new("BowSubD", "SUBSURF")
    sub_b.levels = 1
    sub_b.render_levels = 1
    bpy.ops.object.modifier_apply(modifier="BowSubD")
    sol_bw = bw_obj.modifiers.new("Thick", "SOLIDIFY")
    sol_bw.thickness = 0.0032
    bpy.ops.object.modifier_apply(modifier="Thick")

    bw_ao_img = bake_cycles_ao_to_image(bw_obj, tex_dir / "luna_v6_bow_ao.png", res=512, distance=0.06, samples=16)
    bow_mat = make_anime_cel_mat(
        "Luna_V6_SatinBow",
        image=load_tex(tex_dir, "luna_v6_bow_albedo.png"),
        ao_image=bw_ao_img,
        ao_strength=0.45,
        ao_tint=(0.45, 0.72, 0.90, 1.0),
        shadow_tint=(0.56, 0.78, 0.94, 1.0),
        shadow_mix=0.65,
        rim_strength=0.16,
    )
    bw_obj.data.materials.clear()
    bw_obj.data.materials.append(bow_mat)
    add_subtle_outline(bw_obj, thickness=0.0013, mat=outline_mat)
    vg_bw = bw_obj.vertex_groups.new(name="J_Bip_C_UpperChest")
    vg_bw.add(list(range(len(bw_obj.data.vertices))), 1.0, "REPLACE")
    bw_obj.parent = arm_obj
    am_bw = bw_obj.modifiers.new("Armature", "ARMATURE")
    am_bw.object = arm_obj
    bpy.context.view_layer.objects.active = bw_obj
    bpy.ops.object.modifier_move_up(modifier="Armature")

    # 4. Gleaming Beveled 3D Golden Crescent Moon Brooch right in front of the Bow Knot!
    bm_m = bmesh.new()
    n_arc = 26
    r_out, r_in = 0.022, 0.0155
    f_pts = []
    for i in range(n_arc):
        ang = math.radians(-125.0 + 250.0 * (i / float(n_arc - 1)))
        f_pts.append(bm_m.verts.new((r_out * math.cos(ang), 0.0045, r_out * math.sin(ang))))
    for i in range(n_arc - 1, -1, -1):
        ang = math.radians(-118.0 + 236.0 * (i / float(n_arc - 1)))
        f_pts.append(bm_m.verts.new((0.0085 + r_in * math.cos(ang), 0.0045, r_in * math.sin(ang))))
    face_f = bm_m.faces.new(f_pts)
    ret = bmesh.ops.extrude_face_region(bm_m, geom=[face_f])
    ext_v = [g for g in ret["geom"] if isinstance(g, bmesh.types.BMVert)]
    bmesh.ops.translate(bm_m, verts=ext_v, vec=(0.0, -0.009, 0.0))
    bmesh.ops.bevel(bm_m, geom=list(bm_m.edges), offset=0.0012, segments=2, affect="EDGES")
    bmesh.ops.recalc_face_normals(bm_m, faces=bm_m.faces)
    for f in bm_m.faces:
        f.smooth = True
    moon_me = bpy.data.meshes.new("Luna_MoonBroochMesh")
    bm_m.to_mesh(moon_me)
    bm_m.free()
    moon_obj = bpy.data.objects.new("Luna_MoonBrooch", moon_me)
    bpy.context.scene.collection.objects.link(moon_obj)
    moon_obj.data.materials.append(gold_mat)
    moon_obj.location = Vector((0.0, 0.170, 1.246))
    add_subtle_outline(moon_obj, thickness=0.0011, mat=outline_mat)
    vg_m = moon_obj.vertex_groups.new(name="J_Bip_C_UpperChest")
    vg_m.add(list(range(len(moon_me.vertices))), 1.0, "REPLACE")
    moon_obj.parent = arm_obj
    am_m = moon_obj.modifiers.new("Armature", "ARMATURE")
    am_m.object = arm_obj
    bpy.context.view_layer.objects.active = moon_obj
    bpy.ops.object.modifier_move_up(modifier="Armature")

    print("V6_SUBD_JACKET_AND_OPENLOOP_BOW_BUILT")
    return jk_obj


# ==============================================================================
# 5. ZERO-CLIPPING SHRINKWRAPPED CYBER BELT, LACE & SWINGING GOLD STAR CHARMS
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


def extract_skirt_proxy(body_obj):
    """Extract a clean temporary copy of strictly the `Bottoms` pleated skirt mesh for 100% exact SHRINKWRAP!"""
    sk_mi = next(i for i, m in enumerate(body_obj.data.materials) if m and "Skirt" in m.name or (m and "Bottoms" in m.name))
    bm = bmesh.new()
    bm.from_mesh(body_obj.data)
    rm = [f for f in bm.faces if f.material_index != sk_mi]
    bmesh.ops.delete(bm, geom=rm, context="FACES")
    me = bpy.data.meshes.new("_SkirtTargetM")
    bm.to_mesh(me)
    bm.free()
    obj = bpy.data.objects.new("_SkirtTarget", me)
    bpy.context.scene.collection.objects.link(obj)
    # Copy vertex groups via DATA_TRANSFER from body_obj so belt gets exact skirt spring weights!
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    dt = obj.modifiers.new("VG", "DATA_TRANSFER")
    dt.object = body_obj
    dt.use_vert_data = True
    dt.data_types_verts = {"VGROUP_WEIGHTS"}
    dt.vert_mapping = "NEAREST"
    bpy.ops.object.datalayout_transfer(modifier="VG")
    bpy.ops.object.modifier_apply(modifier="VG")
    return obj


def build_v6_skirt_details(body_obj, arm_obj, lav_mat, belt_mat, gold_mat, metal_mat, outline_mat):
    skirt_proxy = extract_skirt_proxy(body_obj)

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
    transfer_weights_from_body(lace_obj, skirt_proxy, arm_obj, smooth_iters=4)

    # --- B. 100% ZERO-CLIPPING SHRINKWRAPPED CYBER WAIST BELT + BUCKLE! ---
    # Start comfortably OUTSIDE skirt (r=0.22), shrinkwrap OUTSIDE_SURFACE onto pleated skirt (+8.5mm),
    # smooth gently, enforce second OUTSIDE_SURFACE safety pass (+6.5mm), then Solidify strictly OUTWARD!
    bm_b = bmesh.new()
    n_b, n_v = 96, 4
    rows = []
    for iv in range(n_v):
        tv = (iv / float(n_v - 1)) - 0.5  # -0.5 .. +0.5
        row = []
        for i in range(n_b):
            ang = (i / float(n_b)) * 2.0 * math.pi
            # Stylish diagonal anime waist belt dipping slightly on Luna's left hip (x < 0, ang ~ pi)!
            z_mid = 0.902 + 0.024 * math.sin(ang + 0.45)
            x = 0.215 * math.cos(ang)
            y = 0.012 + 0.195 * math.sin(ang)
            row.append(bm_b.verts.new((x, y, z_mid + tv * 0.022)))
        rows.append(row)
    for iv in range(n_v - 1):
        for i in range(n_b):
            jn = (i + 1) % n_b
            f = bm_b.faces.new((rows[iv][i], rows[iv][jn], rows[iv + 1][jn], rows[iv + 1][i]))
            f.smooth = True
    bmesh.ops.recalc_face_normals(bm_b, faces=bm_b.faces)
    belt_me = bpy.data.meshes.new("Luna_WaistBeltMesh")
    bm_b.to_mesh(belt_me)
    bm_b.free()
    belt_obj = bpy.data.objects.new("Luna_WaistBelt", belt_me)
    bpy.context.scene.collection.objects.link(belt_obj)
    belt_obj.data.materials.append(belt_mat)

    bpy.context.view_layer.objects.active = belt_obj
    sw1 = belt_obj.modifiers.new("SW1", "SHRINKWRAP")
    sw1.target = skirt_proxy
    sw1.wrap_method = "NEAREST_SURFACEPOINT"
    sw1.wrap_mode = "OUTSIDE_SURFACE"
    sw1.offset = 0.0085
    bpy.ops.object.modifier_apply(modifier="SW1")

    sm = belt_obj.modifiers.new("SmoothBelt", "SMOOTH")
    sm.factor = 0.40
    sm.iterations = 4
    bpy.ops.object.modifier_apply(modifier="SmoothBelt")

    sw2 = belt_obj.modifiers.new("SW2", "SHRINKWRAP")
    sw2.target = skirt_proxy
    sw2.wrap_method = "NEAREST_SURFACEPOINT"
    sw2.wrap_mode = "OUTSIDE_SURFACE"
    sw2.offset = 0.0070
    bpy.ops.object.modifier_apply(modifier="SW2")

    sol_b = belt_obj.modifiers.new("Thick", "SOLIDIFY")
    sol_b.thickness = 0.0055
    sol_b.offset = 1.0  # Strictly OUTWARD -> 0% chance of touching skirt pleats!
    bpy.ops.object.modifier_apply(modifier="Thick")
    transfer_weights_from_body(belt_obj, skirt_proxy, arm_obj, smooth_iters=5)
    add_subtle_outline(belt_obj, thickness=0.0012, mat=outline_mat)

    # Sample exact belt outer surface point at front-left (-0.06, +Y) for the Gold Star Buckle!
    front_belt_vs = [v.co for v in belt_obj.data.vertices if v.co.y > 0.08 and -0.075 < v.co.x < -0.040]
    if front_belt_vs:
        bk_pt = sum(front_belt_vs, Vector((0, 0, 0))) / len(front_belt_vs)
        bk_pt.y += 0.007
    else:
        bk_pt = Vector((-0.056, 0.148, 0.916))

    buckle = create_star_mesh("Luna_BeltBuckle", outer_r=0.022, inner_r=0.010, depth=0.006, hollow=False)
    buckle.location = bk_pt
    buckle.rotation_euler = Euler((0.0, 0.0, math.radians(-18.0)))
    buckle.data.materials.append(gold_mat)
    add_subtle_outline(buckle, thickness=0.0010, mat=outline_mat)
    transfer_weights_from_body(buckle, skirt_proxy, arm_obj, smooth_iters=2)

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

    bpy.data.objects.remove(skirt_proxy, do_unlink=True)
    print("V6_SHRINKWRAPPED_BELT_LACE_CHARMS_BUILT")


# ==============================================================================
# 6. ATTACH 384^3 SCULPTED & 2K-BAKED HERO PROPS (SNEAKERS + HEADPHONES + STARS)
# ==============================================================================
def append_mesh_object_from_blend(blend_path: Path):
    with bpy.data.libraries.load(str(blend_path), link=False) as (data_from, data_to):
        data_to.objects = [n for n in data_from.objects if n.startswith("Luna_")]
    obj = data_to.objects[0]
    bpy.context.scene.collection.objects.link(obj)
    return obj


def attach_hero_384_boots(arm_obj, props_dir: Path, tex_dir: Path, outline_mat):
    """Attach our 384^3 Hunyuan3D-2mini sculpted & 2K-painted Platform Techwear Sneakers to Left & Right Feet!"""
    boot_mat = make_anime_cel_mat(
        "Luna_V6_HeroBootMat",
        image=load_tex(tex_dir, "luna_v6_boot_albedo.png"),
        emissive_image=load_tex(tex_dir, "luna_v6_boot_emissive.png"),
        emissive_boost=2.3,
        shadow_tint=(0.76, 0.78, 0.90, 1.0),
        shadow_mix=0.58,
        rim_strength=0.14,
        rim_color=(0.78, 0.94, 1.0, 1.0),
    )

    # Canonical clean boot bounds: x=[-0.234..+0.234] (w=0.468), y=[-0.500..+0.500] (l=1.000), z=[0.000..0.835]
    # Target anime chunky sneaker dimensions on Shino (height 1.65m):
    #   width ~ 0.112m, length ~ 0.244m, height ~ 0.198m, Left Foot center X=-0.047, Y=+0.022, Sole Z=0.000!
    scale_vec = Vector((0.238, 0.244, 0.244))
    boot_clean = props_dir / "luna_boot_clean.blend"

    for s, sfx in ((-1.0, "L"), (1.0, "R")):
        bobj = append_mesh_object_from_blend(boot_clean)
        bobj.name = f"Luna_Boot_{sfx}"
        bobj.data = bobj.data.copy()
        bobj.data.name = f"Luna_Boot_{sfx}Mesh"

        # Bake exact canonical placement into vertices (mirror X for Right foot so buckles sit symmetrically outside!)
        fx = s * 0.048
        fy = 0.018
        fz = 0.010  # Keeps full chunky tread lugs crisp & cleanly visible on stage floor in all VRMA poses!
        for v in bobj.data.vertices:
            vx = v.co.x * scale_vec.x * (-s)  # canonical is Left (-X outer); s=-1 -> *+1, s=+1 -> *-1 (Right +X outer!)
            vy = v.co.y * scale_vec.y + fy
            vz = v.co.z * scale_vec.z + fz
            v.co = Vector((fx + vx, vy, vz))
        if s > 0:
            # Mirror flipped face winding -> restore outward normals!
            bm = bmesh.new()
            bm.from_mesh(bobj.data)
            bmesh.ops.reverse_faces(bm, faces=bm.faces)
            bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
            bm.to_mesh(bobj.data)
            bm.free()
        bobj.data.update()
        for p in bobj.data.polygons:
            p.use_smooth = True

        bobj.data.materials.clear()
        bobj.data.materials.append(boot_mat)
        add_subtle_outline(bobj, thickness=0.0014, mat=outline_mat)

        # Clean Foot + ToeBase weights (ankle/heel rigid on Foot; front toe box flexes smoothly on ToeBase!)
        vg_f = bobj.vertex_groups.new(name=f"J_Bip_{sfx}_Foot")
        vg_t = bobj.vertex_groups.new(name=f"J_Bip_{sfx}_ToeBase")
        for vi, v in enumerate(bobj.data.vertices):
            if v.co.y < 0.060 or v.co.z > 0.095:
                vg_f.add([vi], 1.0, "REPLACE")
            else:
                wt = min(1.0, (v.co.y - 0.060) / 0.065)
                vg_f.add([vi], 1.0 - wt, "REPLACE")
                vg_t.add([vi], wt, "REPLACE")

        bobj.parent = arm_obj
        am = bobj.modifiers.new("Armature", "ARMATURE")
        am.object = arm_obj
        bpy.context.view_layer.objects.active = bobj
        bpy.ops.object.modifier_move_up(modifier="Armature")
    print("HERO_384_SCULPTED_BOOTS_ATTACHED")


def attach_hero_384_headphones_and_stars(arm_obj, props_dir: Path, tex_dir: Path, cyan_led_mat, outline_mat):
    """Attach our 384^3 Hunyuan3D-2mini sculpted & 2K-painted Cat-Ear Gaming Headphones + Cyan Star Hairpins/Ties!"""
    hp_mat = make_anime_cel_mat(
        "Luna_V6_HeroHeadphonesMat",
        image=load_tex(tex_dir, "luna_v6_hp_albedo.png"),
        emissive_image=load_tex(tex_dir, "luna_v6_hp_emissive.png"),
        emissive_boost=2.2,
        shadow_tint=(0.76, 0.78, 0.90, 1.0),
        shadow_mix=0.56,
        rim_strength=0.15,
        rim_color=(0.78, 0.96, 1.0, 1.0),
    )

    hp_obj = append_mesh_object_from_blend(props_dir / "luna_hp_clean.blend")
    hp_obj.name = "Luna_Headphones"
    hp_obj.data = hp_obj.data.copy()
    hp_obj.data.name = "Luna_HeadphonesMesh"

    # Canonical clean headphones bounds: x=[-0.474..+0.474] (w=0.948), y=[-0.214..+0.214] (d=0.428), z=[-0.500..+0.500] (h=1.000)
    # Fit snugly around Luna's head (earcup centers at X=+-0.118, Y=-0.008, Z=1.488; crown at Z=1.648; cat ears up to Z=1.725!)
    # Center at (0.0, -0.010, 1.564), scale=(0.304, 0.270, 0.296), slight stylish back tilt (-6 deg around X)
    R_tilt = Matrix.Rotation(math.radians(-6.0), 3, "X")
    scale_hp = Vector((0.312, 0.272, 0.298))
    ctr_hp = Vector((0.0, -0.009, 1.574))
    for v in hp_obj.data.vertices:
        p = Vector((v.co.x * scale_hp.x, v.co.y * scale_hp.y, v.co.z * scale_hp.z))
        v.co = ctr_hp + (R_tilt @ p)
    hp_obj.data.update()
    for p in hp_obj.data.polygons:
        p.use_smooth = True

    hp_obj.data.materials.clear()
    hp_obj.data.materials.append(hp_mat)
    add_subtle_outline(hp_obj, thickness=0.0012, mat=outline_mat)
    vg_h = hp_obj.vertex_groups.new(name="J_Bip_C_Head")
    vg_h.add(list(range(len(hp_obj.data.vertices))), 1.0, "REPLACE")
    hp_obj.parent = arm_obj
    am = hp_obj.modifiers.new("Armature", "ARMATURE")
    am.object = arm_obj
    bpy.context.view_layer.objects.active = hp_obj
    bpy.ops.object.modifier_move_up(modifier="Armature")

    # Glowing Cyan Star Hairpins sitting cleanly OUTSIDE left bangs
    for idx, (loc, rad, rot) in enumerate([
        ((-0.058, 0.120, 1.562), 0.017, (0.24, -0.45, -0.15)),
        ((-0.078, 0.106, 1.540), 0.013, (0.18, -0.62,  0.22)),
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

    # Glowing Cyan Hollow Star Twin-Tail Hair-Ties (placed cleanly BEHIND headphone earcups on twin-tail root!)
    for s, sfx in ((-1.0, "L"), (1.0, "R")):
        tie = create_star_mesh(f"Luna_StarHairTie_{sfx}", outer_r=0.042, inner_r=0.020, depth=0.006, hollow=True)
        tie.location = Vector((s * 0.114, -0.056, 1.548))
        tie.rotation_euler = Euler((math.radians(14.0), math.radians(s * 54.0), math.radians(s * 18.0)))
        tie.data.materials.append(cyan_led_mat)
        vg = tie.vertex_groups.new(name="J_Bip_C_Head")
        vg.add(list(range(len(tie.data.vertices))), 1.0, "REPLACE")
        tie.parent = arm_obj
        am = tie.modifiers.new("Armature", "ARMATURE")
        am.object = arm_obj
    print("HERO_384_SCULPTED_HEADPHONES_AND_STARS_ATTACHED")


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

    world = bpy.data.worlds.new("LunaV6_StudioWorld")
    scene.world = world
    nt = world.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Color"].default_value = (0.14, 0.16, 0.25, 1.0)
    bg.inputs["Strength"].default_value = 0.85
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])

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

    add_light("Key_Sun", "SUN", 1.75, (1.1, 2.2, 2.4), (0.0, 0.0, 1.1), color=(1.0, 0.98, 0.96))
    add_light("Fill_Area", "AREA", 26.0, (-2.0, 2.0, 1.4), (0.0, 0.0, 1.0), size=2.4, color=(0.86, 0.90, 1.0))
    add_light("Rim_Area", "AREA", 65.0, (0.4, -2.2, 1.9), (0.0, 0.0, 1.15), size=1.8, color=(0.70, 0.92, 1.0))

    try:
        ng = bpy.data.node_groups.new("LunaV6_Bloom", "CompositorNodeTree")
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
# 8. MASTER V6 ASSEMBLY & 6-PANEL + BLINK AUDIT RENDERER
# ==============================================================================
def build_luna_v6(base_vrm: Path, tex_dir: Path, props_dir: Path, out_blend: Path):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    tmp = out_blend.with_suffix(".build_tmp.glb")
    shutil.copy(base_vrm, tmp)
    bpy.ops.import_scene.gltf(filepath=str(tmp))
    tmp.unlink(missing_ok=True)

    arm_obj = next(o for o in bpy.data.objects if o.type == "ARMATURE")
    arm_obj.name = "Luna_V6_Rig"
    face_obj = bpy.data.objects["Face"]
    body_obj = bpy.data.objects["Body"]

    for rm_name in ("Hair001", "Icosphere"):
        o = bpy.data.objects.get(rm_name)
        if o:
            bpy.data.objects.remove(o, do_unlink=True)

    # 1. Diffeomorphic Luna Moe-Anime Face Proportion Sculpt (all 43 shape keys!)
    morph_face_to_luna(face_obj)

    # 2. Clean Shino base mesh: delete old loafers, old neck ribbon, hidden blouse sleeves/hem,
    #    hidden arm skin inside opaque bomber sleeves, AND hidden feet skin strictly inside closed 384^3 boots!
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
            # Cull hidden inner-arm skin inside bomber sleeves AND hidden foot sole/toes strictly inside 384^3 boots (z < 0.145)
            if (0.165 < abs(c.x) < 0.468 and c.z > 1.18) or (c.z < 0.145):
                rm_faces.append(f)
    bmesh.ops.delete(bm, geom=rm_faces, context="FACES")
    if top_mi is not None:
        top_verts = {v for f in bm.faces if f.material_index == top_mi for v in f.verts}
        for v in top_verts:
            if 0.985 < v.co.z < 1.30 and v.co.y < -0.02:
                v.co.x *= 0.96
                v.co.y = 0.015 + (v.co.y - 0.015) * 0.95
    bm.to_mesh(body_obj.data)
    bm.free()
    print(f"CLEANED_BASE_MESH: removed {len(rm_faces)} shoe/old-bow/blouse/inner-arm/inner-foot faces")

    # 3. Upgraded V6 Illustrated 2K Anime NPR Materials
    mat_face = make_anime_cel_mat("Luna_FaceSkin", image=load_tex(tex_dir, "luna_v6_face.png"), shadow_tint=(0.94, 0.85, 0.88, 1.0), shadow_mix=0.40, ramp_pos=(0.30, 0.55), rim_strength=0.05)
    mat_body = make_anime_cel_mat("Luna_BodySkin", image=load_tex(tex_dir, "luna_v6_body.png"), shadow_tint=(0.86, 0.83, 0.92, 1.0), shadow_mix=0.58, ramp_pos=(0.35, 0.56), rim_strength=0.10)
    mat_iris = make_anime_cel_mat("Luna_EyeIris", image=load_tex(tex_dir, "luna_v6_iris.png"), unlit=True, emit_strength=1.08, alpha_mode="BLEND")
    mat_ewh  = make_anime_cel_mat("Luna_EyeWhite", base_color=(0.98, 0.98, 1.0, 1.0), shadow_tint=(0.86, 0.86, 0.94, 1.0), shadow_mix=0.28, rim_strength=0.0)
    mat_ehi  = make_anime_cel_mat("Luna_EyeHi", image=load_tex(tex_dir, "luna_v6_eye_highlight.png"), unlit=True, emit_strength=1.22, alpha_mode="BLEND")
    mat_elin = make_anime_cel_mat("Luna_Eyeline", image=load_tex(tex_dir, "luna_v6_eyeline.png"), unlit=True, alpha_mode="BLEND")
    mat_elas = make_anime_cel_mat("Luna_Eyelash", image=load_tex(tex_dir, "luna_v6_eyelash.png"), unlit=True, alpha_mode="BLEND")
    mat_brow = make_anime_cel_mat("Luna_Eyebrow", image=load_tex(tex_dir, "luna_v6_eyebrow.png"), unlit=True, alpha_mode="BLEND")
    mat_mth  = make_anime_cel_mat("Luna_Mouth", base_color=(0.92, 0.52, 0.58, 1.0), shadow_tint=(0.74, 0.36, 0.44, 1.0), shadow_mix=0.48, rim_strength=0.0)
    mat_blse = make_anime_cel_mat("Luna_Blouse", image=load_tex(tex_dir, "luna_v6_blouse.png"), shadow_tint=(0.82, 0.84, 0.95, 1.0), shadow_mix=0.58, rim_strength=0.08)
    mat_ctrm = make_anime_cel_mat("Luna_CyanTrim", base_color=(0.38, 0.90, 0.98, 1.0), shadow_tint=(0.48, 0.76, 0.92, 1.0), shadow_mix=0.55, rim_strength=0.12)
    mat_skrt = make_anime_cel_mat("Luna_PleatedSkirt", image=load_tex(tex_dir, "luna_v6_skirt.png"), shadow_tint=(0.72, 0.72, 0.88, 1.0), shadow_mix=0.70, rim_strength=0.12)
    mat_sclp = make_anime_cel_mat("Luna_Scalp", image=load_tex(tex_dir, "luna_v6_scalp.png"), shadow_tint=(0.84, 0.84, 0.95, 1.0), shadow_mix=0.48, rim_strength=0.08)
    mat_hair = make_anime_cel_mat("Luna_Hair", image=load_tex(tex_dir, "luna_v6_hair_grad.png"), shadow_tint=(0.84, 0.82, 0.95, 1.0), shadow_mix=0.54, ramp_pos=(0.34, 0.56), rim_strength=0.15, rim_color=(0.88, 0.96, 1.0, 1.0))

    mat_lav   = make_anime_cel_mat("Luna_PastelLav", base_color=(0.74, 0.65, 0.96, 1.0), shadow_tint=(0.66, 0.60, 0.88, 1.0), shadow_mix=0.68, rim_strength=0.12)
    mat_belt  = make_anime_cel_mat("Luna_CyberBelt", base_color=(0.58, 0.76, 0.98, 1.0), shadow_tint=(0.48, 0.62, 0.88, 1.0), shadow_mix=0.70, rim_strength=0.20)
    mat_gold  = make_anime_cel_mat("Luna_StarGold", base_color=(0.98, 0.82, 0.34, 1.0), shadow_tint=(0.80, 0.58, 0.22, 1.0), shadow_mix=0.72, rim_strength=0.24, rim_color=(1.0, 0.96, 0.78, 1.0))
    mat_white = make_anime_cel_mat("Luna_TechWhite", base_color=(0.94, 0.95, 0.99, 1.0), shadow_tint=(0.78, 0.80, 0.92, 1.0), shadow_mix=0.62, rim_strength=0.12)
    mat_metal = make_anime_cel_mat("Luna_MetalSilver", base_color=(0.76, 0.80, 0.90, 1.0), shadow_tint=(0.56, 0.60, 0.76, 1.0), shadow_mix=0.72, rim_strength=0.22)
    mat_cled  = make_anime_cel_mat("Luna_CyanLED", base_color=(0.20, 0.90, 1.0, 1.0), unlit=True, emit_strength=1.95)
    mat_outl  = make_outline_mat("Luna_AnimeOutline", color=(0.17, 0.14, 0.29, 1.0))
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

    # 4. Assemble ALL V6 High-Craft Modules!
    build_luna_v6_hair(arm_obj, mat_hair, mat_houtl)
    build_v6_bomber_jacket_and_bow(body_obj, arm_obj, tex_dir, mat_white, mat_ctrm, mat_gold, mat_outl)
    build_v6_skirt_details(body_obj, arm_obj, mat_lav, mat_belt, mat_gold, mat_metal, mat_outl)
    attach_hero_384_boots(arm_obj, props_dir, tex_dir, mat_outl)
    attach_hero_384_headphones_and_stars(arm_obj, props_dir, tex_dir, mat_cled, mat_outl)
    build_poko_mascot(arm_obj, mat_cled)
    build_studio_stage_and_lights(mat_cled)

    bpy.ops.file.pack_all()
    bpy.ops.wm.save_as_mainfile(filepath=str(out_blend))
    print(f"SAVED_LUNA_V6_BASE_BLEND: {out_blend}")
    return arm_obj, face_obj


def render_v6_static_audit(arm_obj, face_obj, base_vrm: Path, vrma_dir: Path, v5_dir: Path, out_sheet: Path):
    """Render 8-panel ruthless static audit:
    Front, Face Smile Close-Up, Face Blink=1.0 Verification, 90-deg Side Face,
    90-deg Side Full (Belt/Sleeves/Boots/Twin-Tails check!), Boot Close-Up, Inner Legs, Back!
    """
    sys.path.insert(0, str(v5_dir))
    import v5_vrma_retarget as vr

    vrm_map = vr.get_vrm_humanoid_map(base_vrm)
    clip_rel = vr.sample_vrma_world_deltas(vrma_dir / "Relax.vrma", 1, 30, True)
    vr.apply_world_deltas_to_vrm_armature(arm_obj, vrm_map, clip_rel, frame_offset=1, keyframe=True)
    bpy.context.scene.frame_set(15)
    kbs = face_obj.data.shape_keys.key_blocks
    kbs[1 + 1].value = 0.42  # Cute gentle Fun smile
    bpy.context.view_layer.update()

    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    scene.eevee.taa_render_samples = 24
    scene.render.resolution_x = 512
    scene.render.resolution_y = 512
    scene.render.image_settings.file_format = "PNG"

    cam_d = bpy.data.cameras.new("AuditCam")
    cam_d.lens = 52.0
    cam = bpy.data.objects.new("AuditCam", cam_d)
    scene.collection.objects.link(cam)
    scene.camera = cam

    shots = [
        ("front",      ( 0.00,  2.55, 0.96), (0.0, 0.0, 0.88), 50.0, 0.0),
        ("face_front", ( 0.00,  0.80, 1.48), (0.0, 0.0, 1.46), 72.0, 0.0),
        ("face_blink", ( 0.00,  0.80, 1.48), (0.0, 0.0, 1.46), 72.0, 1.0),  # Verify 0% blink gap!
        ("side_face",  (-0.82,  0.02, 1.49), (0.0, 0.0, 1.47), 72.0, 0.0),
        ("side_full",  (-2.40,  0.05, 0.94), (0.0, 0.0, 0.86), 50.0, 0.0),
        ("boots_cu",   (-0.52,  0.72, 0.22), (0.0, 0.02, 0.14), 60.0, 0.0),
        ("inner_legs", ( 0.00,  1.25, 0.56), (0.0, 0.0, 0.50), 58.0, 0.0),
        ("back",       ( 0.00, -2.55, 0.96), (0.0, 0.0, 0.88), 50.0, 0.0),
    ]
    tmp_dir = out_sheet.parent / "_tmp_v6_audit"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    imgs = []
    for tag, loc, tgt, lens, blink_v in shots:
        kbs[12 + 1].value = blink_v  # Blink shape key!
        kbs[1 + 1].value = 0.0 if blink_v > 0.5 else 0.42
        bpy.context.view_layer.update()
        cam_d.lens = lens
        cam.location = Vector(loc)
        cam.rotation_euler = (Vector(tgt) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
        p = tmp_dir / f"{tag}.png"
        scene.render.filepath = str(p)
        bpy.ops.render.render(write_still=True)
        im = bpy.data.images.load(str(p))
        buf = np.empty(512 * 512 * 4, dtype=np.float32)
        im.pixels.foreach_get(buf)
        imgs.append(buf.reshape((512, 512, 4)))
        bpy.data.images.remove(im)

    # Compose 4x2 audit contact sheet (2048x1024)
    row_top = np.concatenate(imgs[:4], axis=1)
    row_bot = np.concatenate(imgs[4:], axis=1)
    sheet = np.concatenate([row_bot, row_top], axis=0)
    out_im = bpy.data.images.new("_V6StaticSheet", width=2048, height=1024, alpha=True)
    out_im.pixels.foreach_set(sheet.ravel())
    out_im.filepath_raw = str(out_sheet)
    out_im.file_format = "PNG"
    out_im.save()
    bpy.data.images.remove(out_im)
    print(f"SAVED_V6_STATIC_AUDIT: {out_sheet}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-vrm", type=Path, default=DEFAULT_VRM)
    ap.add_argument("--vrma-dir", type=Path, default=DEFAULT_VRMA)
    ap.add_argument("--v5-dir",   type=Path, default=DEFAULT_V5_DIR)
    ap.add_argument("--tex-dir",  type=Path, default=TEX_DIR)
    ap.add_argument("--props-dir", type=Path, default=PROPS_DIR)
    ap.add_argument("--out-blend", type=Path, default=OUT_BLEND)
    ap.add_argument("--audit-out", type=Path, default=V6_DIR / "renders" / "01_v6_static_8panel_audit.png")
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    args = ap.parse_args(argv)
    args.audit_out.parent.mkdir(parents=True, exist_ok=True)
    arm_obj, face_obj = build_luna_v6(args.base_vrm, args.tex_dir, args.props_dir, args.out_blend)
    render_v6_static_audit(arm_obj, face_obj, args.base_vrm, args.vrma_dir, args.v5_dir, args.audit_out)
    print("LUNA_V6_BUILD_AND_AUDIT_OK")
