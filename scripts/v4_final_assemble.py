"""Luna VTuber V4 — Commercial Studio Assembly, Anime NPR Shading, Spherical Face Normals,
3D Plush Poko, Glowing Cyan LED Bloom, Starlight Stage Pedestal, Portable .blend + .glb Export,
and 7 High-Res (1600x1600) Multi-Angle Studio Renders in Blender 5.3!
"""
import os
import sys
import math
import argparse
from pathlib import Path
import bpy
import bmesh
from mathutils import Vector, Euler

REPO_ROOT = Path(__file__).resolve().parent.parent
CLEAN_BLEND = str(REPO_ROOT / "work" / "clean_uv.blend")
ALBEDO_4K = str(REPO_ROOT / "work" / "albedo_4k.png")
EMISSIVE_4K = str(REPO_ROOT / "work" / "emissive_4k.png")
RENDER_DIR = str(REPO_ROOT / "work" / "final_renders")
OUT_BLEND = str(REPO_ROOT / "work" / "character_v4.blend")
OUT_GLB = str(REPO_ROOT / "work" / "character_v4.glb")


def load_base_scene():
    bpy.ops.wm.open_mainfile(filepath=CLEAN_BLEND)
    # Remove any old cameras/lights/worlds so we build a spotless studio scene
    for obj in list(bpy.data.objects):
        if obj.name != "Luna_V4_Mesh":
            bpy.data.objects.remove(obj, do_unlink=True)
    luna = bpy.data.objects["Luna_V4_Mesh"]
    luna.data.polygons.foreach_set("use_smooth", [True] * len(luna.data.polygons))
    return luna


def apply_spherical_face_normals(luna):
    """Transfer smooth anime spherical normals strictly onto the front face skin region
    (Genshin/Hololive technique!) so cel-shading across cheeks/nose/eye planes is silky smooth!
    """
    vg = luna.vertex_groups.get("FaceSmoothNormals") or luna.vertex_groups.new(name="FaceSmoothNormals")
    verts = luna.data.vertices
    # Measure exact head/face bounds from mesh
    z_max = max(v.co.z for v in verts)
    # Face skin sits roughly Z in [z_max - 0.30, z_max - 0.13], |X| < 0.088, Y < -0.025 (front of face)
    z_lo, z_hi = z_max - 0.305, z_max - 0.145
    fc_z = 0.5 * (z_lo + z_hi)
    for v in verts:
        x, y, z = v.co.x, v.co.y, v.co.z
        if y < -0.015 and abs(x) < 0.095 and z_lo < z < z_hi:
            # Smooth elliptical falloff inside face zone
            nx = x / 0.082
            nz = (z - fc_z) / (0.5 * (z_hi - z_lo))
            r = math.sqrt(nx * nx + nz * nz)
            w = max(0.0, min(1.0, (1.15 - r) / 0.45))
            if w > 0.01:
                vg.add([v.index], w, "REPLACE")

    # Create smooth spherical normal proxy hidden from render/viewport
    bpy.ops.mesh.primitive_uv_sphere_add(segments=48, ring_count=32, radius=0.14, location=(0.0, 0.015, fc_z + 0.01))
    proxy = bpy.context.active_object
    proxy.name = "_FaceNormalProxy"
    proxy.data.polygons.foreach_set("use_smooth", [True] * len(proxy.data.polygons))
    proxy.hide_viewport = True
    proxy.hide_render = True

    mod = luna.modifiers.new("AnimeFaceNormals", "DATA_TRANSFER")
    mod.object = proxy
    mod.vertex_group = vg.name
    mod.use_loop_data = True
    mod.data_types_loops = {"CUSTOM_NORMAL"}
    mod.loop_mapping = "POLYINTERP_NEAREST"
    mod.mix_factor = 0.85
    print(f"SPHERICAL_FACE_NORMALS_APPLIED: face_z={fc_z:.3f}")


def build_luna_anime_material(luna):
    """Commercial Japanese Anime NPR Material:
    - Preserves crisp 4K painted anime illustration colors & eyes (zero muddy dark shadows!)
    - Modulates with soft 2-tone cool-lavender cel-shaded lighting (22% shadow lift so 3D form reads cleanly!)
    - Delicate cool-cyan/white studio rim light along grazing angles
    - Separate 4K Glowing Cyan LED Emission Map (Strength=2.6) for headphones, star hairties, hairpin & boot soles!
    """
    mat = bpy.data.materials.new("Luna_V4_AnimeStudio")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (900, 0)

    # 1. Load 4K Albedo & 4K Cyan LED Emissive textures
    tex_alb = nt.nodes.new("ShaderNodeTexImage")
    tex_alb.location = (-600, 220)
    img_alb = bpy.data.images.load(ALBEDO_4K, check_existing=False)
    img_alb.colorspace_settings.name = "sRGB"
    tex_alb.image = img_alb
    tex_alb.extension = "EXTEND"

    tex_em = nt.nodes.new("ShaderNodeTexImage")
    tex_em.location = (-600, -140)
    img_em = bpy.data.images.load(EMISSIVE_4K, check_existing=False)
    img_em.colorspace_settings.name = "sRGB"
    tex_em.image = img_em
    tex_em.extension = "EXTEND"

    # Subtle vibrance boost (1.06 sat, 1.02 val) so AgX/Standard studio render pops cleanly
    hsv = nt.nodes.new("ShaderNodeHueSaturation")
    hsv.location = (-320, 220)
    hsv.inputs["Saturation"].default_value = 1.07
    hsv.inputs["Value"].default_value = 1.02
    nt.links.new(tex_alb.outputs["Color"], hsv.inputs["Color"])

    # 2. Clean Soft 2-Tone Cel Light Receiver (Diffuse BSDF -> ShaderToRGB -> Smooth Cel Ramp)
    diff = nt.nodes.new("ShaderNodeBsdfDiffuse")
    diff.location = (-400, 480)
    diff.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
    s2r = nt.nodes.new("ShaderNodeShaderToRGB")
    s2r.location = (-200, 480)
    nt.links.new(diff.outputs["BSDF"], s2r.inputs["Shader"])

    # Convert diffuse illumination luminance to soft anime cel tint:
    # Dark shadow -> soft cool-lavender (0.80, 0.78, 0.89), Lit -> pure warm-white (1.02, 1.01, 1.00)
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.location = (0, 480)
    ramp.color_ramp.interpolation = "B_SPLINE"
    el0 = ramp.color_ramp.elements[0]
    el0.position = 0.12
    el0.color = (0.78, 0.77, 0.88, 1.0)
    el1 = ramp.color_ramp.elements[1]
    el1.position = 0.56
    el1.color = (1.02, 1.01, 1.00, 1.0)
    nt.links.new(s2r.outputs["Color"], ramp.inputs["Fac"])

    # Multiply Albedo * Soft Cel Tint
    mul_cel = nt.nodes.new("ShaderNodeMix")
    mul_cel.data_type = "RGBA"
    mul_cel.blend_type = "MULTIPLY"
    mul_cel.location = (240, 260)
    mul_cel.inputs["Factor"].default_value = 0.85
    nt.links.new(hsv.outputs["Color"], mul_cel.inputs["A"])
    nt.links.new(ramp.outputs["Color"], mul_cel.inputs["B"])

    # 3. Delicate Starlight Rim Highlight (subtle cool-cyan/white studio rim on silhouette grazing edges!)
    lw = nt.nodes.new("ShaderNodeLayerWeight")
    lw.location = (-200, 20)
    lw.inputs["Blend"].default_value = 0.25
    rim_ramp = nt.nodes.new("ShaderNodeValToRGB")
    rim_ramp.location = (0, 20)
    rim_ramp.color_ramp.elements[0].position = 0.62
    rim_ramp.color_ramp.elements[0].color = (0.0, 0.0, 0.0, 1.0)
    rim_ramp.color_ramp.elements[1].position = 0.94
    rim_ramp.color_ramp.elements[1].color = (0.16, 0.22, 0.28, 1.0)
    nt.links.new(lw.outputs["Facing"], rim_ramp.inputs["Fac"])

    add_rim = nt.nodes.new("ShaderNodeMix")
    add_rim.data_type = "RGBA"
    add_rim.blend_type = "ADD"
    add_rim.location = (440, 180)
    add_rim.inputs["Factor"].default_value = 0.65
    nt.links.new(mul_cel.outputs["Result"], add_rim.inputs["A"])
    nt.links.new(rim_ramp.outputs["Color"], add_rim.inputs["B"])

    # 4. Combine Luminous Anime Surface Emission + Cyan LED Glow Emission!
    em_base = nt.nodes.new("ShaderNodeEmission")
    em_base.location = (640, 180)
    em_base.inputs["Strength"].default_value = 1.0
    nt.links.new(add_rim.outputs["Result"], em_base.inputs["Color"])

    em_led = nt.nodes.new("ShaderNodeEmission")
    em_led.location = (640, -80)
    em_led.inputs["Strength"].default_value = 2.65
    nt.links.new(tex_em.outputs["Color"], em_led.inputs["Color"])

    add_sh = nt.nodes.new("ShaderNodeAddShader")
    add_sh.location = (790, 60)
    nt.links.new(em_base.outputs["Emission"], add_sh.inputs[0])
    nt.links.new(em_led.outputs["Emission"], add_sh.inputs[1])
    nt.links.new(add_sh.outputs["Shader"], out.inputs["Surface"])

    luna.data.materials.clear()
    luna.data.materials.append(mat)
    return mat


def build_3d_poko_mascot():
    """Build ultra-cute seamless 3D plush mochi-cat mascot Poko matching 00_luna_concept_sheet.jpg:
    - Silky 2-tone cel-shaded pearlescent ice-white mochi body + subtle glowing cyan rim
    - Smooth 3D cat ears with glowing pastel cyan inner ear triangles + tiny stubby feet
    - Crisp 3D glossy dark-indigo/cyan anime eyes with starlight white catchlights, soft rosy cheek blushes,
      and sculpted 3D happy 'w' cat smile (ZERO UV seams from any angle!)
    - Surrounded by 4 floating 4-point glowing starlight sparkles!
    """
    coll = bpy.data.collections.new("Poko_Mascot")
    bpy.context.scene.collection.children.link(coll)

    root = bpy.data.objects.new("Poko_Root", None)
    coll.objects.link(root)
    root.location = Vector((-0.42, -0.05, 1.43))
    root.rotation_euler = Euler((math.radians(4), math.radians(-10), math.radians(16)), "XYZ")

    def make_cel_mat(name, lit_col, sh_col, rim_col=None, rim_str=0.0):
        m = bpy.data.materials.new(name)
        m.use_nodes = True
        nt = m.node_tree; nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        d = nt.nodes.new("ShaderNodeBsdfDiffuse")
        s2r = nt.nodes.new("ShaderNodeShaderToRGB")
        nt.links.new(d.outputs["BSDF"], s2r.inputs["Shader"])
        r = nt.nodes.new("ShaderNodeValToRGB")
        r.color_ramp.interpolation = "B_SPLINE"
        r.color_ramp.elements[0].position = 0.22; r.color_ramp.elements[0].color = (*sh_col, 1.0)
        r.color_ramp.elements[1].position = 0.60; r.color_ramp.elements[1].color = (*lit_col, 1.0)
        nt.links.new(s2r.outputs["Color"], r.inputs["Fac"])
        em = nt.nodes.new("ShaderNodeEmission")
        em.inputs["Strength"].default_value = 1.0
        nt.links.new(r.outputs["Color"], em.inputs["Color"])
        if rim_col and rim_str > 0:
            lw = nt.nodes.new("ShaderNodeLayerWeight"); lw.inputs["Blend"].default_value = 0.28
            rr = nt.nodes.new("ShaderNodeValToRGB")
            rr.color_ramp.elements[0].position = 0.56; rr.color_ramp.elements[0].color = (0, 0, 0, 1)
            rr.color_ramp.elements[1].position = 0.94; rr.color_ramp.elements[1].color = (*rim_col, 1.0)
            nt.links.new(lw.outputs["Facing"], rr.inputs["Fac"])
            em2 = nt.nodes.new("ShaderNodeEmission"); em2.inputs["Strength"].default_value = rim_str
            nt.links.new(rr.outputs["Color"], em2.inputs["Color"])
            add = nt.nodes.new("ShaderNodeAddShader")
            nt.links.new(em.outputs["Emission"], add.inputs[0])
            nt.links.new(em2.outputs["Emission"], add.inputs[1])
            nt.links.new(add.outputs["Shader"], out.inputs["Surface"])
        else:
            nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
        return m

    def make_emit_mat(name, col, strength=1.0):
        m = bpy.data.materials.new(name)
        m.use_nodes = True
        nt = m.node_tree; nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        em = nt.nodes.new("ShaderNodeEmission")
        em.inputs["Color"].default_value = (*col, 1.0)
        em.inputs["Strength"].default_value = strength
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
        return m

    body_mat = make_cel_mat("Poko_MochiBody", (0.98, 0.99, 1.0), (0.78, 0.88, 0.98), (0.38, 0.90, 1.0), 1.35)
    cmat = make_emit_mat("Poko_CyanEar", (0.44, 0.92, 1.0), 1.35)
    eye_dark = make_emit_mat("Poko_EyeDark", (0.14, 0.28, 0.44), 0.95)
    eye_cyan = make_emit_mat("Poko_EyeCyan", (0.34, 0.84, 0.96), 1.15)
    eye_hi = make_emit_mat("Poko_EyeHi", (1.0, 1.0, 1.0), 1.35)
    blush_mat = make_emit_mat("Poko_Blush", (0.98, 0.72, 0.76), 0.96)
    mouth_mat = make_emit_mat("Poko_Mouth", (0.28, 0.36, 0.48), 0.95)

    def link_part(obj):
        for c in list(obj.users_collection): c.objects.unlink(obj)
        coll.objects.link(obj)
        obj.parent = root
        if obj.type == "MESH":
            obj.data.polygons.foreach_set("use_smooth", [True] * len(obj.data.polygons))
        return obj

    # Plump mochi body
    bpy.ops.mesh.primitive_uv_sphere_add(segments=48, ring_count=32, radius=0.092, location=(0, 0, 0))
    body = link_part(bpy.context.active_object)
    body.name = "Poko_Body"
    body.scale = (1.10, 0.88, 0.94)
    body.data.materials.append(body_mat)

    # Cute cat ears, inner cyan ears, stubby paws, glossy wide-set anime eyes + cyan lower iris + white highlight + pink blush!
    # Keep object transforms local (NO transform_apply on parented parts -> zero origin shift!)
    for side in (-1, 1):
        sfx = "L" if side < 0 else "R"
        bpy.ops.mesh.primitive_cone_add(vertices=28, radius1=0.040, radius2=0.008, depth=0.065, location=(0, 0, 0))
        ear = link_part(bpy.context.active_object); ear.name = f"Poko_Ear_{sfx}"
        ear.location = (side * 0.056, 0.0, 0.084)
        ear.rotation_euler = Euler((0, side * math.radians(24), 0), "XYZ")
        ear.scale = (1.0, 0.62, 1.0)
        ear.data.materials.append(body_mat)

        bpy.ops.mesh.primitive_cone_add(vertices=20, radius1=0.023, radius2=0.004, depth=0.042, location=(0, 0, 0))
        iear = link_part(bpy.context.active_object); iear.name = f"Poko_InnerEar_{sfx}"
        iear.location = (side * 0.055, -0.017, 0.082)
        iear.rotation_euler = Euler((0, side * math.radians(24), 0), "XYZ")
        iear.scale = (1.0, 0.42, 1.0)
        iear.data.materials.append(cmat)

        bpy.ops.mesh.primitive_uv_sphere_add(segments=18, ring_count=12, radius=0.023, location=(0, 0, 0))
        paw = link_part(bpy.context.active_object); paw.name = f"Poko_Paw_{sfx}"
        paw.location = (side * 0.054, -0.020, -0.075)
        paw.scale = (1.1, 1.15, 0.72)
        paw.data.materials.append(body_mat)

        # Wide-set glossy oval anime eyes sitting flush on front curvature of Poko!
        bpy.ops.mesh.primitive_uv_sphere_add(segments=20, ring_count=14, radius=0.0135, location=(0, 0, 0))
        eye = link_part(bpy.context.active_object); eye.name = f"Poko_Eye_{sfx}"
        eye.location = (side * 0.036, -0.075, 0.006)
        eye.rotation_euler = Euler((0, 0, side * math.radians(18)), "XYZ")
        eye.scale = (0.82, 0.35, 1.24)
        eye.data.materials.append(eye_dark)

        # Glowing cyan lower iris crescent inside eye
        bpy.ops.mesh.primitive_uv_sphere_add(segments=16, ring_count=12, radius=0.0095, location=(0, 0, 0))
        iris = link_part(bpy.context.active_object); iris.name = f"Poko_Iris_{sfx}"
        iris.location = (side * 0.036, -0.0785, 0.0005)
        iris.rotation_euler = Euler((0, 0, side * math.radians(18)), "XYZ")
        iris.scale = (0.76, 0.28, 0.88)
        iris.data.materials.append(eye_cyan)

        # Bright white upper eye catchlight dot
        bpy.ops.mesh.primitive_uv_sphere_add(segments=12, ring_count=8, radius=0.0044, location=(0, 0, 0))
        hi = link_part(bpy.context.active_object); hi.name = f"Poko_EyeHi_{sfx}"
        hi.location = (side * 0.0335, -0.0815, 0.0125)
        hi.scale = (0.9, 0.35, 1.0)
        hi.data.materials.append(eye_hi)

        # Soft rosy oval cheek blush cleanly outside the eyes!
        bpy.ops.mesh.primitive_uv_sphere_add(segments=16, ring_count=10, radius=0.014, location=(0, 0, 0))
        bl = link_part(bpy.context.active_object); bl.name = f"Poko_Blush_{sfx}"
        bl.location = (side * 0.060, -0.065, -0.014)
        bl.rotation_euler = Euler((0, 0, side * math.radians(32)), "XYZ")
        bl.scale = (1.15, 0.24, 0.62)
        bl.data.materials.append(blush_mat)

    # Cute sculpted 3D 'w' cat-smile curve!
    cd = bpy.data.curves.new("Poko_MouthCurve", type="CURVE")
    cd.dimensions = "3D"; cd.bevel_depth = 0.0024; cd.bevel_resolution = 4
    sp = cd.splines.new("BEZIER")
    pts = [(-0.016, -0.081, -0.008), (-0.008, -0.083, -0.014), (0.0, -0.0835, -0.008), (0.008, -0.083, -0.014), (0.016, -0.081, -0.008)]
    sp.bezier_points.add(len(pts) - 1)
    for i, pt in enumerate(pts):
        bp = sp.bezier_points[i]; bp.co = pt
        bp.handle_left_type = "AUTO"; bp.handle_right_type = "AUTO"
    m_obj = bpy.data.objects.new("Poko_Mouth", cd)
    coll.objects.link(m_obj); m_obj.parent = root
    m_obj.data.materials.append(mouth_mat)

    # 4 delicate floating 4-point glowing starlight sparkles around Poko & Luna!
    spark_mat = make_emit_mat("Starlight_Sparkle", (0.72, 0.98, 1.0), 3.4)
    spark_locs = [
        ((-0.56, -0.08, 1.50), 0.030),
        ((-0.31, -0.04, 1.56), 0.020),
        (( 0.44, -0.05, 1.46), 0.026),
        (( 0.50,  0.02, 1.18), 0.018),
    ]
    for idx, (loc, rad) in enumerate(spark_locs):
        bm = bmesh.new()
        v_top = bm.verts.new((0, 0, rad)); v_bot = bm.verts.new((0, 0, -rad))
        v_lft = bm.verts.new((-rad * 0.85, 0, 0)); v_rgt = bm.verts.new((rad * 0.85, 0, 0))
        v_frt = bm.verts.new((0, -rad * 0.28, 0)); v_bck = bm.verts.new((0, rad * 0.28, 0))
        m_tl = bm.verts.new((-rad * 0.22, 0, rad * 0.22)); m_tr = bm.verts.new((rad * 0.22, 0, rad * 0.22))
        m_bl = bm.verts.new((-rad * 0.22, 0, -rad * 0.22)); m_br = bm.verts.new((rad * 0.22, 0, -rad * 0.22))
        ring = [v_top, m_tr, v_rgt, m_br, v_bot, m_bl, v_lft, m_tl]
        for i in range(len(ring)):
            a, b = ring[i], ring[(i + 1) % len(ring)]
            bm.faces.new((v_frt, a, b)); bm.faces.new((v_bck, b, a))
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        me = bpy.data.meshes.new(f"Sparkle_{idx}"); bm.to_mesh(me); bm.free()
        sp_o = bpy.data.objects.new(f"Sparkle_{idx}", me)
        sp_o.location = Vector(loc); coll.objects.link(sp_o); sp_o.data.materials.append(spark_mat)

    return root


def build_starlight_stage():
    """Sleek minimalist Starlight Cyber-Idol circular pedestal flush at Z = 0.000 + dark reflective studio floor!"""
    coll = bpy.data.collections.new("Starlight_Stage")
    bpy.context.scene.collection.children.link(coll)

    # Top pedestal disc flush at Z = 0.000 (top face at Z = 0.000 so Luna's boots plant 100% flush!)
    bpy.ops.mesh.primitive_cylinder_add(vertices=96, radius=0.46, depth=0.042, location=(0, 0, -0.021))
    disc = bpy.context.active_object
    disc.name = "Stage_Disc"
    for c in list(disc.users_collection): c.objects.unlink(disc)
    coll.objects.link(disc)
    bev = disc.modifiers.new("Bevel", "BEVEL")
    bev.width = 0.006; bev.segments = 3
    disc.data.polygons.foreach_set("use_smooth", [True] * len(disc.data.polygons))

    mat_disc = bpy.data.materials.new("Stage_Obsidian")
    mat_disc.use_nodes = True
    bsdf = mat_disc.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (0.045, 0.048, 0.082, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.24
    bsdf.inputs["Metallic"].default_value = 0.35
    disc.data.materials.append(mat_disc)

    # Outer glowing electric cyan LED stage trim ring
    bpy.ops.mesh.primitive_torus_add(
        major_segments=96, minor_segments=16,
        major_radius=0.462, minor_radius=0.0055,
        location=(0, 0, -0.004)
    )
    ring = bpy.context.active_object
    ring.name = "Stage_CyanRing"
    for c in list(ring.users_collection): c.objects.unlink(ring)
    coll.objects.link(ring)
    ring.data.polygons.foreach_set("use_smooth", [True] * len(ring.data.polygons))

    mat_ring = bpy.data.materials.new("Stage_CyanLED")
    mat_ring.use_nodes = True
    rnt = mat_ring.node_tree; rnt.nodes.clear()
    ro = rnt.nodes.new("ShaderNodeOutputMaterial")
    rem = rnt.nodes.new("ShaderNodeEmission")
    rem.inputs["Color"].default_value = (0.28, 0.94, 1.0, 1.0)
    rem.inputs["Strength"].default_value = 3.2
    rnt.links.new(rem.outputs["Emission"], ro.inputs["Surface"])
    ring.data.materials.append(mat_ring)

    # Subtle outer base ring below disc
    bpy.ops.mesh.primitive_cylinder_add(vertices=96, radius=0.54, depth=0.026, location=(0, 0, -0.055))
    sub = bpy.context.active_object
    sub.name = "Stage_SubBase"
    for c in list(sub.users_collection): c.objects.unlink(sub)
    coll.objects.link(sub)
    sub.data.polygons.foreach_set("use_smooth", [True] * len(sub.data.polygons))
    sub.data.materials.append(mat_disc)

    # Seamless radial-fading studio floor disc (ZERO harsh horizon cut across background!)
    bpy.ops.mesh.primitive_circle_add(vertices=96, radius=2.8, fill_type="NGON", location=(0, 0, -0.068))
    flr = bpy.context.active_object
    flr.name = "Studio_Floor"
    for c in list(flr.users_collection): c.objects.unlink(flr)
    coll.objects.link(flr)
    mat_flr = bpy.data.materials.new("Studio_FloorMat")
    mat_flr.use_nodes = True
    fnt = mat_flr.node_tree; fnt.nodes.clear()
    fo = fnt.nodes.new("ShaderNodeOutputMaterial")
    fb = fnt.nodes.new("ShaderNodeBsdfPrincipled")
    fb.inputs["Base Color"].default_value = (0.042, 0.048, 0.088, 1.0)
    fb.inputs["Roughness"].default_value = 0.36
    ft = fnt.nodes.new("ShaderNodeBsdfTransparent")
    fmix = fnt.nodes.new("ShaderNodeMixShader")
    tc = fnt.nodes.new("ShaderNodeTexCoord")
    vlen = fnt.nodes.new("ShaderNodeVectorMath")
    vlen.operation = "LENGTH"
    fnt.links.new(tc.outputs["Object"], vlen.inputs[0])
    framp = fnt.nodes.new("ShaderNodeValToRGB")
    framp.color_ramp.interpolation = "B_SPLINE"
    framp.color_ramp.elements[0].position = 0.22   # solid under pedestal (r <= 0.62m)
    framp.color_ramp.elements[0].color = (0.0, 0.0, 0.0, 1.0)
    framp.color_ramp.elements[1].position = 0.92   # smoothly dissolves into studio backdrop!
    framp.color_ramp.elements[1].color = (1.0, 1.0, 1.0, 1.0)
    # Divide length by 2.8m radius
    fdiv = fnt.nodes.new("ShaderNodeMath")
    fdiv.operation = "DIVIDE"; fdiv.inputs[1].default_value = 2.8
    fnt.links.new(vlen.outputs["Value"], fdiv.inputs[0])
    fnt.links.new(fdiv.outputs["Value"], framp.inputs["Fac"])
    fnt.links.new(framp.outputs["Color"], fmix.inputs["Fac"])
    fnt.links.new(fb.outputs["BSDF"], fmix.inputs[1])
    fnt.links.new(ft.outputs["BSDF"], fmix.inputs[2])
    fnt.links.new(fmix.outputs["Shader"], fo.inputs["Surface"])
    flr.data.materials.append(mat_flr)


def setup_studio_lighting_and_compositor():
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    scene.eevee.taa_render_samples = 96
    scene.render.image_settings.file_format = "PNG"
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.0

    # Clean Starlight Studio Gradient World (deep luminous indigo-slate top -> soft lavender-indigo horizon)
    # Gives RAZOR contrast for BOTH silver-white hair/white boots AND dark charcoal-navy jacket/socks!
    w = bpy.data.worlds.new("Starlight_Studio_World")
    scene.world = w
    w.use_nodes = True
    nt = w.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Strength"].default_value = 1.0

    tc = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["Generated"], sep.inputs["Vector"])

    # Clean bright-enough twilight indigo-lavender studio gradient (looks like a commercial Good Smile / VTuber showcase!)
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.interpolation = "B_SPLINE"
    e0 = ramp.color_ramp.elements[0]
    e0.position = 0.0;  e0.color = (0.075, 0.082, 0.145, 1.0)
    e1 = ramp.color_ramp.elements.new(0.42)
    e1.color = (0.145, 0.165, 0.275, 1.0)
    e2 = ramp.color_ramp.elements[2]
    e2.position = 0.92; e2.color = (0.105, 0.125, 0.225, 1.0)
    nt.links.new(sep.outputs["Z"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bg.inputs["Color"])
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])

    # Balanced 3-Point Anime Studio Lighting (drives the 2-tone cel ShaderToRGB ramp cleanly!)
    def add_sun(nm, rot, en, col=(1, 1, 1)):
        ld = bpy.data.lights.new(nm, type="SUN")
        ld.energy = en; ld.color = col; ld.angle = math.radians(12.0)
        lo = bpy.data.objects.new(nm, ld)
        lo.rotation_euler = tuple(math.radians(a) for a in rot)
        scene.collection.objects.link(lo)

    add_sun("Key_Front",  (42, 0, -24), 2.4, (1.0, 0.99, 0.97))
    add_sun("Fill_Side",  (30, 0,  62), 0.9, (0.86, 0.92, 1.0))
    add_sun("Rim_Back",   (45, 0, 155), 1.4, (0.80, 0.94, 1.0))

    # Blender 5.3 Native Compositor Bloom (makes Cyan LEDs + Starlight Sparkles + Stage Ring glow!)
    scene.use_nodes = True
    try:
        # Remove any existing effects cleanly
        while len(scene.compositor_effects) > 0:
            scene.compositor_effects.remove(scene.compositor_effects[0])
        ng = bpy.data.node_groups.new("StarlightBloom_NG", "CompositorNodeTree")
        ng.interface.new_socket(name="Image", in_out="INPUT", socket_type="NodeSocketColor")
        ng.interface.new_socket(name="Image", in_out="OUTPUT", socket_type="NodeSocketColor")
        gi = ng.nodes.new("NodeGroupInput")
        go = ng.nodes.new("NodeGroupOutput")
        glare = ng.nodes.new("CompositorNodeGlare")
        glare.inputs["Type"].default_value = "Bloom"
        glare.inputs["Quality"].default_value = "High"
        glare.inputs["Threshold"].default_value = 1.15
        glare.inputs["Strength"].default_value = 0.26
        glare.inputs["Size"].default_value = 0.65
        ng.links.new(gi.outputs["Image"], glare.inputs["Image"])
        ng.links.new(glare.outputs["Image"], go.inputs["Image"])
        eff = scene.compositor_effects.new("StarlightBloom")
        eff.node_group = ng
        print("COMPOSITOR_BLOOM_READY")
    except Exception as e:
        print("BLOOM_FALLBACK_WARN:", e)


def render_all_studio_views(luna):
    scene = bpy.context.scene
    scene.render.resolution_x = 1600
    scene.render.resolution_y = 1600

    # Measure exact head center for razor-sharp portrait framing
    z_max = max(v.co.z for v in luna.data.vertices)
    face_z = z_max - 0.195

    shots = [
        ("01_hero_front_34.png",   (-0.88, -2.95, 0.90), (-0.04, 0.0, 0.82), 62.0),
        ("02_face_closeup.png",    (-0.18, -0.88, face_z + 0.02), (0.0, 0.0, face_z), 88.0),
        ("03_upper_broadcast.png", (-0.34, -1.58, 1.24), (-0.08, 0.0, 1.20), 68.0),
        ("04_front_straight.png",  ( 0.00, -3.15, 0.84), ( 0.00, 0.0, 0.80), 64.0),
        ("05_side_profile.png",    ( 3.10, -0.18, 0.84), ( 0.00, 0.0, 0.80), 64.0),
        ("06_rear_turnaround.png", ( 0.45,  3.05, 0.88), ( 0.00, 0.0, 0.80), 64.0),
    ]

    hero_cam = None
    for fname, loc, tgt, lens in shots:
        cd = bpy.data.cameras.new(fname[:-4])
        cd.lens = lens
        co = bpy.data.objects.new(fname[:-4], cd)
        co.location = Vector(loc)
        co.rotation_euler = (Vector(tgt) - co.location).to_track_quat("-Z", "Y").to_euler()
        scene.collection.objects.link(co)
        scene.camera = co
        if fname == "01_hero_front_34.png":
            hero_cam = co
        out_p = os.path.join(RENDER_DIR, fname)
        scene.render.filepath = out_p
        bpy.ops.render.render(write_still=True)
        print(f"RENDERED: {out_p}")

    # 7. Lossless Clay Sculpt Beauty Render via ViewLayer material_override (zero material mutation!)
    clay_mat = bpy.data.materials.new("_ClayBeautyOverride")
    clay_mat.use_nodes = True
    cb = clay_mat.node_tree.nodes.get("Principled BSDF")
    cb.inputs["Base Color"].default_value = (0.64, 0.66, 0.72, 1.0)
    cb.inputs["Roughness"].default_value = 0.34
    scene.camera = hero_cam
    bpy.context.view_layer.material_override = clay_mat
    clay_p = os.path.join(RENDER_DIR, "07_clay_sculpt_beauty.png")
    scene.render.filepath = clay_p
    bpy.ops.render.render(write_still=True)
    bpy.context.view_layer.material_override = None
    bpy.data.materials.remove(clay_mat)
    print(f"RENDERED_CLAY: {clay_p}")

    # Keep Hero Front 3/4 as default active camera in saved .blend!
    scene.camera = hero_cam


def export_portable_assets(luna):
    # Pack ALL external 4K textures inside luna_vtuber_v4.blend!
    bpy.ops.file.pack_all()
    bpy.ops.wm.save_as_mainfile(filepath=OUT_BLEND)
    print(f"SAVED_PACKED_BLEND: {OUT_BLEND}")

    # Also export a clean PBR-compatible GLB (Luna + Poko + Stage) using Principled BSDF temporarily for GLB compatibility!
    orig_mat = luna.data.materials[0]
    glb_mat = bpy.data.materials.new("Luna_V4_GLB_PBR")
    glb_mat.use_nodes = True
    nt = glb_mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    bsdf.inputs["Roughness"].default_value = 0.68
    bsdf.inputs["Specular IOR Level"].default_value = 0.15
    tex_a = nt.nodes.new("ShaderNodeTexImage")
    tex_a.image = bpy.data.images.load(ALBEDO_4K, check_existing=True)
    tex_e = nt.nodes.new("ShaderNodeTexImage")
    tex_e.image = bpy.data.images.load(EMISSIVE_4K, check_existing=True)
    nt.links.new(tex_a.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(tex_e.outputs["Color"], bsdf.inputs["Emission Color"])
    bsdf.inputs["Emission Strength"].default_value = 2.2
    luna.data.materials[0] = glb_mat

    bpy.ops.object.select_all(action="DESELECT")
    luna.select_set(True)
    for o in bpy.data.objects:
        if o.type == "MESH" and (o.name.startswith("Poko_") or o.name.startswith("Stage_") or o.name.startswith("Sparkle_")):
            o.select_set(True)
    bpy.ops.export_scene.gltf(
        filepath=OUT_GLB,
        export_format="GLB",
        use_selection=True,
        export_apply=True,
    )
    print(f"EXPORTED_GLB: {OUT_GLB}")

    # Restore studio anime NPR material and re-save clean packed .blend
    luna.data.materials[0] = orig_mat
    bpy.data.materials.remove(glb_mat)
    bpy.ops.file.pack_all()
    bpy.ops.wm.save_as_mainfile(filepath=OUT_BLEND)


def main():
    global CLEAN_BLEND, ALBEDO_4K, EMISSIVE_4K, RENDER_DIR, OUT_BLEND, OUT_GLB
    ap = argparse.ArgumentParser()
    ap.add_argument("--clean-blend", default=CLEAN_BLEND)
    ap.add_argument("--albedo", default=ALBEDO_4K)
    ap.add_argument("--emissive", default=EMISSIVE_4K)
    ap.add_argument("--out-dir", default=RENDER_DIR)
    ap.add_argument("--out-blend", default=OUT_BLEND)
    ap.add_argument("--out-glb", default=OUT_GLB)
    ap.add_argument("--no-poko", action="store_true", help="Omit Luna's floating Poko mascot (for other characters)")
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    args = ap.parse_args(argv)

    CLEAN_BLEND = args.clean_blend
    ALBEDO_4K = args.albedo
    EMISSIVE_4K = args.emissive
    RENDER_DIR = args.out_dir
    OUT_BLEND = args.out_blend
    OUT_GLB = args.out_glb
    os.makedirs(RENDER_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(OUT_BLEND)), exist_ok=True)
    os.makedirs(os.path.dirname(os.path.abspath(OUT_GLB)), exist_ok=True)

    luna = load_base_scene()
    apply_spherical_face_normals(luna)
    build_luna_anime_material(luna)
    if not args.no_poko:
        build_3d_poko_mascot()
    build_starlight_stage()
    setup_studio_lighting_and_compositor()
    render_all_studio_views(luna)
    export_portable_assets(luna)
    print("V4_FINAL_ASSEMBLE_OK")


if __name__ == "__main__":
    main()
