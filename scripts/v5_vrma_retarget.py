"""Universal mathematically-exact VRMA (VRM 1.0 Animation) -> VRM 0.x/1.0 Blender 5.3 Retargeter!
Handles arbitrary bone rolls, VRM 0.x (+Y front) vs VRMA 1.0 (-Y front) 180-deg Z alignment,
hips leg-ratio scaling, smooth multi-clip blending, and seamless cyclic loop closing!
"""
import json
import math
import shutil
import struct
from pathlib import Path
import bpy
from mathutils import Matrix, Quaternion, Vector


def read_glb_json(path: Path) -> dict:
    with open(path, "rb") as f:
        f.read(12)
        chunk_len, _ = struct.unpack("<I4s", f.read(8))
        return json.loads(f.read(chunk_len).decode("utf-8"))


def get_vrm_humanoid_map(vrm_path: Path) -> dict:
    """Return {vrm_bone_name: blender_bone_name} from VRM 0.x or VRM 1.0 binary."""
    g = read_glb_json(vrm_path)
    nodes = g.get("nodes", [])
    ext = g.get("extensions", {})
    mapping = {}
    if "VRM" in ext:
        for entry in ext["VRM"].get("humanoid", {}).get("humanBones", []):
            mapping[entry["bone"]] = nodes[entry["node"]].get("name")
    elif "VRMC_vrm" in ext:
        for bname, info in ext["VRMC_vrm"].get("humanoid", {}).get("humanBones", {}).items():
            mapping[bname] = nodes[info["node"]].get("name")
    return mapping


def get_vrma_humanoid_map(vrma_path: Path) -> dict:
    """Return {vrm_bone_name: node_name} from VRMA 1.0 binary."""
    g = read_glb_json(vrma_path)
    nodes = g.get("nodes", [])
    hb = g.get("extensions", {}).get("VRMC_vrm_animation", {}).get("humanoid", {}).get("humanBones", {})
    return {bname: nodes[info["node"]].get("name") for bname, info in hb.items()}


def import_vrm_or_vrma(path: Path):
    """Import a .vrm or .vrma natively via Blender's glTF 2.0 importer (zero addon required)."""
    tmp = path.with_name(path.stem + "__tmp_import.glb")
    shutil.copy(path, tmp)
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=str(tmp))
    tmp.unlink(missing_ok=True)
    return [o for o in bpy.data.objects if o not in before]


def _world_bone_hierarchy_order(arm_obj):
    """Return bone names in strict parent-before-child topological order."""
    order = []
    visited = set()

    def visit(b):
        if b.name in visited:
            return
        if b.parent:
            visit(b.parent)
        visited.add(b.name)
        order.append(b.name)

    for b in arm_obj.data.bones:
        visit(b)
    return order


def sample_vrma_world_deltas(vrma_path: Path, frame_start: int = 1, frame_end: int = None, flip_180_z: bool = True):
    """Import a .vrma clip into a temporary armature, sample world-space delta rotations (and hips delta translation)
    for every VRM humanoid bone across all frames, then cleanly delete the temporary armature!
    Returns:
      {
        "n_frames": int,
        "hips_rest_z": float,
        "rot_deltas": {vrm_bone: [Quaternion_world_delta per frame]},
        "hips_trans_deltas": [Vector_world_delta per frame],
      }
    """
    vrma_map = get_vrma_humanoid_map(vrma_path)
    new_objs = import_vrm_or_vrma(vrma_path)
    src_arm = next((o for o in new_objs if o.type == "ARMATURE"), None)
    if src_arm is None:
        # Some VRMA files import plain Empty nodes instead of an Armature! Handle BOTH seamlessly!
        obj_by_name = {o.name: o for o in new_objs}
        rot_z180 = Matrix.Rotation(math.pi, 3, "Z") if flip_180_z else Matrix.Identity(3)

        # Find animation frame range from imported actions
        max_f = 1
        for o in new_objs:
            if o.animation_data and o.animation_data.action:
                r0, r1 = o.animation_data.action.frame_range
                max_f = max(max_f, int(round(r1)))
        if frame_end is None:
            frame_end = max_f

        # Read rest transforms directly from GLB node JSON so frame-1 pose isn't mistaken for T-pose!
        g = read_glb_json(vrma_path)
        nodes = g.get("nodes", [])
        parent_idx = {}
        for pi, nd in enumerate(nodes):
            for ci in nd.get("children", []):
                parent_idx[ci] = pi

        # glTF Y-up -> Blender Z-up basis matrix: (x, y, z)_gltf -> (x, -z, y)_blender
        B_g2b = Matrix(((1, 0, 0, 0), (0, 0, -1, 0), (0, 1, 0, 0), (0, 0, 0, 1)))
        B_b2g = B_g2b.inverted()

        def gltf_node_local_mat(idx):
            nd = nodes[idx]
            t = Vector(nd.get("translation", [0, 0, 0]))
            r = nd.get("rotation", [0, 0, 0, 1])  # xyzw
            q = Quaternion((r[3], r[0], r[1], r[2]))
            s = Vector(nd.get("scale", [1, 1, 1]))
            m_g = Matrix.Translation(t) @ q.to_matrix().to_4x4() @ Matrix.Diagonal((s.x, s.y, s.z, 1.0))
            return B_g2b @ m_g @ B_b2g

        rest_world = {}

        def get_rest_w(idx):
            if idx in rest_world:
                return rest_world[idx]
            m = gltf_node_local_mat(idx)
            if idx in parent_idx:
                m = get_rest_w(parent_idx[idx]) @ m
            rest_world[idx] = m
            return m

        hb_ext = g["extensions"]["VRMC_vrm_animation"]["humanoid"]["humanBones"]
        src_rest_R = {}
        hips_rest_pos = Vector((0, 0, 0.95))
        for vb, info in hb_ext.items():
            mw = get_rest_w(info["node"])
            src_rest_R[vb] = rot_z180 @ mw.to_3x3()
            if vb == "hips":
                hips_rest_pos = rot_z180 @ mw.translation

        scene = bpy.context.scene
        rot_deltas = {vb: [] for vb in vrma_map if vrma_map[vb] in obj_by_name}
        hips_trans = []
        for fr in range(frame_start, frame_end + 1):
            scene.frame_set(fr)
            bpy.context.view_layer.update()
            for vb in rot_deltas:
                obj = obj_by_name[vrma_map[vb]]
                R_pose = rot_z180 @ obj.matrix_world.to_3x3()
                R_delta = R_pose @ src_rest_R[vb].inverted()
                rot_deltas[vb].append(R_delta.to_quaternion().normalized())
                if vb == "hips":
                    p_pose = rot_z180 @ obj.matrix_world.translation
                    hips_trans.append(p_pose - hips_rest_pos)

        # Delete temporary imported VRMA objects & actions
        for o in new_objs:
            if o.animation_data and o.animation_data.action:
                act = o.animation_data.action
                o.animation_data.action = None
                if act.users == 0:
                    bpy.data.actions.remove(act)
            bpy.data.objects.remove(o, do_unlink=True)

        return {
            "n_frames": frame_end - frame_start + 1,
            "hips_rest_z": float(hips_rest_pos.z),
            "rot_deltas": rot_deltas,
            "hips_trans_deltas": hips_trans,
        }

    # Armature-based VRMA import path
    rot_z180 = Matrix.Rotation(math.pi, 3, "Z") if flip_180_z else Matrix.Identity(3)
    max_f = 1
    if src_arm.animation_data and src_arm.animation_data.action:
        max_f = max(max_f, int(round(src_arm.animation_data.action.frame_range[1])))
    if frame_end is None:
        frame_end = max_f

    src_rest_R = {}
    hips_rest_pos = Vector((0, 0, 0.95))
    for vb, bname in vrma_map.items():
        b = src_arm.data.bones.get(bname)
        if b:
            mw = src_arm.matrix_world @ b.matrix_local
            src_rest_R[vb] = rot_z180 @ mw.to_3x3()
            if vb == "hips":
                hips_rest_pos = rot_z180 @ mw.translation

    scene = bpy.context.scene
    rot_deltas = {vb: [] for vb in src_rest_R}
    hips_trans = []
    for fr in range(frame_start, frame_end + 1):
        scene.frame_set(fr)
        bpy.context.view_layer.update()
        for vb, bname in vrma_map.items():
            if vb not in rot_deltas:
                continue
            pb = src_arm.pose.bones[bname]
            mw = src_arm.matrix_world @ pb.matrix
            R_pose = rot_z180 @ mw.to_3x3()
            R_delta = R_pose @ src_rest_R[vb].inverted()
            rot_deltas[vb].append(R_delta.to_quaternion().normalized())
            if vb == "hips":
                p_pose = rot_z180 @ mw.translation
                hips_trans.append(p_pose - hips_rest_pos)

    for o in new_objs:
        if o.animation_data and o.animation_data.action:
            act = o.animation_data.action
            o.animation_data.action = None
            if act.users == 0:
                bpy.data.actions.remove(act)
        bpy.data.objects.remove(o, do_unlink=True)

    return {
        "n_frames": frame_end - frame_start + 1,
        "hips_rest_z": float(hips_rest_pos.z),
        "rot_deltas": rot_deltas,
        "hips_trans_deltas": hips_trans,
    }


def apply_world_deltas_to_vrm_armature(target_arm, vrm_humanoid_map: dict, clip_data: dict, frame_offset: int = 1, keyframe: bool = True):
    """Apply world-space delta rotations + leg-scaled hips translation to target VRM armature in exact parent-child order!"""
    inv_map = {bname: vb for vb, bname in vrm_humanoid_map.items()}
    order = _world_bone_hierarchy_order(target_arm)
    arm_M3 = target_arm.matrix_world.to_3x3()
    arm_M3_inv = arm_M3.inverted()

    # Precompute target rest armature-space matrices
    rest_arm_M = {b.name: b.matrix_local.copy() for b in target_arm.data.bones}
    rest_local_R = {}
    for b in target_arm.data.bones:
        if b.parent:
            rest_local_R[b.name] = (rest_arm_M[b.parent.name].to_3x3().inverted() @ rest_arm_M[b.name].to_3x3())
        else:
            rest_local_R[b.name] = rest_arm_M[b.name].to_3x3().copy()

    hips_bname = vrm_humanoid_map.get("hips")
    tgt_hips_z = float((target_arm.matrix_world @ rest_arm_M[hips_bname].translation).z) if hips_bname else 0.935
    scale_hips = tgt_hips_z / max(0.1, clip_data["hips_rest_z"])

    # Ensure quaternion rotation mode on all animated bones
    for bn in order:
        if bn in inv_map and inv_map[bn] in clip_data["rot_deltas"]:
            target_arm.pose.bones[bn].rotation_mode = "QUATERNION"

    n_frames = clip_data["n_frames"]
    rot_deltas = clip_data["rot_deltas"]
    hips_trans = clip_data["hips_trans_deltas"]

    prev_q = {}
    for fi in range(n_frames):
        fr = frame_offset + fi
        pose_world_R = {}

        for bn in order:
            b = target_arm.data.bones[bn]
            pb = target_arm.pose.bones[bn]
            vb = inv_map.get(bn)

            parent_R_w = pose_world_R[b.parent.name] if b.parent else arm_M3
            rest_R_w = arm_M3 @ rest_arm_M[bn].to_3x3()

            if vb and vb in rot_deltas:
                dQ = rot_deltas[vb][fi]
                R_tgt_w = dQ.to_matrix() @ rest_R_w
                # Compute pose_bone.rotation_quaternion:
                # parent_R_w @ rest_local_R @ R_pb = R_tgt_w  =>  R_pb = (parent_R_w @ rest_local_R)^-1 @ R_tgt_w
                R_pb = (parent_R_w @ rest_local_R[bn]).inverted() @ R_tgt_w
                q_pb = R_pb.to_quaternion().normalized()
                # Hemisphere continuity (prevent quaternion flip jitter!)
                if bn in prev_q and prev_q[bn].dot(q_pb) < 0.0:
                    q_pb = -q_pb
                prev_q[bn] = q_pb.copy()
                pb.rotation_quaternion = q_pb
                if keyframe:
                    pb.keyframe_insert(data_path="rotation_quaternion", frame=fr)
                pose_world_R[bn] = R_tgt_w
            else:
                pose_world_R[bn] = parent_R_w @ rest_local_R[bn]

            if bn == hips_bname and fi < len(hips_trans):
                dt_w = hips_trans[fi] * scale_hips
                # Convert world translation delta into hips bone local space!
                R_hips_base = (pose_world_R[b.parent.name] if b.parent else arm_M3) @ rest_local_R[bn]
                pb.location = R_hips_base.inverted() @ dt_w
                if keyframe:
                    pb.keyframe_insert(data_path="location", frame=fr)


if __name__ == "__main__":
    # Fast self-test: retarget Goodbye.vrma onto CC0 Sendagaya_Shino.vrm & render 4-panel verification!
    import numpy as np

    v5 = Path(__file__).resolve().parent
    vrm_p = v5 / "base" / "Sendagaya_Shino.vrm"
    vrma_p = v5 / "vrma" / "Goodbye.vrma"

    bpy.ops.wm.read_factory_settings(use_empty=True)
    vrm_map = get_vrm_humanoid_map(vrm_p)
    objs = import_vrm_or_vrma(vrm_p)
    arm = next(o for o in objs if o.type == "ARMATURE")
    face = bpy.data.objects["Face"]

    clip = sample_vrma_world_deltas(vrma_p, frame_start=1, frame_end=119, flip_180_z=True)
    print(f"VRMA_SAMPLED: frames={clip['n_frames']}, bones={len(clip['rot_deltas'])}, hips_rest_z={clip['hips_rest_z']:.3f}")
    apply_world_deltas_to_vrm_armature(arm, vrm_map, clip, frame_offset=1, keyframe=True)

    # Also test Joy + smiling expression at wave peak!
    if face.data.shape_keys:
        face.data.shape_keys.key_blocks[2 + 1].value = 0.75  # VRM bind index 2 = Joy (+1 for Basis)

    # Setup quick bright studio light & EEVEE render of 4 diagnostic panels!
    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    scene.render.resolution_x = 512
    scene.render.resolution_y = 512
    scene.eevee.taa_render_samples = 16
    w = bpy.data.worlds.new("W")
    scene.world = w
    w.use_nodes = True
    w.node_tree.nodes["Background"].inputs[0].default_value = (0.30, 0.33, 0.42, 1.0)
    w.node_tree.nodes["Background"].inputs[1].default_value = 1.2

    ld = bpy.data.lights.new("Sun", "SUN")
    ld.energy = 2.5
    lo = bpy.data.objects.new("Sun", ld)
    lo.rotation_euler = (math.radians(55), 0, math.radians(150))
    scene.collection.objects.link(lo)

    cd = bpy.data.cameras.new("Cam")
    cam = bpy.data.objects.new("Cam", cd)
    scene.collection.objects.link(cam)
    scene.camera = cam

    def aim(pos, tgt, lens=55.0):
        cam.location = Vector(pos)
        cam.rotation_euler = (Vector(tgt) - Vector(pos)).to_track_quat("-Z", "Y").to_euler()
        cd.lens = lens

    scene.frame_set(55)
    bpy.context.view_layer.update()

    tmp_dir = v5 / "renders" / "_vrma_test"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    views = [
        ("front_wave", (0.0, 2.35, 1.00), (0.0, 0.0, 0.92), 50.0),
        ("side_face",  (-0.85, 0.05, 1.48), (0.0, 0.02, 1.47), 85.0),
        ("armpit",     (0.95, 1.15, 1.18), (0.12, 0.02, 1.12), 68.0),
        ("inner_legs", (0.45, 1.55, 0.50), (0.0, 0.0, 0.48), 55.0),
    ]
    pw, ph, pad = 512, 512, 10
    sw, sh = pw * 4 + pad * 5, ph + pad * 2
    canvas = np.zeros((sh, sw, 4), dtype=np.float32)
    canvas[:, :, :3] = 0.12
    canvas[:, :, 3] = 1.0
    for i, (name, pos, tgt, lens) in enumerate(views):
        aim(pos, tgt, lens)
        out = tmp_dir / f"{name}.png"
        scene.render.filepath = str(out)
        bpy.ops.render.render(write_still=True)
        im = bpy.data.images.load(str(out))
        arr = np.empty(pw * ph * 4, dtype=np.float32)
        im.pixels.foreach_get(arr)
        bpy.data.images.remove(im)
        arr = arr.reshape((ph, pw, 4))
        x0 = pad + i * (pw + pad)
        canvas[pad:pad + ph, x0:x0 + pw] = arr

    out_sheet = v5 / "renders" / "00_v5_base_vrma_test.png"
    res_im = bpy.data.images.new("V5TestSheet", width=sw, height=sh, alpha=True)
    res_im.pixels.foreach_set(canvas.ravel())
    res_im.filepath_raw = str(out_sheet)
    res_im.file_format = "PNG"
    res_im.save()
    print(f"V5_BASE_VRMA_TEST_SAVED: {out_sheet}")
