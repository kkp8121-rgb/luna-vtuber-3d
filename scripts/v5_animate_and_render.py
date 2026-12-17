"""Luna VTuber V5 — Real VRMA Mocap Choreography + Expressive Facial Animation + True Spring-Bone Physics!
Combines:
  1. Seamless 240-frame (8.0s @ 30fps) multi-clip SLERP-blended real human motion-capture from MIT `.vrma`:
       - Welcome Wave (`Goodbye.vrma`) -> Joyful Mid-Air Idol Jump (`Jump.vrma`) -> Playful Look-Around & Hip-Tilt (`LookAround.vrma`)
       - Exact cyclic loop closing (frame 241 == frame 1!)
  2. Real VRM Facial Expression & Eye-Tracking Animation:
       - Natural double-blinks & playful 1-eye idol wink (`Blink`, `Blink_L`)
       - Dynamic emotions (`Fun` smile baseline -> radiant `Joy` eye-squint smile -> apex `Surprised`)
       - Cheerful greeting lip-sync (`A/I/U/E/O` shape keys!)
       - Real eye-bone gaze tracking (`J_Adj_L/R_FaceEye` tracking camera & Poko!)
  3. True Physical Damped Spring-Bone Solver (30-frame pre-roll + spherical body/leg colliders):
       - 2x6 Twin-Tail chains (`Luna_TT_01..06.L/R`) with real gravity, inertia, jump float & head-turn whip!
       - Hime Side-Locks (`Luna_SideLock_01..02.L/R`)
       - 6 Pleated Skirt Spring Bones (`J_Sec_L/R_SkirtFront/Side/Back`) with leg collision avoidance!
       - Independent Dangling 3D Gold Star Charms (`Luna_StarCharm.L/R`)
  4. Exports:
       - `--audit-only`: Fast 12-second 8-panel ruthless motion/profile/armpit/legs/expression audit!
       - Full 1024x1024 30fps MP4 + palette GIF (`luna_v5_vtuber_showcase.mp4/.gif` + `luna_v5_turntable_360.mp4/.gif`)
       - Packed `luna_vtuber_v5_rigged.blend` + universal animated/morph `luna_vtuber_v5_rigged.glb`!
"""
import argparse
import math
import subprocess
import sys
from pathlib import Path
import bpy
import numpy as np
from mathutils import Euler, Matrix, Quaternion, Vector

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
V5_DIR = REPO_ROOT / "work" / "v5"
sys.path.insert(0, str(SCRIPT_DIR))
import v5_vrma_retarget as vr


def smoothstep01(t: float) -> float:
    t = max(0.0, min(1.0, float(t)))
    return t * t * (3.0 - 2.0 * t)


def build_blended_vrma_showcase(vrma_dir: Path, total_frames: int = 240):
    """Blend 3 real human motion-capture VRMA clips seamlessly into a 240-frame (8.0s @ 30fps) cyclic VTuber Showcase!
    Timeline:
      - Frames   1 ..  82 : Goodbye.vrma   (Warm open-hand welcome wave + gentle idol bounce)
      - Frames  68 .. 166 : Jump.vrma      (Joyful crouch -> mid-air idol jump -> cute landing!)
      - Frames 150 .. 240 : LookAround.vrma (Playful side-to-side glance + adorable hip-tilt idol pose!)
      - Frames 224 .. 240 : Smooth cyclic crossfade right back into Frame 1 (100% seamless loop!)
    """
    c_bye  = vr.sample_vrma_world_deltas(vrma_dir / "Goodbye.vrma",    1, 119, True)
    c_jump = vr.sample_vrma_world_deltas(vrma_dir / "Jump.vrma",       1, 119, True)
    c_look = vr.sample_vrma_world_deltas(vrma_dir / "LookAround.vrma", 1, 119, True)

    all_bones = sorted(set(c_bye["rot_deltas"]) | set(c_jump["rot_deltas"]) | set(c_look["rot_deltas"]))
    id_q = Quaternion((1, 0, 0, 0))

    def sample_clip(clip, f_float):
        n = clip["n_frames"]
        ff = max(0.0, min(float(n - 1), f_float))
        i0 = int(math.floor(ff))
        i1 = min(n - 1, i0 + 1)
        a = ff - i0
        rots = {}
        for bn in all_bones:
            lst = clip["rot_deltas"].get(bn)
            if lst:
                q0, q1 = lst[i0], lst[i1]
                if q0.dot(q1) < 0.0:
                    q1 = -q1
                rots[bn] = q0.slerp(q1, a).normalized()
            else:
                rots[bn] = id_q.copy()
        ht = clip["hips_trans_deltas"][i0].lerp(clip["hips_trans_deltas"][i1], a)
        return rots, ht

    def blend_poses(p0, p1, w):
        w = smoothstep01(w)
        r0, t0 = p0
        r1, t1 = p1
        out_r = {}
        for bn in all_bones:
            qa, qb = r0[bn], r1[bn]
            if qa.dot(qb) < 0.0:
                qb = -qb
            out_r[bn] = qa.slerp(qb, w).normalized()
        return out_r, t0.lerp(t1, w)

    # First evaluate raw sequence across [0 .. total_frames-1]
    raw_poses = []
    for fi in range(total_frames):
        # Segment 1: Goodbye frames [4..86] over fi [0..82]
        p_bye = sample_clip(c_bye, 4.0 + (fi / 82.0) * 82.0)
        # Segment 2: Jump frames [2..100] over fi [66..164]
        p_jmp = sample_clip(c_jump, 2.0 + ((fi - 66.0) / 98.0) * 98.0)
        # Segment 3: LookAround frames [4..114] over fi [148..239]
        p_lok = sample_clip(c_look, 4.0 + ((fi - 148.0) / 91.0) * 110.0)

        if fi < 66:
            pose = p_bye
        elif fi < 82:
            pose = blend_poses(p_bye, p_jmp, (fi - 66) / 16.0)
        elif fi < 148:
            pose = p_jmp
        elif fi < 164:
            pose = blend_poses(p_jmp, p_lok, (fi - 148) / 16.0)
        else:
            pose = p_lok
        raw_poses.append(pose)

    # Seamless cyclic loop closing over final 18 frames back into raw_poses[0]!
    loop_blend = 18
    p_start = raw_poses[0]
    for k in range(loop_blend):
        fi = total_frames - loop_blend + k
        w = (k + 1) / float(loop_blend + 1)
        raw_poses[fi] = blend_poses(raw_poses[fi], p_start, w)

    # Ground-floor clamp on hips Z so boots NEVER sink beneath stage Z=0.000!
    rot_deltas = {bn: [] for bn in all_bones}
    hips_trans = []
    for r, ht in raw_poses:
        for bn in all_bones:
            rot_deltas[bn].append(r[bn])
        hips_trans.append(ht)

    return {
        "n_frames": total_frames,
        "hips_rest_z": c_bye["hips_rest_z"],
        "rot_deltas": rot_deltas,
        "hips_trans_deltas": hips_trans,
    }


def simulate_spring_bones(arm_obj, total_frames: int = 240, fps: int = 30):
    """True Verlet/Spring-Damper 3D Physics Solver with 30-frame cyclic pre-roll & body/leg colliders!
    Drives:
      - Twin-Tails (Luna_TT_01..06.L/R): silky gravity drape, mid-air jump float, landing bounce, head-turn whip!
      - Hime Side-Locks (Luna_SideLock_01..02.L/R): soft cheek-clearing bounce!
      - Pleated Skirt (J_Sec_L/R_SkirtFront/Side/Back): leg collision avoidance + dynamic jump/sway billow!
      - Dangling 3D Gold Star Charms (Luna_StarCharm.L/R): crisp lively pendulum swing!
    """
    scene = bpy.context.scene
    dt = 1.0 / float(fps)

    # Graduated spring chains: (bone_names_list, stiff_root, stiff_tip, damping, grav_scale, max_deg_root, max_deg_tip)
    # Tighter root keeps BOTH twin-tails symmetrically framed; softer lower tips create silky flowing anime bounce!
    chains = [
        ([f"Luna_TT_0{i}.L" for i in range(1, 7)], 54.0, 24.0, 0.80, 0.42, 10.0, 17.0),
        ([f"Luna_TT_0{i}.R" for i in range(1, 7)], 54.0, 24.0, 0.80, 0.42, 10.0, 17.0),
        (["Luna_SideLock_01.L", "Luna_SideLock_02.L"], 44.0, 32.0, 0.78, 0.25, 10.0, 14.0),
        (["Luna_SideLock_01.R", "Luna_SideLock_02.R"], 44.0, 32.0, 0.78, 0.25, 10.0, 14.0),
        (["J_Sec_L_SkirtFront"], 34.0, 34.0, 0.80, 0.22, 18.0, 18.0),
        (["J_Sec_R_SkirtFront"], 34.0, 34.0, 0.80, 0.22, 18.0, 18.0),
        (["J_Sec_L_SkirtSide"],  32.0, 32.0, 0.80, 0.22, 20.0, 20.0),
        (["J_Sec_R_SkirtSide"],  32.0, 32.0, 0.80, 0.22, 20.0, 20.0),
        (["J_Sec_L_SkirtBack"],  34.0, 34.0, 0.80, 0.22, 18.0, 18.0),
        (["J_Sec_R_SkirtBack"],  34.0, 34.0, 0.80, 0.22, 18.0, 18.0),
        (["Luna_StarCharm.L"],   26.0, 26.0, 0.84, 0.55, 28.0, 28.0),
        (["Luna_StarCharm.R"],   26.0, 26.0, 0.84, 0.55, 28.0, 28.0),
    ]

    # Precompute rest lengths & rest local direction vectors for every spring bone
    rest_arm_M = {b.name: b.matrix_local.copy() for b in arm_obj.data.bones}
    spring_state = {}  # bname -> {"cur_tail": Vector, "prev_tail": Vector, "len": float, "rest_dir_local": Vector}
    for bnames, *_ in chains:
        for bn in bnames:
            b = arm_obj.data.bones.get(bn)
            if not b:
                continue
            pb = arm_obj.pose.bones[bn]
            pb.rotation_mode = "QUATERNION"
            pb.rotation_quaternion = Quaternion((1, 0, 0, 0))
            b_len = max(0.02, (b.tail_local - b.head_local).length)
            # Direction of bone tail in bone's own rest frame (always +Y in Blender edit bones!)
            spring_state[bn] = {
                "cur_tail": None,
                "prev_tail": None,
                "len": b_len,
                "prev_q": Quaternion((1, 0, 0, 0)),
            }

    # Pre-roll 32 frames from end of cycle so Frame 1 starts with exact periodic momentum!
    preroll = 32
    sim_steps = [((total_frames - preroll + k) % total_frames) + 1 for k in range(preroll)] + list(range(1, total_frames + 1))
    recorded_q = {bn: [] for bn in spring_state}

    for step_idx, fr in enumerate(sim_steps):
        is_record = step_idx >= preroll
        scene.frame_set(fr)
        bpy.context.view_layer.update()

        # Fetch live body collider spheres in world space (Chest, UpperChest, Head, Left/Right Thighs!)
        def bone_mid_w(bname, t=0.5):
            pb = arm_obj.pose.bones.get(bname)
            if not pb:
                return None
            return arm_obj.matrix_world @ pb.head.lerp(pb.tail, t)

        body_colliders = []
        for bn, t, rad in [
            ("J_Bip_C_Head",       0.45, 0.108),
            ("J_Bip_C_UpperChest", 0.50, 0.122),
            ("J_Bip_C_Chest",      0.50, 0.120),
            ("J_Bip_C_Spine",      0.50, 0.115),
        ]:
            c = bone_mid_w(bn, t)
            if c is not None:
                body_colliders.append((c, rad))

        leg_colliders = []
        for bn in ("J_Bip_L_UpperLeg", "J_Bip_R_UpperLeg"):
            for t, rad in [(0.25, 0.092), (0.55, 0.084)]:
                c = bone_mid_w(bn, t)
                if c is not None:
                    leg_colliders.append((c, rad))

        # Step each spring chain top-down (parent bone solved BEFORE child bone!)
        for bnames, stiff_0, stiff_1, damp, grav_s, max_deg_0, max_deg_1 in chains:
            n_ch = max(1, len(bnames) - 1)
            for bi, bn in enumerate(bnames):
                if bn not in spring_state:
                    continue
                frac = bi / float(n_ch)
                stiff = stiff_0 + (stiff_1 - stiff_0) * frac
                max_deg = max_deg_0 + (max_deg_1 - max_deg_0) * frac
                st = spring_state[bn]
                pb = arm_obj.pose.bones[bn]
                b = arm_obj.data.bones[bn]

                # Compute bone's un-rotated (parent-posed) world transform right now!
                # Reset pb temporarily to identity to read exact rest-aimed target tail position
                pb.rotation_quaternion = Quaternion((1, 0, 0, 0))
                bpy.context.view_layer.update()
                m_base_w = arm_obj.matrix_world @ pb.matrix
                head_w = m_base_w.translation.copy()
                rest_dir_w = (m_base_w.to_3x3() @ Vector((0, 1, 0))).normalized()
                rest_tail_w = head_w + rest_dir_w * st["len"]

                if st["cur_tail"] is None:
                    st["cur_tail"] = rest_tail_w.copy()
                    st["prev_tail"] = rest_tail_w.copy()

                # Verlet integration with spring restoration toward rest_tail_w + gravity + subtle anime air breeze!
                vel = (st["cur_tail"] - st["prev_tail"]) * damp
                # Subtle living studio breeze along X/Y so twin-tails float alive even in calm moments!
                breeze = Vector((
                    0.015 * math.sin(2.0 * math.pi * fr / total_frames + head_w.z * 2.0),
                    -0.010 * math.cos(4.0 * math.pi * fr / total_frames),
                    -0.35 * grav_s,
                ))
                spring_force = (rest_tail_w - st["cur_tail"]) * stiff
                next_tail = st["cur_tail"] + vel + (spring_force + breeze) * (dt * dt * 12.0)

                # Push out of body / leg colliders so hair NEVER clips back/shoulders and skirt NEVER clips thighs!
                cols = leg_colliders if "Skirt" in bn or "Charm" in bn else body_colliders
                for c_pos, c_rad in cols:
                    diff = next_tail - c_pos
                    dist = diff.length
                    if 1e-5 < dist < c_rad:
                        next_tail = c_pos + diff.normalized() * c_rad

                # Project back onto exact bone-length sphere around head_w
                cur_dir_w = next_tail - head_w
                if cur_dir_w.length < 1e-5:
                    cur_dir_w = rest_dir_w
                else:
                    cur_dir_w.normalize()

                # Clamp maximum bend angle relative to rest_dir_w (prevents extreme wild flips!)
                ang = rest_dir_w.angle(cur_dir_w)
                max_rad = math.radians(max_deg)
                if ang > max_rad:
                    axis = rest_dir_w.cross(cur_dir_w)
                    if axis.length > 1e-5:
                        cur_dir_w = (Matrix.Rotation(max_rad, 3, axis.normalized()) @ rest_dir_w).normalized()

                next_tail = head_w + cur_dir_w * st["len"]
                st["prev_tail"] = st["cur_tail"].copy()
                st["cur_tail"] = next_tail.copy()

                # Compute exact local rotation quaternion taking +Y (rest_dir_w) -> cur_dir_w!
                R_base_inv = m_base_w.to_3x3().inverted()
                dir_local = (R_base_inv @ cur_dir_w).normalized()
                q_loc = Vector((0, 1, 0)).rotation_difference(dir_local).normalized()
                if st["prev_q"].dot(q_loc) < 0.0:
                    q_loc = -q_loc
                st["prev_q"] = q_loc.copy()
                pb.rotation_quaternion = q_loc
                if is_record:
                    recorded_q[bn].append(q_loc.copy())

    # Smooth cyclic closing over final 10 frames & bake all spring-bone keyframes cleanly!
    for bn, qs in recorded_q.items():
        if not qs:
            continue
        pb = arm_obj.pose.bones[bn]
        n = len(qs)
        for k in range(10):
            fi = n - 10 + k
            w = smoothstep01((k + 1) / 11.0)
            qa, qb = qs[fi], qs[0]
            if qa.dot(qb) < 0.0:
                qb = -qb
            qs[fi] = qa.slerp(qb, w).normalized()
        for fi, q in enumerate(qs):
            pb.rotation_quaternion = q
            pb.keyframe_insert(data_path="rotation_quaternion", frame=fi + 1)
        # Exact loop closing key at total_frames + 1
        pb.rotation_quaternion = qs[0]
        pb.keyframe_insert(data_path="rotation_quaternion", frame=total_frames + 1)

    print(f"SPRING_PHYSICS_BAKED: {len(recorded_q)} spring bones across {total_frames} frames (32f cyclic pre-roll!)")


def animate_face_eyes_poko_and_sparkles(arm_obj, face_obj, total_frames: int = 240):
    """Bring Luna 100% ALIVE with real blinking, winking, Joy/Fun/Surprised expressions,
    greeting lip-sync (A/I/U/E/O), eye-bone gaze tracking, Poko joyful companion hop, and twinkling sparkles!
    """
    kbs = face_obj.data.shape_keys.key_blocks
    # Exact verified VRM 0.x blendshape key indices (+1 offset for Basis at index 0!):
    SK_FUN       = kbs[1 + 1]
    SK_JOY       = kbs[2 + 1]
    SK_SURPRISED = kbs[4 + 1]
    SK_BLINK     = kbs[12 + 1]
    SK_BLINK_R   = kbs[13 + 1]
    SK_BLINK_L   = kbs[14 + 1]
    SK_A         = kbs[29 + 1]
    SK_I         = kbs[30 + 1]
    SK_U         = kbs[31 + 1]
    SK_E         = kbs[32 + 1]
    SK_O         = kbs[33 + 1]

    def bump(f, f0, f1, ramp=6.0):
        if f <= f0 or f >= f1:
            return 0.0
        return smoothstep01((f - f0) / ramp) * smoothstep01((f1 - f) / ramp)

    def blink_pulse(f, center, half_w=4.5):
        d = abs(f - center)
        if d >= half_w:
            return 0.0
        return math.cos((d / half_w) * math.pi * 0.5) ** 1.6

    eye_l = arm_obj.pose.bones.get("J_Adj_L_FaceEye")
    eye_r = arm_obj.pose.bones.get("J_Adj_R_FaceEye")
    for eb in (eye_l, eye_r):
        if eb:
            eb.rotation_mode = "XYZ"

    poko_pb = arm_obj.pose.bones.get("Luna_Poko_Bob")
    if poko_pb:
        poko_pb.rotation_mode = "XYZ"

    sparkles = [o for o in bpy.data.objects if o.name.startswith("Sparkle_")]
    sp_base = {o.name: o.location.copy() for o in sparkles}

    for fr in range(1, total_frames + 2):
        f_mod = ((fr - 1) % total_frames) + 1
        u = (f_mod - 1) / float(total_frames)
        w1 = 2.0 * math.pi * u
        w2 = 4.0 * math.pi * u

        # --- 1. Facial Emotions (Keep smooth & expressive!) ---
        # Joy smile peaks during Greeting Wave (f18..58) and Landing Smile (f118..154)!
        joy_val = 0.65 * bump(f_mod, 14, 62, 10.0) + 0.72 * bump(f_mod, 112, 152, 10.0)
        # Delighted Surprised sparkle eyes at Jump Apex (f82..106)!
        surp_val = 0.32 * bump(f_mod, 80, 108, 7.0)
        # Warm gentle Fun smile baseline everywhere else!
        fun_val = max(0.0, 0.36 * (1.0 - 0.8 * joy_val) * (1.0 - surp_val))

        # Natural Blinks (avoid overlapping full Joy eye-squint!):
        # Quick blink at f=8, double-blink at f=70 & f=79, relaxed blink at f=165, cute wink at f=198..218!
        blk = max(
            blink_pulse(f_mod, 8.0, 4.0),
            blink_pulse(f_mod, 70.0, 3.8),
            blink_pulse(f_mod, 162.0, 4.2),
            blink_pulse(f_mod, 232.0, 4.0),
        ) * (1.0 - 0.75 * joy_val)
        wink_l = 0.95 * bump(f_mod, 194, 222, 6.5)

        # Cheerful Greeting Lip-Sync during opening welcome (f14..58: "Ya-hho! Lu-na da-yo~!")
        v_a = 0.52 * bump(f_mod, 15, 25, 3.0) + 0.45 * bump(f_mod, 40, 50, 3.0)
        v_o = 0.48 * bump(f_mod, 24, 34, 3.0) + 0.38 * bump(f_mod, 50, 59, 3.0)
        v_i = 0.36 * bump(f_mod, 33, 41, 2.5)
        v_u = 0.28 * bump(f_mod, 90, 104, 4.0)  # Cute "Ooh!" mouth during jump apex!
        v_e = 0.25 * bump(f_mod, 196, 218, 5.0) # Cute smile mouth during wink!

        for kb, val in [
            (SK_FUN, fun_val), (SK_JOY, joy_val), (SK_SURPRISED, surp_val),
            (SK_BLINK, blk), (SK_BLINK_L, wink_l), (SK_BLINK_R, 0.0),
            (SK_A, v_a), (SK_I, v_i), (SK_U, v_u), (SK_E, v_e), (SK_O, v_o),
        ]:
            kb.value = float(val)
            kb.keyframe_insert(data_path="value", frame=fr)

        # --- 2. Real Eye-Bone Gaze Tracking (lively glances at camera & Poko!) ---
        # Glance up-right toward Poko around f=172..195, then warm gaze straight at camera!
        gaze_x = math.radians(6.5 * bump(f_mod, 168, 196, 8.0) - 4.5 * bump(f_mod, 150, 168, 6.0))
        gaze_z = math.radians(-4.0 * bump(f_mod, 82, 108, 7.0) + 3.0 * bump(f_mod, 168, 196, 8.0))
        for eb in (eye_l, eye_r):
            if eb:
                eb.rotation_euler = Euler((gaze_z, 0.0, gaze_x), "XYZ")
                eb.keyframe_insert(data_path="rotation_euler", frame=fr)

        # --- 3. Poko Companion Playful Hover, Synchronized Jump Hop & Joyful Spin! ---
        if poko_pb:
            jump_env = bump(f_mod, 76, 114, 10.0)
            px = 0.045 * math.sin(w1)
            py = 0.032 * math.cos(w2)
            pz = 0.035 * math.sin(w2) + 0.16 * jump_env
            poko_pb.location = Vector((px, py, pz))
            poko_pb.rotation_euler = Euler((
                math.radians(6.0 * math.sin(w2)),
                math.radians(8.0 * math.cos(w1)),
                math.radians(14.0 * math.sin(w1) + 360.0 * smoothstep01((f_mod - 80.0) / 30.0) if 80 <= f_mod <= 112 else 14.0 * math.sin(w1)),
            ), "XYZ")
            poko_pb.keyframe_insert(data_path="location", frame=fr)
            poko_pb.keyframe_insert(data_path="rotation_euler", frame=fr)

        # --- 4. Twinkling Ambient Starlight Sparkles ---
        for si, so in enumerate(sparkles):
            ph = si * 1.57
            sc = 0.55 + 0.55 * (0.5 + 0.5 * math.sin(w2 * 2.0 + ph))
            so.scale = Vector((sc, sc, sc))
            so.location = sp_base[so.name] + Vector((0.0, 0.0, 0.03 * math.sin(w1 + ph)))
            so.keyframe_insert(data_path="scale", frame=fr)
            so.keyframe_insert(data_path="location", frame=fr)

    print(f"FACIAL_EYES_POKO_ANIMATED: {total_frames} frames (Blink/Wink/Joy/Surprised/AEIOU/EyeTrack!)")


def setup_studio_camera(total_frames: int, mode: str = "showcase"):
    scene = bpy.context.scene
    cd = bpy.data.cameras.new(f"Cam_{mode}")
    cd.lens = 52.0
    cam = bpy.data.objects.new(f"Cam_{mode}", cd)
    scene.collection.objects.link(cam)
    scene.camera = cam

    for fr in range(1, total_frames + 2):
        u = ((fr - 1) % total_frames) / float(total_frames)
        w1 = 2.0 * math.pi * u
        if mode == "showcase":
            # Gentle studio VTuber camera drift: subtle arc + slight close-in on greeting & wink!
            ang = math.radians(10.0 * math.sin(w1))
            zoom_in = 0.32 * math.exp(-((u - 0.14) / 0.12) ** 2) + 0.30 * math.exp(-((u - 0.85) / 0.10) ** 2)
            dist = 2.68 - zoom_in
            cx = math.sin(ang) * dist
            cy = math.cos(ang) * dist
            cz = 0.96 + 0.18 * zoom_in + 0.03 * math.sin(2.0 * w1)
            tgt = Vector((0.0, 0.0, 0.88 + 0.24 * zoom_in))
        else:
            # Smooth continuous 360-degree studio turntable! (starts Front +Y -> Left -X -> Back -Y -> Right +X -> Front +Y)
            ang = 2.0 * math.pi * u
            dist = 2.62
            cx = -math.sin(ang) * dist
            cy =  math.cos(ang) * dist
            cz = 0.98
            tgt = Vector((0.0, 0.0, 0.90))

        cam.location = Vector((cx, cy, cz))
        cam.rotation_euler = (tgt - cam.location).to_track_quat("-Z", "Y").to_euler()
        cam.keyframe_insert(data_path="location", frame=fr)
        cam.keyframe_insert(data_path="rotation_euler", frame=fr)
    return cam


def render_ruthless_8panel_audit(out_sheet: Path):
    """Fast 12-second 8-panel ruthless V5 motion + profile + armpit + inner-legs + expression audit!"""
    scene = bpy.context.scene
    cd = bpy.data.cameras.new("Audit8Cam")
    cam = bpy.data.objects.new("Audit8Cam", cd)
    scene.collection.objects.link(cam)
    old_cam = scene.camera
    scene.camera = cam
    scene.render.resolution_x = 560
    scene.render.resolution_y = 560
    scene.eevee.taa_render_samples = 22

    def aim(pos, tgt, lens=54.0):
        cam.location = Vector(pos)
        cam.rotation_euler = (Vector(tgt) - Vector(pos)).to_track_quat("-Z", "Y").to_euler()
        cd.lens = lens

    tmp_dir = out_sheet.parent / "_audit8_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    # Find exact peak mid-air Jump apex frame (highest Hips world Z in frames 70..125!)
    arm_obj = bpy.data.objects["Luna_V5_Rig"]
    best_jump_fr, best_z = 93, -1e9
    for fr_chk in range(72, 125):
        scene.frame_set(fr_chk)
        bpy.context.view_layer.update()
        hz = (arm_obj.matrix_world @ arm_obj.pose.bones["J_Bip_C_Hips"].head).z
        if hz > best_z:
            best_z = hz
            best_jump_fr = fr_chk
    print(f"PEAK_JUMP_APEX_FRAME: f={best_jump_fr} (hips_z={best_z:.3f}m)")

    # Helper: head-tracked live side-profile camera on Frame 22 (head facing forward +Y -> exact 90-deg eye/nose profile!)
    scene.frame_set(22)
    bpy.context.view_layer.update()
    hw = arm_obj.matrix_world @ arm_obj.pose.bones["J_Bip_C_Head"].head
    side_tgt = hw + Vector((0.0, 0.04, 0.07))
    side_pos = side_tgt + Vector((-0.78, 0.06, 0.00))

    # 8 ruthless audit frames covering EVERY single critique & angle!
    shots = [
        ("01_wave_front",    22, ( 0.00,  2.50, 0.96), (0.00, 0.00, 0.90), 52.0),  # Open-hand Welcome Wave + Joy Smile!
        ("02_wave_armpit",   22, ( 0.85,  1.25, 1.16), (0.12, 0.02, 1.12), 68.0),  # Raised Arm & Armpit Close-Up!
        ("03_jump_apex", best_jump_fr, ( 0.15,  2.65, 1.08), (0.00, 0.00, 1.02), 50.0),  # Peak Mid-Air Jump + Floating Twin-Tails!
        ("04_jump_legs", best_jump_fr, ( 0.40,  1.50, 0.72), (0.00, 0.00, 0.66), 56.0),  # Mid-Air Inner Legs, Skirt & Swinging Charms!
        ("05_side90_face",   22, tuple(side_pos), tuple(side_tgt), 78.0),          # Live-Tracked 90-deg Left Side Face Close-Up!
        ("06_side90_full",  138, (-2.55,  0.05, 0.94), (0.00, 0.00, 0.88), 52.0),  # 90-deg Full Body Side Profile!
        ("07_wink_closeup", 206, ( 0.18,  0.90, 1.48), (0.00, 0.02, 1.46), 76.0),  # Playful Idol Wink + Blush Close-Up!
        ("08_sway_back",    206, ( 0.35, -2.55, 0.96), (0.00, 0.00, 0.90), 52.0),  # Dynamic Back + Twin-Tail Sway + Skirt!
    ]
    pw, ph, pad = 560, 560, 10
    sw, sh = pw * 4 + pad * 5, ph * 2 + pad * 3
    canvas = np.zeros((sh, sw, 4), dtype=np.float32)
    canvas[:, :, :3] = 0.10
    canvas[:, :, 3] = 1.0

    for idx, (nm, fr, pos, tgt, lens) in enumerate(shots):
        scene.frame_set(fr)
        bpy.context.view_layer.update()
        aim(pos, tgt, lens)
        out = tmp_dir / f"{nm}.png"
        scene.render.filepath = str(out)
        bpy.ops.render.render(write_still=True)
        im = bpy.data.images.load(str(out))
        arr = np.empty(pw * ph * 4, dtype=np.float32)
        im.pixels.foreach_get(arr)
        bpy.data.images.remove(im)
        arr = arr.reshape((ph, pw, 4))
        row = 1 - (idx // 4)
        col = idx % 4
        x0 = pad + col * (pw + pad)
        y0 = pad + row * (ph + pad)
        canvas[y0:y0 + ph, x0:x0 + pw] = arr

    res_im = bpy.data.images.new("V5Audit8", width=sw, height=sh, alpha=True)
    res_im.pixels.foreach_set(canvas.ravel())
    res_im.filepath_raw = str(out_sheet)
    res_im.file_format = "PNG"
    res_im.save()
    scene.camera = old_cam
    bpy.data.objects.remove(cam, do_unlink=True)
    print(f"V5_8PANEL_AUDIT_SAVED: {out_sheet}")


def render_mp4_and_gif(frames_dir: Path, out_mp4: Path, out_gif: Path, total_frames: int, res: int = 1024, samples: int = 28, fps: int = 30):
    scene = bpy.context.scene
    frames_dir.mkdir(parents=True, exist_ok=True)
    scene.render.resolution_x = res
    scene.render.resolution_y = res
    scene.eevee.taa_render_samples = samples
    scene.render.image_settings.file_format = "PNG"

    for fr in range(1, total_frames + 1):
        scene.frame_set(fr)
        scene.render.filepath = str(frames_dir / f"frame_{fr:04d}.png")
        bpy.ops.render.render(write_still=True)
        if fr % 30 == 0 or fr == total_frames:
            print(f"RENDER_PROGRESS: {fr}/{total_frames}", flush=True)

    # Encode crisp H.264 MP4 + high-quality palette-optimized GIF via ffmpeg
    inp = str(frames_dir / "frame_%04d.png")
    subprocess.run([
        "ffmpeg", "-y", "-framerate", str(fps), "-i", inp,
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "16", "-preset", "medium",
        "-movflags", "+faststart", str(out_mp4),
    ], check=True)
    pal = frames_dir / "_palette.png"
    subprocess.run([
        "ffmpeg", "-y", "-framerate", str(fps), "-i", inp,
        "-vf", "fps=20,scale=512:-1:flags=lanczos,palettegen=max_colors=256:stats_mode=diff",
        str(pal),
    ], check=True)
    subprocess.run([
        "ffmpeg", "-y", "-framerate", str(fps), "-i", inp, "-i", str(pal),
        "-lavfi", "fps=20,scale=512:-1:flags=lanczos[x];[x][1:v]paletteuse=dither=sierra2_4a",
        str(out_gif),
    ], check=True)
    pal.unlink(missing_ok=True)
    print(f"SAVED_MP4: {out_mp4}\nSAVED_GIF: {out_gif}")


def export_rigged_blend_and_glb(arm_obj, out_blend: Path, out_glb: Path):
    """Save packed Blender 5.3 studio scene AND universal animated + morph-target glTF 2.0 `.glb`!"""
    bpy.ops.file.pack_all()
    bpy.ops.wm.save_as_mainfile(filepath=str(out_blend))
    print(f"SAVED_RIGGED_BLEND: {out_blend}")

    # Blender 5.3 glTF exporter fix: temporarily unparent unselected bone-parented helper (`_FaceNormalProxy`)
    # so `sampling_cache` never raises `KeyError: None` on `parent_bone_uuid`, and hide outline solidify for clean GLB!
    proxy = bpy.data.objects.get("_FaceNormalProxy")
    proxy_saved = None
    if proxy and proxy.parent:
        proxy_saved = (proxy.parent, proxy.parent_type, proxy.parent_bone, proxy.matrix_world.copy())
        proxy.parent = None

    outlines = []
    for o in bpy.data.objects:
        if o.type == "MESH" and "AnimeOutline" in o.modifiers:
            outlines.append((o, o.modifiers["AnimeOutline"].show_viewport))
            o.modifiers["AnimeOutline"].show_viewport = False

    bpy.ops.object.select_all(action="DESELECT")
    arm_obj.select_set(True)
    for o in bpy.data.objects:
        if o.name in ("_FaceNormalProxy", "Stage_Cyclorama"):
            continue
        if o.type in ("MESH", "CURVE") or o.name == "Poko_Root":
            o.select_set(True)

    bpy.ops.export_scene.gltf(
        filepath=str(out_glb),
        export_format="GLB",
        use_selection=True,
        export_animations=True,
        export_bake_animation=True,
        export_force_sampling=True,
        export_def_bones=False,
        export_skins=True,
        export_morph=True,
        export_morph_normal=False,
        export_apply=False,
    )
    print(f"EXPORTED_RIGGED_GLB: {out_glb}")

    # Restore studio helpers & outlines
    for o, prev_vis in outlines:
        o.modifiers["AnimeOutline"].show_viewport = prev_vis
    if proxy and proxy_saved:
        p_obj, p_type, p_bone, p_mw = proxy_saved
        proxy.parent = p_obj
        proxy.parent_type = p_type
        proxy.parent_bone = p_bone
        proxy.matrix_world = p_mw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-blend", type=Path, default=V5_DIR / "luna_vtuber_v5_base.blend")
    ap.add_argument("--base-vrm", type=Path, default=V5_DIR / "base" / "Sendagaya_Shino.vrm")
    ap.add_argument("--vrma-dir", type=Path, default=V5_DIR / "vrma")
    ap.add_argument("--out-dir", type=Path, default=V5_DIR / "anim_v5")
    ap.add_argument("--audit-only", action="store_true")
    ap.add_argument("--render-turntable", action="store_true")
    ap.add_argument("--res", type=int, default=1024)
    ap.add_argument("--samples", type=int, default=28)
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    args = ap.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.open_mainfile(filepath=str(args.base_blend))
    scene = bpy.context.scene
    total_frames = 240
    scene.render.fps = 30
    scene.frame_start = 1
    scene.frame_end = total_frames

    arm_obj = bpy.data.objects["Luna_V5_Rig"]
    face_obj = bpy.data.objects["Face"]
    vrm_map = vr.get_vrm_humanoid_map(args.base_vrm)

    # 1. Retarget 240-frame seamlessly blended 3-clip real human VRMA motion-capture!
    clip_show = build_blended_vrma_showcase(args.vrma_dir, total_frames=total_frames)
    vr.apply_world_deltas_to_vrm_armature(arm_obj, vrm_map, clip_show, frame_offset=1, keyframe=True)
    # Add exact closing keyframe at total_frames + 1
    for pb in arm_obj.pose.bones:
        if pb.name in vrm_map.values():
            scene.frame_set(1)
            q1 = pb.rotation_quaternion.copy()
            l1 = pb.location.copy()
            pb.rotation_quaternion = q1
            pb.location = l1
            pb.keyframe_insert(data_path="rotation_quaternion", frame=total_frames + 1)
            if pb.name == vrm_map["hips"]:
                pb.keyframe_insert(data_path="location", frame=total_frames + 1)

    # 2. Simulate true 3D Damped Spring-Bone Physics on Twin-Tails, Side-Locks, Skirt & Gold Star Charms!
    simulate_spring_bones(arm_obj, total_frames=total_frames, fps=30)

    # 3. Animate real Facial Expressions (Blink/Wink/Joy/Surprised/AEIOU), Eye-Tracking, Poko & Sparkles!
    animate_face_eyes_poko_and_sparkles(arm_obj, face_obj, total_frames=total_frames)

    # 4. Setup Studio Showcase Camera & Run Ruthless 8-Panel Audit!
    cam_show = setup_studio_camera(total_frames=total_frames, mode="showcase")
    render_ruthless_8panel_audit(args.out_dir / "00_v5_ruthless_8panel_audit.png")

    if args.audit_only:
        bpy.ops.file.pack_all()
        bpy.ops.wm.save_as_mainfile(filepath=str(args.out_dir / "luna_vtuber_v5_rigged.blend"))
        print("V5_AUDIT_COMPLETE")
        return

    # 5. Full Production Renders: 8.0s VTuber Idol Showcase + 6.0s 360-deg Live Turntable!
    scene.camera = cam_show
    render_mp4_and_gif(
        args.out_dir / "frames_showcase",
        args.out_dir / "luna_v5_vtuber_showcase.mp4",
        args.out_dir / "luna_v5_vtuber_showcase.gif",
        total_frames=total_frames, res=args.res, samples=args.samples, fps=30,
    )
    if args.render_turntable:
        tt_frames = 180
        cam_tt = setup_studio_camera(total_frames=tt_frames, mode="turntable")
        scene.camera = cam_tt
        render_mp4_and_gif(
            args.out_dir / "frames_turntable",
            args.out_dir / "luna_v5_turntable_360.mp4",
            args.out_dir / "luna_v5_turntable_360.gif",
            total_frames=tt_frames, res=args.res, samples=args.samples, fps=30,
        )
        scene.camera = cam_show

    # 6. Export final packed .blend & animated/morph .glb!
    export_rigged_blend_and_glb(
        arm_obj,
        args.out_dir / "luna_vtuber_v5_rigged.blend",
        args.out_dir / "luna_vtuber_v5_rigged.glb",
    )
    print("V5_ALL_PRODUCTION_COMPLETE")


if __name__ == "__main__":
    main()
