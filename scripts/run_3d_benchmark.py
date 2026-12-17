"""Multi-Model Local Neural 3D Shape Generation Benchmark on RTX 5060 Ti (8GB VRAM, PyTorch cu128):
Runs & compares 3 SOTA open-source pure-PyTorch 3D models on Luna (+ Poko):
  1. Tencent Hunyuan3D-2mini (0.6B DiT, FP16, octree_resolution=380) on Luna Idol Front + Luna A-Pose Front + Poko
  2. Tencent Hunyuan3D-2mv   (Multi-View DiT using Front + Left + Back A-Pose simultaneously! FP16 + low VRAM offload)
  3. VAST-AI TripoSG         (1.5B Rectified Flow Transformer on Luna Idol Front + Luna A-Pose Front)
"""
import os
os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
import sys
import gc
import time
import argparse
import traceback
import torch
from PIL import Image

V4_DIR = r"C:\Users\gustj\Documents\blender-showcase\vtuber_v4"
IN_DIR = os.path.join(V4_DIR, "inputs")
MESH_DIR = os.path.join(V4_DIR, "raw_meshes")
os.makedirs(MESH_DIR, exist_ok=True)


def clear_vram():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


def run_hunyuan_mini():
    sys.path.insert(0, os.path.join(V4_DIR, "Hunyuan3D-2"))
    from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline

    print("=== [1/3] Loading Tencent/Hunyuan3D-2mini (0.6B FP16) ===")
    t0 = time.time()
    pipe = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
        "tencent/Hunyuan3D-2mini",
        subfolder="hunyuan3d-dit-v2-mini",
        variant="fp16",
        use_safetensors=True,
    )
    pipe.to("cuda", dtype=torch.float16)
    print(f"Loaded Hunyuan3D-2mini in {time.time() - t0:.1f}s | VRAM={torch.cuda.memory_allocated()/1e9:.2f}GB")

    jobs = [
        ("luna_idol_hy2mini.glb",  os.path.join(IN_DIR, "luna_front_idol.png"),  42, 380),
        ("luna_apose_hy2mini.glb", os.path.join(IN_DIR, "luna_front_apose.png"), 42, 380),
        ("poko_hy2mini.glb",       os.path.join(IN_DIR, "poko_front.png"),       42, 320),
    ]
    for out_name, img_path, seed, oct_res in jobs:
        out_path = os.path.join(MESH_DIR, out_name)
        if os.path.exists(out_path) and os.path.getsize(out_path) > 50_000:
            print(f"SKIP existing {out_name}")
            continue
        t1 = time.time()
        img = Image.open(img_path).convert("RGBA")
        mesh = pipe(
            image=img,
            num_inference_steps=50,
            octree_resolution=oct_res,
            num_chunks=12000,
            mc_algo="mc",
            generator=torch.Generator(device="cuda").manual_seed(seed),
            output_type="trimesh",
        )[0]
        mesh.export(out_path)
        print(f"SAVED {out_name}: verts={len(mesh.vertices):,} faces={len(mesh.faces):,} time={time.time()-t1:.1f}s")
        clear_vram()

    del pipe
    clear_vram()


def run_hunyuan_mv():
    sys.path.insert(0, os.path.join(V4_DIR, "Hunyuan3D-2"))
    from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline

    out_path = os.path.join(MESH_DIR, "luna_apose_hy2mv.glb")
    if os.path.exists(out_path) and os.path.getsize(out_path) > 50_000:
        print("SKIP existing luna_apose_hy2mv.glb")
        return

    print("=== [2/3] Loading Tencent/Hunyuan3D-2mv (Multi-View Front+Left+Back FP16) ===")
    t0 = time.time()
    pipe = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
        "tencent/Hunyuan3D-2mv",
        subfolder="hunyuan3d-dit-v2-mv",
        variant="fp16",
        use_safetensors=True,
    )
    # Keep conditioner/model/vae orchestrated cleanly for 8GB VRAM!
    # Try moving to cuda fp16; if peak > 7.5GB, offload components sequentially on demand
    try:
        pipe.to("cuda", dtype=torch.float16)
        print(f"Loaded Hunyuan3D-2mv on CUDA in {time.time() - t0:.1f}s | VRAM={torch.cuda.memory_allocated()/1e9:.2f}GB")
    except RuntimeError:
        print("CUDA load OOM -> enabling CPU offload for Hunyuan3D-2mv")
        clear_vram()
        if hasattr(pipe, "enable_model_cpu_offload"):
            pipe.enable_model_cpu_offload()
        else:
            pipe.to("cpu", dtype=torch.float16)

    images = {
        "front": Image.open(os.path.join(IN_DIR, "luna_front_apose.png")).convert("RGBA"),
        "left":  Image.open(os.path.join(IN_DIR, "luna_left_apose.png")).convert("RGBA"),
        "back":  Image.open(os.path.join(IN_DIR, "luna_back_apose.png")).convert("RGBA"),
    }
    t1 = time.time()
    try:
        mesh = pipe(
            image=images,
            num_inference_steps=50,
            octree_resolution=380,
            num_chunks=8000,
            mc_algo="mc",
            generator=torch.Generator(device="cuda").manual_seed(42),
            output_type="trimesh",
        )[0]
    except torch.cuda.OutOfMemoryError:
        print("OOM at octree=380 -> retrying with sequential component offload (conditioner->dit->vae)!")
        clear_vram()
        # Manual low-VRAM offload: keep heavy modules on CPU until needed
        for attr in ("conditioner", "model", "vae"):
            m = getattr(pipe, attr, None)
            if m is not None:
                m.to("cpu", dtype=torch.float16)
        clear_vram()
        # Monkey-patch forward/encode/decode device transfers cleanly
        orig_cond = pipe.conditioner.forward
        def _cond(*a, **kw):
            pipe.conditioner.to("cuda")
            res = orig_cond(*a, **kw)
            pipe.conditioner.to("cpu"); clear_vram()
            return res
        pipe.conditioner.forward = _cond

        orig_vae = pipe.vae.latents2mesh
        def _vae(*a, **kw):
            pipe.model.to("cpu"); clear_vram()
            pipe.vae.to("cuda")
            res = orig_vae(*a, **kw)
            pipe.vae.to("cpu"); clear_vram()
            return res
        pipe.vae.latents2mesh = _vae

        pipe.model.to("cuda")
        mesh = pipe(
            image=images,
            num_inference_steps=50,
            octree_resolution=360,
            num_chunks=6000,
            mc_algo="mc",
            generator=torch.Generator(device="cuda").manual_seed(42),
            output_type="trimesh",
        )[0]

    mesh.export(out_path)
    print(f"SAVED luna_apose_hy2mv.glb: verts={len(mesh.vertices):,} faces={len(mesh.faces):,} time={time.time()-t1:.1f}s")
    del pipe
    clear_vram()


def run_triposg():
    tsg_dir = os.path.join(V4_DIR, "TripoSG")
    sys.path.insert(0, tsg_dir)
    from huggingface_hub import snapshot_download
    from triposg.pipelines.pipeline_triposg import TripoSGPipeline
    import trimesh
    import numpy as np

    weights_dir = os.path.join(V4_DIR, "weights", "TripoSG")
    print("=== [3/3] Downloading/Loading VAST-AI/TripoSG (1.5B Rectified Flow FP16) ===")
    t0 = time.time()
    snapshot_download(repo_id="VAST-AI/TripoSG", local_dir=weights_dir)
    pipe = TripoSGPipeline.from_pretrained(weights_dir).to("cuda", torch.float16)
    print(f"Loaded TripoSG in {time.time() - t0:.1f}s | VRAM={torch.cuda.memory_allocated()/1e9:.2f}GB")

    def rgba_to_white_rgb(path):
        im = Image.open(path).convert("RGBA")
        bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
        return Image.alpha_composite(bg, im).convert("RGB")

    for out_name, img_path in (
        ("luna_idol_triposg.glb",  os.path.join(IN_DIR, "luna_front_idol.png")),
        ("luna_apose_triposg.glb", os.path.join(IN_DIR, "luna_front_apose.png")),
    ):
        out_path = os.path.join(MESH_DIR, out_name)
        if os.path.exists(out_path) and os.path.getsize(out_path) > 50_000:
            print(f"SKIP existing {out_name}")
            continue
        t1 = time.time()
        img_rgb = rgba_to_white_rgb(img_path)
        outputs = pipe(
            image=img_rgb,
            generator=torch.Generator(device="cuda").manual_seed(42),
            num_inference_steps=50,
            guidance_scale=7.0,
        ).samples[0]
        mesh = trimesh.Trimesh(outputs[0].astype(np.float32), np.ascontiguousarray(outputs[1]))
        mesh.export(out_path)
        print(f"SAVED {out_name}: verts={len(mesh.vertices):,} faces={len(mesh.faces):,} time={time.time()-t1:.1f}s")
        clear_vram()

    del pipe
    clear_vram()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["all", "mini", "mv", "triposg"], default="all")
    args = ap.parse_args()
    print(f"CUDA={torch.cuda.is_available()} | GPU={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
    if args.only in ("all", "mini"):
        try:
            run_hunyuan_mini()
        except Exception:
            traceback.print_exc()
    if args.only in ("all", "mv"):
        try:
            run_hunyuan_mv()
        except Exception:
            traceback.print_exc()
    if args.only in ("all", "triposg"):
        try:
            run_triposg()
        except Exception:
            traceback.print_exc()
    print("BENCHMARK_DONE")
