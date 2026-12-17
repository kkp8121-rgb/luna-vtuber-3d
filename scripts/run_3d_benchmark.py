"""Portable Multi-Model Local Neural 3D Shape Generator & Benchmark (8GB+ NVIDIA GPU, Pure-Python cu128):
Supports:
  - mv4     (RECOMMENDED CHAMPION): Tencent/Hunyuan3D-2mv 4-View (front+left+back+right, octree=440, 60 steps, ~5.2GB VRAM)
  - mv3     : Tencent/Hunyuan3D-2mv 3-View (front+left+back, octree=380)
  - mini    : Tencent/Hunyuan3D-2mini single-view (0.6B FP16, ~4.0GB VRAM)
  - triposg : VAST-AI/TripoSG 1.5B smooth hierarchical 512^3 SDF (use_flash_decoder=False -> zero voxel artifacts!)

IMPORTANT VIEW CONVENTION FOR HUNYUAN3D-2mv:
  - 'front' : Character facing camera
  - 'left'  : Character's LEFT side (character facing LEFT in the image!)
  - 'back'  : Character's back
  - 'right' : Character's RIGHT side (character facing RIGHT in the image!)

Usage:
  python scripts/run_3d_benchmark.py --only mv4
  python scripts/run_3d_benchmark.py --only mv4 --inputs-dir assets/references --work-dir work
"""
import os
os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import sys
import gc
import time
import argparse
import traceback
from pathlib import Path
import torch
import numpy as np
import trimesh
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent


def clear_vram():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


def resolve_input(inputs_dir: Path, candidates: list[str]) -> Path:
    for name in candidates:
        p = inputs_dir / name
        if p.exists():
            return p
    raise FileNotFoundError(f"None of {candidates} found in {inputs_dir}")


def _attach_low_vram_offload(pipe):
    """Sequential component offload (conditioner -> DiT -> VAE) for tight 8GB VRAM GPUs."""
    for attr in ("conditioner", "model", "vae"):
        m = getattr(pipe, attr, None)
        if m is not None:
            m.to("cpu", dtype=torch.float16)
    clear_vram()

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


def run_hunyuan_mv(work_dir: Path, inputs_dir: Path, mesh_dir: Path, four_view: bool = True, octree_res: int = 440, steps: int = 60, seed: int = 42):
    hy_dir = work_dir / "vendor" / "Hunyuan3D-2"
    if not hy_dir.exists():
        raise FileNotFoundError(f"Missing {hy_dir} — run `python scripts/setup_and_patch.py` first!")
    sys.path.insert(0, str(hy_dir))
    from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline

    out_name = "champion_hy2mv_4view_hi.glb" if four_view else "candidate_hy2mv_3view.glb"
    out_path = mesh_dir / out_name
    if out_path.exists() and out_path.stat().st_size > 50_000:
        print(f"SKIP existing {out_path}")
        return

    print(f"=== Loading Tencent/Hunyuan3D-2mv ({'4-View' if four_view else '3-View'}, FP16, octree={octree_res}) ===")
    t0 = time.time()
    pipe = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
        "tencent/Hunyuan3D-2mv",
        subfolder="hunyuan3d-dit-v2-mv",
        variant="fp16",
        use_safetensors=True,
    )
    try:
        pipe.to("cuda", dtype=torch.float16)
        print(f"Loaded on CUDA in {time.time() - t0:.1f}s | VRAM={torch.cuda.memory_allocated()/1e9:.2f}GB")
    except RuntimeError:
        print("CUDA load OOM -> enabling sequential component offload!")
        _attach_low_vram_offload(pipe)

    images = {
        "front": Image.open(resolve_input(inputs_dir, ["luna_front_apose.png", "front_apose.png"])).convert("RGBA"),
        "left":  Image.open(resolve_input(inputs_dir, ["luna_left_apose.png",  "left_apose.png"])).convert("RGBA"),
        "back":  Image.open(resolve_input(inputs_dir, ["luna_back_apose.png",  "back_apose.png"])).convert("RGBA"),
    }
    if four_view:
        images["right"] = Image.open(resolve_input(inputs_dir, ["luna_right_apose.png", "right_apose.png"])).convert("RGBA")

    t1 = time.time()
    try:
        mesh = pipe(
            image=images,
            num_inference_steps=steps,
            guidance_scale=7.5,
            octree_resolution=octree_res,
            num_chunks=8000,
            mc_algo="mc",
            generator=torch.Generator(device="cuda").manual_seed(seed),
            output_type="trimesh",
        )[0]
    except torch.cuda.OutOfMemoryError:
        print("OOM during inference -> retrying with sequential offload (octree=380)!")
        _attach_low_vram_offload(pipe)
        mesh = pipe(
            image=images,
            num_inference_steps=steps,
            guidance_scale=7.5,
            octree_resolution=min(octree_res, 380),
            num_chunks=6000,
            mc_algo="mc",
            generator=torch.Generator(device="cuda").manual_seed(seed),
            output_type="trimesh",
        )[0]

    mesh.export(str(out_path))
    print(f"SAVED {out_path.name}: verts={len(mesh.vertices):,} faces={len(mesh.faces):,} time={time.time()-t1:.1f}s")
    del pipe
    clear_vram()


def run_hunyuan_mini(work_dir: Path, inputs_dir: Path, mesh_dir: Path, seed: int = 42):
    hy_dir = work_dir / "vendor" / "Hunyuan3D-2"
    sys.path.insert(0, str(hy_dir))
    from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline

    out_path = mesh_dir / "candidate_hy2mini.glb"
    if out_path.exists() and out_path.stat().st_size > 50_000:
        print(f"SKIP existing {out_path}")
        return

    print("=== Loading Tencent/Hunyuan3D-2mini (0.6B FP16) ===")
    pipe = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
        "tencent/Hunyuan3D-2mini",
        subfolder="hunyuan3d-dit-v2-mini",
        variant="fp16",
        use_safetensors=True,
    )
    pipe.to("cuda", dtype=torch.float16)
    img = Image.open(resolve_input(inputs_dir, ["luna_front_apose.png", "front_apose.png"])).convert("RGBA")
    t1 = time.time()
    mesh = pipe(
        image=img,
        num_inference_steps=50,
        octree_resolution=380,
        num_chunks=12000,
        mc_algo="mc",
        generator=torch.Generator(device="cuda").manual_seed(seed),
        output_type="trimesh",
    )[0]
    mesh.export(str(out_path))
    print(f"SAVED {out_path.name}: verts={len(mesh.vertices):,} faces={len(mesh.faces):,} time={time.time()-t1:.1f}s")
    del pipe
    clear_vram()


def run_triposg(work_dir: Path, inputs_dir: Path, mesh_dir: Path, seed: int = 42):
    tsg_dir = work_dir / "vendor" / "TripoSG"
    sys.path.insert(0, str(tsg_dir))
    from huggingface_hub import snapshot_download
    from triposg.pipelines.pipeline_triposg import TripoSGPipeline

    out_path = mesh_dir / "candidate_triposg_smooth.glb"
    if out_path.exists() and out_path.stat().st_size > 50_000:
        print(f"SKIP existing {out_path}")
        return

    weights_dir = work_dir / "weights" / "TripoSG"
    print("=== Loading VAST-AI/TripoSG (1.5B FP16, smooth 512^3 hierarchical SDF) ===")
    snapshot_download(repo_id="VAST-AI/TripoSG", local_dir=str(weights_dir))
    pipe = TripoSGPipeline.from_pretrained(str(weights_dir)).to("cuda", torch.float16)

    im = Image.open(resolve_input(inputs_dir, ["luna_front_apose.png", "front_apose.png"])).convert("RGBA")
    img_rgb = Image.alpha_composite(Image.new("RGBA", im.size, (255, 255, 255, 255)), im).convert("RGB")
    t1 = time.time()
    # CRITICAL: use_flash_decoder=False uses smooth continuous hierarchical SDF + skimage marching_cubes
    # (zero Minecraft voxel stair-stepping without requiring compiled diso!)
    outputs = pipe(
        image=img_rgb,
        generator=torch.Generator(device="cuda").manual_seed(seed),
        num_inference_steps=50,
        guidance_scale=7.0,
        use_flash_decoder=False,
        dense_octree_depth=8,
        hierarchical_octree_depth=9,
    ).samples[0]
    mesh = trimesh.Trimesh(outputs[0].astype(np.float32), np.ascontiguousarray(outputs[1]))
    mesh.export(str(out_path))
    print(f"SAVED {out_path.name}: verts={len(mesh.vertices):,} faces={len(mesh.faces):,} time={time.time()-t1:.1f}s")
    del pipe
    clear_vram()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", type=Path, default=REPO_ROOT / "work")
    ap.add_argument("--inputs-dir", type=Path, default=REPO_ROOT / "assets" / "references")
    ap.add_argument("--only", choices=["mv4", "mv3", "mini", "triposg", "all"], default="mv4")
    ap.add_argument("--octree", type=int, default=440)
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    mesh_dir = args.work_dir / "raw_meshes"
    mesh_dir.mkdir(parents=True, exist_ok=True)
    print(f"CUDA={torch.cuda.is_available()} | GPU={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")

    if args.only in ("all", "mv4"):
        try:
            run_hunyuan_mv(args.work_dir, args.inputs_dir, mesh_dir, four_view=True, octree_res=args.octree, steps=args.steps, seed=args.seed)
        except Exception:
            traceback.print_exc()
    if args.only in ("all", "mv3"):
        try:
            run_hunyuan_mv(args.work_dir, args.inputs_dir, mesh_dir, four_view=False, octree_res=380, steps=50, seed=args.seed)
        except Exception:
            traceback.print_exc()
    if args.only in ("all", "mini"):
        try:
            run_hunyuan_mini(args.work_dir, args.inputs_dir, mesh_dir, seed=args.seed)
        except Exception:
            traceback.print_exc()
    if args.only in ("all", "triposg"):
        try:
            run_triposg(args.work_dir, args.inputs_dir, mesh_dir, seed=args.seed)
        except Exception:
            traceback.print_exc()
    print("BENCHMARK_DONE")


if __name__ == "__main__":
    main()
