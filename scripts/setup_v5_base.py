"""One-command V5 Base Bootstrapper (Windows / Linux / macOS, zero GPU required for download!):
Downloads:
  1. CC0 1.0 Public Domain quad anime base (`Sendagaya_Shino.vrm`) from `madjin/vrm-samples`
  2. MIT-licensed real human motion-capture `.vrma` clips (`Relax`, `Goodbye`, `Jump`, `Clapping`, `LookAround`, `Blush`)
     from `tk256ailab/vrm-viewer`
Then extracts the base UV textures using Blender so `v5_generate_textures.py` -> `v5_build_luna.py` -> `v5_animate_and_render.py`
run end-to-end on any fresh PC without manual downloads!
"""
import argparse
import shutil
import subprocess
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_WORK = REPO_ROOT / "work" / "v5"

VRM_URL = "https://raw.githubusercontent.com/madjin/vrm-samples/master/vroid/beta/Sendagaya_Shino.vrm"
VRMA_BASE = "https://raw.githubusercontent.com/tk256ailab/vrm-viewer/main/VRMA"
VRMA_CLIPS = ["Relax.vrma", "Goodbye.vrma", "Jump.vrma", "Clapping.vrma", "LookAround.vrma", "Blush.vrma"]


def download_if_missing(url: str, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > 1024:
        print(f"SKIP (exists): {dst.name}")
        return
    print(f"DOWNLOADING: {dst.name} ...")
    urllib.request.urlretrieve(url, str(dst))
    print(f"  -> {dst.stat().st_size / 1024:.1f} KB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", type=Path, default=DEFAULT_WORK)
    ap.add_argument("--blender", type=str, default="blender")
    args = ap.parse_args()

    vrm_dst = args.work_dir / "base" / "Sendagaya_Shino.vrm"
    download_if_missing(VRM_URL, vrm_dst)
    for clip in VRMA_CLIPS:
        download_if_missing(f"{VRMA_BASE}/{clip}", args.work_dir / "vrma" / clip)

    # Extract base UV textures from CC0 Sendagaya_Shino.vrm via Blender
    tex_dir = args.work_dir / "base" / "extracted_textures"
    tex_dir.mkdir(parents=True, exist_ok=True)
    if not (tex_dir / "F00_000_Face_00.png").exists():
        expr = (
            "import shutil, bpy; from pathlib import Path; "
            f"vrm=Path(r'{vrm_dst}'); tmp=vrm.with_suffix('.ex_tmp.glb'); shutil.copy(vrm, tmp); "
            "bpy.ops.wm.read_factory_settings(use_empty=True); bpy.ops.import_scene.gltf(filepath=str(tmp)); tmp.unlink(); "
            f"out=Path(r'{tex_dir}'); "
            "[setattr(im, 'filepath_raw', str(out / (''.join(c if c.isalnum() or c in '._-' else '_' for c in im.name) + '.png'))) or setattr(im, 'file_format', 'PNG') or im.save() for im in bpy.data.images]"
        )
        subprocess.run([args.blender, "--background", "--python-expr", expr], check=True)
    print(f"V5_BASE_BOOTSTRAP_OK: {args.work_dir}")


if __name__ == "__main__":
    main()
