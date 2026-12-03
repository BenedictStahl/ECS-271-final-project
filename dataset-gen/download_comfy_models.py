import argparse
import os
import shutil
from pathlib import Path

from huggingface_hub import hf_hub_download
from huggingface_hub.utils import GatedRepoError, enable_progress_bars

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ENV_FILE = REPO_ROOT / ".env"
DEFAULT_MODELS_DIR = (
    Path.home() / "AppData" / "Local" / "Comfy-Desktop" / "ComfyUI-Shared" / "models"
)

MODELS = {
    "flux3": (
        "black-forest-labs/flux-3-image-klein-comfy",
        [
            (
                "diffusion_models/flux3-image-klein-int8-convrot.safetensors",
                "diffusion_models/flux3-image-klein-int8-convrot.safetensors",
            ),
            (
                "text_encoders/qwen3vl_4b_int8_convrot.safetensors",
                "text_encoders/qwen3vl_4b_int8_convrot.safetensors",
            ),
            ("vae/flux2-vae.safetensors", "vae/flux2-vae.safetensors"),
        ],
    ),
    "z_image_turbo": (
        "Comfy-Org/z_image_turbo",
        [
            (
                "split_files/diffusion_models/z_image_turbo_int8_convrot.safetensors",
                "diffusion_models/z_image_turbo_int8_convrot.safetensors",
            ),
            (
                "split_files/text_encoders/qwen_3_4b_fp8_mixed.safetensors",
                "text_encoders/qwen_3_4b_fp8_mixed.safetensors",
            ),
            ("split_files/vae/ae.safetensors", "vae/ae.safetensors"),
        ],
    ),
    "sdxl_turbo": (
        "stabilityai/sdxl-turbo",
        [
            (
                "sd_xl_turbo_1.0_fp16.safetensors",
                "checkpoints/sd_xl_turbo_1.0_fp16.safetensors",
            ),
        ],
    ),
    "minimax_h3": (
        "Comfy-Org/MiniMax-H3-Image",
        [
            (
                "diffusion_models/minimax_h3_image_pruned_w4a8.safetensors",
                "diffusion_models/minimax_h3_image_pruned_w4a8.safetensors",
            ),
            (
                "text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
                "text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
            ),
            (
                "vae/minimax_h3_image_vae_fp16.safetensors",
                "vae/minimax_h3_image_vae_fp16.safetensors",
            ),
        ],
    ),
    "qwen_image_2_1": (
        "Comfy-Org/Qwen-Image-2.1",
        [
            (
                "diffusion_models/qwen_image_2.1_turbo_int8_convrot.safetensors",
                "diffusion_models/qwen_image_2.1_turbo_int8_convrot.safetensors",
            ),
            (
                "text_encoders/qwen3vl_8b_w4a8.safetensors",
                "text_encoders/qwen3vl_8b_w4a8.safetensors",
            ),
            (
                "vae/qwen_image_2.1_vae_bf16.safetensors",
                "vae/qwen_image_2.1_vae_bf16.safetensors",
            ),
        ],
    ),
    "mage_flow": (
        "Comfy-Org/Mage-Flow",
        [
            (
                "diffusion_models/mage_flow_turbo_int8_convrot.safetensors",
                "diffusion_models/mage_flow_turbo_int8_convrot.safetensors",
            ),
            (
                "vae/mage_flow_vae_bf16.safetensors",
                "vae/mage_flow_vae_bf16.safetensors",
            ),
        ],
    ),
}


def load_hf_token(env_path: Path) -> str | None:
    if os.environ.get("HF_TOKEN"):
        return os.environ["HF_TOKEN"]
    if not env_path.exists():
        return None
    for line in env_path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        if "=" in s:
            key, value = s.split("=", 1)
            if any(tag in key.upper() for tag in ("HF", "HUGGING")):
                return value.strip().strip('"').strip("'")
        elif s.startswith("hf_"):
            return s
    return None


def parse_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=DEFAULT_MODELS_DIR,
        help="ComfyUI models directory",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=list(MODELS.keys()),
        default=list(MODELS.keys()),
        help="Subset of models to download (defaults to all 5)",
    )
    parser.add_argument(
        "--env-file",
        type=Path,
        default=DEFAULT_ENV_FILE,
        help="Path to .env file containing Hugging Face token",
    )
    return parser.parse_args()


def main():
    arguments = parse_arguments()
    token = load_hf_token(arguments.env_file)
    enable_progress_bars()
    arguments.models_dir.mkdir(parents=True, exist_ok=True)

    failed = []
    for name in arguments.models:
        repo_id, files = MODELS[name]
        print(f"\n=== {name} ({repo_id}) ===", flush=True)
        for repo_file, target_rel in files:
            target_path = arguments.models_dir / target_rel
            if target_path.exists():
                print(f"  [skip] {target_rel}", flush=True)
                continue

            print(f"  [download] {repo_file} -> {target_rel}", flush=True)
            try:
                downloaded = Path(
                    hf_hub_download(
                        repo_id=repo_id,
                        filename=repo_file,
                        local_dir=str(arguments.models_dir),
                        token=token,
                    )
                )
            except GatedRepoError:
                print(
                    f"  [gated] Accept the license at https://huggingface.co/{repo_id} and re-run with --models {name}",
                    flush=True,
                )
                failed.append(name)
                break

            if downloaded.resolve() != target_path.resolve():
                target_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(downloaded), str(target_path))
                parent = downloaded.parent
                while parent != arguments.models_dir:
                    try:
                        parent.rmdir()
                    except OSError:
                        break
                    parent = parent.parent

    print("\nDone.", flush=True)
    if failed:
        print(f"Needs license approval: {', '.join(failed)}", flush=True)


if __name__ == "__main__":
    main()
