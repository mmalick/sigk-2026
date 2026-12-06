import argparse
import os
import sys
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.networks import build_generator
from utils.config import encode_condition, get_cond_dim

sys.modules.pop("utils", None)
sys.modules.pop("utils.config", None)
sys.path = [p for p in sys.path if p != str(ROOT)]
RENDERER = ROOT / "renderer" / "SIGK___Projekt_3"
sys.path.insert(0, str(RENDERER / "src"))


def main():
    parser = argparse.ArgumentParser(description="OpenGL Phong + wytrenowana sieć GAN.")
    parser.add_argument("--checkpoint", default=str(ROOT / "checkpoints_v2" / "best.pt"))
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--frames", type=int, default=0)
    parser.add_argument("--output-dir", default="")
    args = parser.parse_args()

    ckpt_path = Path(args.checkpoint).resolve()
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Brak checkpointu: {ckpt_path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    arch = ck.get("arch", "simple")
    cond_mode = ck.get("cond_mode", "relative")
    cond_dim = ck.get("cond_dim", get_cond_dim(cond_mode))
    noise_dim = ck.get("noise_dim", 0)

    gen = build_generator(arch, cond_dim=cond_dim, noise_dim=noise_dim).to(device)
    gen.load_state_dict(ck["G"])
    gen.eval()

    import moderngl_window
    from neural_window import NeuralPhongWindow

    NeuralPhongWindow.generator = gen
    NeuralPhongWindow.encode_fn = staticmethod(encode_condition)
    NeuralPhongWindow.cond_mode = cond_mode
    NeuralPhongWindow.device = device

    previous_dir = os.getcwd()
    os.chdir(RENDERER / "src")
    try:
        window_args = [
            "--shaders_dir_path=../resources/shaders/phong",
            "--shader_name=phong",
            "--model_name=sphere.obj",
            f"--seed={args.seed}",
            f"--frames={args.frames}",
        ]
        if args.output_dir:
            window_args.append(f"--output_path={Path(args.output_dir).resolve()}")
        moderngl_window.run_window_config(NeuralPhongWindow, args=window_args)
    finally:
        os.chdir(previous_dir)


if __name__ == "__main__":
    main()
