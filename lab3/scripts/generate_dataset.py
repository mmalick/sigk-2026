from pathlib import Path
import argparse
import os
import sys

ROOT = Path(__file__).resolve().parents[1]
RENDERER = ROOT / "renderer" / "SIGK___Projekt_3"
sys.path.insert(0, str(RENDERER / "src"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    import moderngl_window
    from phong_window import PhongWindow

    output_dir = ROOT / "dataset" / "images"
    output_dir.mkdir(parents=True, exist_ok=True)
    for old_image in output_dir.glob("image_*.png"):
        old_image.unlink()

    class DatasetWindow(PhongWindow):
        image_count = args.count
        random_seed = args.seed
        title = "SIGK dataset generator"

    previous_dir = os.getcwd()
    os.chdir(RENDERER / "src")
    try:
        window_args = [
            "--shaders_dir_path=../resources/shaders/phong",
            "--shader_name=phong",
            "--model_name=sphere.obj",
            f"--output_path={output_dir}",
        ]
        moderngl_window.run_window_config(DatasetWindow, args=window_args)
    finally:
        os.chdir(previous_dir)


if __name__ == "__main__":
    main()
