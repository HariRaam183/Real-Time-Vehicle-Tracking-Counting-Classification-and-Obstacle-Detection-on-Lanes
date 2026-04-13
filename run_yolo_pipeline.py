"""
Train YOLO on the new vehicle dataset, then run inference on dataset video.
"""

import argparse
import subprocess
import sys
from pathlib import Path


def run_cmd(cmd):
    print("\n$ " + " ".join(cmd))
    result = subprocess.run(cmd)
    if result.returncode != 0:
        raise RuntimeError(f"Command failed with code {result.returncode}: {' '.join(cmd)}")


def parse_args():
    parser = argparse.ArgumentParser(description="YOLO train + video inference pipeline")
    parser.add_argument(
        "--data",
        type=str,
        default="./Dataset/No_Apply_Grayscale/No_Apply_Grayscale/Vehicles_Detection.v8i.yolov8/data.yaml",
        help="Path to dataset yaml",
    )
    parser.add_argument(
        "--video",
        type=str,
        default="./Dataset/Sample_Video_HighQuality.mp4",
        help="Input video path",
    )
    parser.add_argument("--epochs", type=int, default=30, help="Training epochs")
    parser.add_argument("--batch", type=int, default=8, help="Batch size")
    parser.add_argument("--imgsz", type=int, default=640, help="Image size")
    parser.add_argument("--conf", type=float, default=0.25, help="Video inference confidence")
    parser.add_argument("--device", type=str, default="cpu", help="Training device")
    parser.add_argument("--name", type=str, default="vehicles_yolo", help="Run name")
    return parser.parse_args()


def main():
    args = parse_args()

    if not Path(args.data).exists():
        raise FileNotFoundError(f"Dataset yaml not found: {args.data}")
    if not Path(args.video).exists():
        raise FileNotFoundError(f"Video not found: {args.video}")

    print("=" * 70)
    print("YOLO Pipeline")
    print("=" * 70)

    run_cmd([
        sys.executable,
        "train_yolo.py",
        "--data",
        args.data,
        "--epochs",
        str(args.epochs),
        "--batch",
        str(args.batch),
        "--imgsz",
        str(args.imgsz),
        "--device",
        args.device,
        "--name",
        args.name,
    ])

    best_model = f"./models/{args.name}/weights/best.pt"
    run_cmd([
        sys.executable,
        "infer_video_yolo.py",
        "--model",
        best_model,
        "--video",
        args.video,
        "--conf",
        str(args.conf),
        "--imgsz",
        str(args.imgsz),
        "--show",
        "--output-dir",
        "./results",
    ])

    print("\nPipeline complete")
    print("Output folder: ./results/video_inference/")


if __name__ == "__main__":
    main()
