"""
Run YOLO inference on a video and save an annotated output video.
"""

import argparse
from pathlib import Path

from ultralytics import YOLO


def resolve_model_path(model_path: str) -> Path:
    candidate = Path(model_path)
    if candidate.exists():
        return candidate

    # Fallback to latest YOLO run under ./models
    runs = sorted(Path("./models").glob("**/weights/best.pt"), key=lambda p: p.stat().st_mtime)
    if runs:
        return runs[-1]

    raise FileNotFoundError(
        "No model checkpoint found. Train first with train_yolo.py or pass --model path/to/best.pt"
    )


def parse_args():
    parser = argparse.ArgumentParser(description="Run YOLO inference on video")
    parser.add_argument(
        "--model",
        type=str,
        default="./models/vehicles_yolo/weights/best.pt",
        help="Path to trained YOLO checkpoint",
    )
    parser.add_argument(
        "--video",
        type=str,
        default="./Dataset/Sample_Video_HighQuality.mp4",
        help="Input video path",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./results",
        help="Directory to save annotated video",
    )
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size")
    parser.add_argument(
        "--show",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Display live inference window while processing video (default: on)",
    )
    parser.add_argument(
        "--save",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Save annotated video to disk (default: on)",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    video_path = Path(args.video)
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    model_path = resolve_model_path(args.model)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("YOLO Video Inference")
    print("=" * 70)
    print(f"Model: {model_path}")
    print(f"Video: {video_path}")
    print(f"Output dir: {output_dir}")
    print(f"Confidence: {args.conf}")
    print(f"Live display: {'on' if args.show else 'off'}")
    print(f"Save output: {'on' if args.save else 'off'}")
    print("=" * 70)

    model = YOLO(str(model_path))

    # Ultralytics saves under project/name by default.
    # Set project/name so output is predictable under ./results/video_inference.
    try:
        results = model.predict(
            source=str(video_path),
            conf=args.conf,
            imgsz=args.imgsz,
            save=args.save,
            show=args.show,
            project=str(output_dir),
            name="video_inference",
            exist_ok=True,
            stream=False,
        )
    except Exception as e:
        if args.show:
            print(f"[!] Live display failed ({e}). Retrying with display off...")
            results = model.predict(
                source=str(video_path),
                conf=args.conf,
                imgsz=args.imgsz,
                save=args.save,
                show=False,
                project=str(output_dir),
                name="video_inference",
                exist_ok=True,
                stream=False,
            )
        else:
            raise

    _ = list(results)

    if not args.save:
        print("\nInference finished (live-only mode, no file saved)")
        return

    output_run_dir = output_dir / "video_inference"
    saved_video = output_run_dir / video_path.name
    if not saved_video.exists():
        candidates = sorted(output_run_dir.glob(f"{video_path.stem}.*"))
        if candidates:
            saved_video = candidates[0]
    print("\nInference finished")
    if saved_video.exists():
        print(f"Annotated video: {saved_video}")
    else:
        print("Annotated video file not found at expected location. Check output folder.")


if __name__ == "__main__":
    main()
