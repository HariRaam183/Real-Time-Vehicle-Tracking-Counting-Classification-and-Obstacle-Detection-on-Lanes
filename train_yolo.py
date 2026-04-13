"""
Train YOLO detector on the new Roboflow-style dataset.
"""

import argparse
from pathlib import Path
import tempfile

from ultralytics import YOLO
import yaml


def resolve_data_yaml(data_path: Path) -> Path:
    """Create a temporary data.yaml with absolute split paths."""
    with data_path.open("r", encoding="utf-8") as f:
        data_cfg = yaml.safe_load(f)

    base_dir = data_path.parent

    for split_key in ("train", "val", "test"):
        split_value = data_cfg.get(split_key)
        if split_value:
            split_path = Path(split_value)

            if split_path.is_absolute() and split_path.exists():
                data_cfg[split_key] = str(split_path)
                continue

            # Try original relative path from yaml.
            candidates = [(base_dir / split_path).resolve()]

            # Some Roboflow exports contain '../train/images' while the actual folder
            # is 'train/images' under the same directory as data.yaml.
            split_str = str(split_value).replace('\\', '/').lstrip('./')
            if split_str:
                candidates.append((base_dir / split_str).resolve())
            while split_str.startswith('../'):
                split_str = split_str[3:]
                candidates.append((base_dir / split_str).resolve())

            chosen = None
            for candidate in candidates:
                if candidate.exists():
                    chosen = candidate
                    break

            if chosen is None:
                raise FileNotFoundError(
                    f"Could not resolve '{split_key}' path from data.yaml value '{split_value}'"
                )

            data_cfg[split_key] = str(chosen)

    tmp_dir = Path(tempfile.gettempdir())
    resolved_yaml = tmp_dir / f"resolved_{data_path.stem}.yaml"
    with resolved_yaml.open("w", encoding="utf-8") as f:
        yaml.safe_dump(data_cfg, f, sort_keys=False)

    return resolved_yaml


def parse_args():
    parser = argparse.ArgumentParser(description="Train YOLO on custom vehicle dataset")
    parser.add_argument(
        "--data",
        type=str,
        default="./Dataset/No_Apply_Grayscale/No_Apply_Grayscale/Vehicles_Detection.v8i.yolov8/data.yaml",
        help="Path to YOLO data.yaml",
    )
    parser.add_argument(
        "--weights",
        type=str,
        default="yolov8n.pt",
        help="Base weights to fine-tune",
    )
    parser.add_argument("--epochs", type=int, default=30, help="Training epochs")
    parser.add_argument("--imgsz", type=int, default=640, help="Training image size")
    parser.add_argument("--batch", type=int, default=8, help="Batch size")
    parser.add_argument("--project", type=str, default="./models", help="Output project directory")
    parser.add_argument("--name", type=str, default="vehicles_yolo", help="Run name")
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="Device string, e.g. 'cpu', '0'. On this machine use cpu.",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    data_path = Path(args.data)
    if not data_path.exists():
        raise FileNotFoundError(f"data.yaml not found: {data_path}")

    resolved_yaml = resolve_data_yaml(data_path)

    print("=" * 70)
    print("YOLO Training")
    print("=" * 70)
    print(f"Data: {data_path}")
    print(f"Resolved data: {resolved_yaml}")
    print(f"Weights: {args.weights}")
    print(f"Epochs: {args.epochs}")
    print(f"Batch: {args.batch}")
    print(f"Image size: {args.imgsz}")
    print(f"Device: {args.device}")
    print("=" * 70)

    model = YOLO(args.weights)

    results = model.train(
        data=str(resolved_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        project=args.project,
        name=args.name,
        device=args.device,
        pretrained=True,
        workers=0,
        cache=False,
    )

    print("\nTraining finished")
    print(f"Run directory: {results.save_dir}")

    best_pt = Path(results.save_dir) / "weights" / "best.pt"
    if best_pt.exists():
        print(f"Best checkpoint: {best_pt}")
    else:
        print("Best checkpoint was not found at expected path")


if __name__ == "__main__":
    main()
