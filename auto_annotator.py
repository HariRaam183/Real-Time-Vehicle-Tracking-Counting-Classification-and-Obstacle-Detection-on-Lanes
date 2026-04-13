"""
Automatic Image / Video Annotation Tool
=========================================
Uses trained ViT or YOLOv8 models to automatically generate annotations for
unlabeled images.  Supports output in PASCAL VOC XML, YOLO TXT, and JSON formats.

Usage:
    # Annotate using YOLOv8:
    python auto_annotator.py --image-dir ./unlabeled_images --model yolo

    # Annotate using ViT detector:
    python auto_annotator.py --image-dir ./unlabeled_images --model vit

    # Specify output format:
    python auto_annotator.py --image-dir ./images --model yolo --format yolo_txt
    python auto_annotator.py --image-dir ./images --model yolo --format voc_xml
    python auto_annotator.py --image-dir ./images --model yolo --format json
    python auto_annotator.py --image-dir ./images --model yolo --format all
"""

import argparse
import json
import os
import time
from collections import defaultdict
from pathlib import Path
from xml.etree.ElementTree import Element, SubElement, tostring
from xml.dom.minidom import parseString

import cv2
import numpy as np

IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tiff', '.tif'}


# =============================================================================
# Annotation Writers
# =============================================================================

def write_voc_xml(image_path, image_w, image_h, detections, output_path):
    """Write annotations in Pascal VOC XML format (LabelImg compatible)."""
    annotation = Element('annotation')

    SubElement(annotation, 'folder').text = os.path.dirname(image_path)
    SubElement(annotation, 'filename').text = os.path.basename(image_path)
    SubElement(annotation, 'path').text = str(image_path)

    source = SubElement(annotation, 'source')
    SubElement(source, 'database').text = 'Auto-Annotated'

    size = SubElement(annotation, 'size')
    SubElement(size, 'width').text = str(image_w)
    SubElement(size, 'height').text = str(image_h)
    SubElement(size, 'depth').text = '3'

    SubElement(annotation, 'segmented').text = '0'

    for det in detections:
        obj = SubElement(annotation, 'object')
        SubElement(obj, 'name').text = det['class_name']
        SubElement(obj, 'pose').text = 'Unspecified'
        SubElement(obj, 'truncated').text = '0'
        SubElement(obj, 'difficult').text = '0'
        SubElement(obj, 'confidence').text = str(round(det['confidence'], 4))

        bndbox = SubElement(obj, 'bndbox')
        SubElement(bndbox, 'xmin').text = str(int(det['x1']))
        SubElement(bndbox, 'ymin').text = str(int(det['y1']))
        SubElement(bndbox, 'xmax').text = str(int(det['x2']))
        SubElement(bndbox, 'ymax').text = str(int(det['y2']))

    xml_string = parseString(tostring(annotation)).toprettyxml(indent='  ')
    # Remove extra XML declaration
    lines = xml_string.split('\n')
    xml_string = '\n'.join(lines[1:])

    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(xml_string)


def write_yolo_txt(image_w, image_h, detections, output_path, class_to_id):
    """Write annotations in YOLO TXT format (Ultralytics compatible)."""
    lines = []
    for det in detections:
        cls_id = class_to_id.get(det['class_name'], 0)
        # YOLO format: class_id cx cy w h (normalized to 0-1)
        cx = ((det['x1'] + det['x2']) / 2) / image_w
        cy = ((det['y1'] + det['y2']) / 2) / image_h
        bw = (det['x2'] - det['x1']) / image_w
        bh = (det['y2'] - det['y1']) / image_h
        lines.append(f'{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}')

    with open(output_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
        if lines:
            f.write('\n')


def write_json(image_path, image_w, image_h, detections, output_path):
    """Write annotations in JSON format."""
    data = {
        'image': os.path.basename(image_path),
        'image_width': image_w,
        'image_height': image_h,
        'annotations': [
            {
                'class': det['class_name'],
                'class_id': det.get('class_id', -1),
                'confidence': round(det['confidence'], 4),
                'bbox': {
                    'x1': int(det['x1']),
                    'y1': int(det['y1']),
                    'x2': int(det['x2']),
                    'y2': int(det['y2']),
                },
                'bbox_normalized': {
                    'cx': round(((det['x1'] + det['x2']) / 2) / image_w, 6),
                    'cy': round(((det['y1'] + det['y2']) / 2) / image_h, 6),
                    'w': round((det['x2'] - det['x1']) / image_w, 6),
                    'h': round((det['y2'] - det['y1']) / image_h, 6),
                }
            }
            for det in detections
        ]
    }

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2)


# =============================================================================
# Detector Backends
# =============================================================================

def detect_with_yolo(model, image_path, conf_threshold):
    """Run detection using YOLOv8."""
    results = model.predict(str(image_path), conf=conf_threshold, verbose=False)
    class_names = model.names if hasattr(model, 'names') else {}

    detections = []
    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            cls_name = class_names.get(cls_id, f'class_{cls_id}')
            detections.append({
                'class_name': cls_name,
                'class_id': cls_id,
                'confidence': conf,
                'x1': float(x1), 'y1': float(y1),
                'x2': float(x2), 'y2': float(y2),
            })

    return detections


def detect_with_vit(detector, image_path, conf_threshold):
    """Run detection using the custom ViT detector."""
    result = detector.detect(str(image_path), conf_threshold=conf_threshold)
    if isinstance(result, tuple):
        detections_raw, _ = result
    else:
        detections_raw = result

    detections = []
    for det in detections_raw:
        x1, y1, x2, y2 = det['bbox']
        detections.append({
            'class_name': det['class_name'],
            'class_id': det['class_id'],
            'confidence': det.get('combined_confidence', det.get('class_confidence', 0)),
            'x1': float(x1), 'y1': float(y1),
            'x2': float(x2), 'y2': float(y2),
        })

    return detections


# =============================================================================
# Model Loading
# =============================================================================

def load_yolo_model(model_path):
    from ultralytics import YOLO
    candidate = Path(model_path)
    if candidate.exists():
        return YOLO(str(candidate))
    runs = sorted(Path('./models').glob('**/weights/best.pt'),
                  key=lambda p: p.stat().st_mtime)
    if runs:
        return YOLO(str(runs[-1]))
    base = Path('yolov8n.pt')
    if base.exists():
        return YOLO(str(base))
    raise FileNotFoundError('No YOLO model found.')


def load_vit_model(model_path):
    import torch
    from inference import ObjectDetector
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    return ObjectDetector(model_path, device=device)


# =============================================================================
# Main
# =============================================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description='Automatic Image Annotation Tool'
    )
    parser.add_argument('--image-dir', type=str, default='./sample input',
                        help='Directory of images to annotate')
    parser.add_argument('--output-dir', type=str, default='./results/annotations',
                        help='Output directory for annotations')
    parser.add_argument('--model', type=str, default='yolo',
                        choices=['yolo', 'vit'],
                        help='Model to use: yolo or vit')
    parser.add_argument('--model-path', type=str, default='',
                        help='Path to model weights (auto-detect if empty)')
    parser.add_argument('--format', type=str, default='all',
                        choices=['voc_xml', 'yolo_txt', 'json', 'all'],
                        help='Annotation output format')
    parser.add_argument('--conf', type=float, default=0.25,
                        help='Detection confidence threshold')
    parser.add_argument('--save-visualizations', action='store_true', default=True,
                        help='Save annotated images alongside annotations')
    return parser.parse_args()


def main():
    args = parse_args()

    image_dir = Path(args.image_dir)
    if not image_dir.exists():
        raise FileNotFoundError(f'Image directory not found: {image_dir}')

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Create subdirectories for each format
    formats_to_write = []
    if args.format == 'all':
        formats_to_write = ['voc_xml', 'yolo_txt', 'json']
    else:
        formats_to_write = [args.format]

    for fmt in formats_to_write:
        (output_dir / fmt).mkdir(exist_ok=True)

    if args.save_visualizations:
        (output_dir / 'visualizations').mkdir(exist_ok=True)

    # Find images
    image_files = sorted([
        f for f in image_dir.iterdir()
        if f.suffix.lower() in IMAGE_EXTENSIONS
    ])

    if not image_files:
        print(f'[!] No images found in {image_dir}')
        return

    print('=' * 70)
    print('AUTOMATIC IMAGE ANNOTATION TOOL')
    print('=' * 70)
    print(f'Model       : {args.model.upper()}')
    print(f'Image dir   : {image_dir}')
    print(f'Images found: {len(image_files)}')
    print(f'Confidence  : {args.conf}')
    print(f'Formats     : {", ".join(formats_to_write)}')
    print(f'Output dir  : {output_dir}')
    print('=' * 70)

    # Load model
    print('\nLoading model...')
    if args.model == 'yolo':
        model_path = args.model_path or './models/vehicles_yolo/weights/best.pt'
        yolo_model = load_yolo_model(model_path)
        class_names = yolo_model.names if hasattr(yolo_model, 'names') else {}
        detect_fn = lambda img_path: detect_with_yolo(yolo_model, img_path, args.conf)
    else:
        model_path = args.model_path or './models/best_model.pth'
        vit_detector = load_vit_model(model_path)
        class_names_list = [
            'aeroplane', 'bicycle', 'bird', 'boat', 'bottle',
            'bus', 'car', 'cat', 'chair', 'cow',
            'diningtable', 'dog', 'horse', 'motorbike', 'person',
            'pottedplant', 'sheep', 'sofa', 'train', 'tvmonitor'
        ]
        class_names = {i: name for i, name in enumerate(class_names_list)}
        detect_fn = lambda img_path: detect_with_vit(vit_detector, img_path, args.conf)

    # Build class-to-id mapping
    class_to_id = {name: idx for idx, name in class_names.items()}

    # Process images
    all_stats = defaultdict(int)
    total_objects = 0
    start_time = time.time()

    print(f'\nAnnotating {len(image_files)} images...\n')

    for i, image_path in enumerate(image_files, 1):
        # Read image dimensions
        image = cv2.imread(str(image_path))
        if image is None:
            print(f'  [{i}/{len(image_files)}] SKIP: Cannot read {image_path.name}')
            continue

        img_h, img_w = image.shape[:2]

        # Run detection
        detections = detect_fn(image_path)
        total_objects += len(detections)

        for det in detections:
            all_stats[det['class_name']] += 1

        stem = image_path.stem

        # Write annotations in requested formats
        if 'voc_xml' in formats_to_write:
            xml_path = output_dir / 'voc_xml' / f'{stem}.xml'
            write_voc_xml(str(image_path), img_w, img_h, detections, str(xml_path))

        if 'yolo_txt' in formats_to_write:
            txt_path = output_dir / 'yolo_txt' / f'{stem}.txt'
            write_yolo_txt(img_w, img_h, detections, str(txt_path), class_to_id)

        if 'json' in formats_to_write:
            json_path = output_dir / 'json' / f'{stem}.json'
            write_json(str(image_path), img_w, img_h, detections, str(json_path))

        # Save visualization
        if args.save_visualizations and detections:
            vis_image = image.copy()
            for det in detections:
                x1 = int(det['x1'])
                y1 = int(det['y1'])
                x2 = int(det['x2'])
                y2 = int(det['y2'])
                color = (0, 255, 0) if det['confidence'] > 0.5 else (0, 255, 255)
                cv2.rectangle(vis_image, (x1, y1), (x2, y2), color, 2)
                label = f"{det['class_name']} {det['confidence']:.0%}"
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX,
                                               0.5, 1)
                cv2.rectangle(vis_image, (x1, y1 - th - 8),
                              (x1 + tw, y1), color, -1)
                cv2.putText(vis_image, label, (x1, y1 - 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

            vis_path = output_dir / 'visualizations' / f'{stem}_annotated.jpg'
            cv2.imwrite(str(vis_path), vis_image)

        print(f'  [{i}/{len(image_files)}] {image_path.name:30s} → '
              f'{len(detections)} objects detected')

    elapsed = time.time() - start_time

    # Write classes file for YOLO format
    if 'yolo_txt' in formats_to_write:
        classes_file = output_dir / 'yolo_txt' / 'classes.txt'
        with open(classes_file, 'w', encoding='utf-8') as f:
            sorted_names = [class_names[i] for i in sorted(class_names.keys())]
            f.write('\n'.join(sorted_names) + '\n')

    # Summary
    print('\n' + '=' * 70)
    print('ANNOTATION SUMMARY')
    print('=' * 70)
    print(f'Images annotated   : {len(image_files)}')
    print(f'Total objects found : {total_objects}')
    print(f'Avg objects/image   : {total_objects / len(image_files):.1f}')
    print(f'Processing time     : {elapsed:.1f} sec')
    print(f'Speed               : {len(image_files) / elapsed:.1f} images/sec')

    if all_stats:
        print('\nClass distribution:')
        for cls, count in sorted(all_stats.items(), key=lambda x: x[1], reverse=True):
            print(f'  {cls:25s} : {count}')

    print(f'\nOutput directory: {output_dir}/')
    for fmt in formats_to_write:
        num_files = len(list((output_dir / fmt).glob('*')))
        print(f'  {fmt:10s} : {num_files} files')
    print('=' * 70 + '\n')


if __name__ == '__main__':
    main()
