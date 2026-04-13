"""
Retail Shelf Monitor — Empty Space Detection
==============================================
Detects products on retail shelves, analyzes occupancy via grid-based
analysis, and identifies empty shelf spaces.  Uses YOLOv8 (pre-trained
COCO weights or custom fine-tuned model) to detect objects, then applies
a grid overlay to compute occupancy metrics.

Usage:
    # Run on a shelf image:
    python shelf_monitor.py --image shelf_photo.jpg

    # Run on a directory of images:
    python shelf_monitor.py --image-dir ./shelf_images

    # Use custom model and grid size:
    python shelf_monitor.py --image shelf.jpg --grid-rows 4 --grid-cols 6
"""

import argparse
import json
import os
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from ultralytics import YOLO

# COCO classes commonly found on retail shelves
SHELF_RELEVANT_CLASSES = {
    'bottle', 'cup', 'bowl', 'banana', 'apple', 'sandwich', 'orange',
    'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake',
    'vase', 'potted plant', 'book', 'cell phone', 'laptop',
    'remote', 'keyboard', 'mouse', 'toothbrush', 'scissors',
    'teddy bear', 'clock', 'wine glass',
}


def resolve_model_path(model_path):
    candidate = Path(model_path)
    if candidate.exists():
        return candidate
    base = Path('yolov8n.pt')
    if base.exists():
        return base
    raise FileNotFoundError('No YOLO model found. Place yolov8n.pt in project root.')


class ShelfAnalyzer:
    """Grid-based shelf occupancy analyzer."""

    def __init__(self, grid_rows=4, grid_cols=6, relevant_classes=None):
        self.grid_rows = grid_rows
        self.grid_cols = grid_cols
        self.relevant_classes = relevant_classes

    def analyze(self, image, detections):
        """
        Analyze shelf occupancy.

        Args:
            image: numpy array (H, W, 3)
            detections: list of dicts with keys: class_name, confidence, x1, y1, x2, y2

        Returns:
            dict with occupancy metrics and grid status
        """
        h, w = image.shape[:2]
        cell_h = h / self.grid_rows
        cell_w = w / self.grid_cols

        # Initialize grid: 0 = empty, 1 = occupied
        grid = np.zeros((self.grid_rows, self.grid_cols), dtype=np.int32)
        grid_counts = np.zeros((self.grid_rows, self.grid_cols), dtype=np.int32)
        grid_classes = defaultdict(list)

        # Filter relevant detections
        relevant_dets = []
        for det in detections:
            if self.relevant_classes is None or det['class_name'] in self.relevant_classes:
                relevant_dets.append(det)

        # Map detections to grid cells
        for det in relevant_dets:
            cx = (det['x1'] + det['x2']) / 2
            cy = (det['y1'] + det['y2']) / 2

            col = min(int(cx / cell_w), self.grid_cols - 1)
            row = min(int(cy / cell_h), self.grid_rows - 1)

            grid[row, col] = 1
            grid_counts[row, col] += 1
            grid_classes[(row, col)].append(det['class_name'])

        # Also mark cells that are covered by bbox area (not just center)
        for det in relevant_dets:
            col_start = max(0, int(det['x1'] / cell_w))
            col_end = min(self.grid_cols - 1, int(det['x2'] / cell_w))
            row_start = max(0, int(det['y1'] / cell_h))
            row_end = min(self.grid_rows - 1, int(det['y2'] / cell_h))

            for r in range(row_start, row_end + 1):
                for c in range(col_start, col_end + 1):
                    grid[r, c] = 1

        # Compute metrics
        total_cells = self.grid_rows * self.grid_cols
        occupied_cells = int(grid.sum())
        empty_cells = total_cells - occupied_cells
        occupancy_pct = (occupied_cells / total_cells) * 100

        # Find largest contiguous empty region (simple connected component)
        empty_regions = self._find_empty_regions(grid)

        return {
            'grid': grid.tolist(),
            'grid_counts': grid_counts.tolist(),
            'grid_classes': {f'{r},{c}': classes
                             for (r, c), classes in grid_classes.items()},
            'total_cells': total_cells,
            'occupied_cells': occupied_cells,
            'empty_cells': empty_cells,
            'occupancy_pct': round(occupancy_pct, 1),
            'total_detections': len(relevant_dets),
            'all_detections': len(detections),
            'empty_regions': empty_regions,
        }

    def _find_empty_regions(self, grid):
        """Find contiguous empty regions using flood-fill."""
        visited = np.zeros_like(grid, dtype=bool)
        regions = []

        for r in range(self.grid_rows):
            for c in range(self.grid_cols):
                if grid[r, c] == 0 and not visited[r, c]:
                    # BFS flood fill
                    region_cells = []
                    queue = [(r, c)]
                    visited[r, c] = True

                    while queue:
                        cr, cc = queue.pop(0)
                        region_cells.append((cr, cc))

                        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                            nr, nc = cr + dr, cc + dc
                            if (0 <= nr < self.grid_rows and
                                    0 <= nc < self.grid_cols and
                                    not visited[nr, nc] and
                                    grid[nr, nc] == 0):
                                visited[nr, nc] = True
                                queue.append((nr, nc))

                    regions.append({
                        'size': len(region_cells),
                        'cells': region_cells,
                    })

        # Sort by size descending
        regions.sort(key=lambda x: x['size'], reverse=True)
        return regions

    def draw_overlay(self, image, analysis, detections):
        """Draw grid overlay with occupancy visualization."""
        vis = image.copy()
        h, w = vis.shape[:2]
        cell_h = h / self.grid_rows
        cell_w = w / self.grid_cols

        grid = np.array(analysis['grid'])

        # Draw colored grid overlay
        overlay = vis.copy()
        for r in range(self.grid_rows):
            for c in range(self.grid_cols):
                x1 = int(c * cell_w)
                y1 = int(r * cell_h)
                x2 = int((c + 1) * cell_w)
                y2 = int((r + 1) * cell_h)

                if grid[r, c] == 1:
                    # Occupied — green
                    cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 180, 0), -1)
                else:
                    # Empty — red
                    cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 0, 200), -1)

        vis = cv2.addWeighted(overlay, 0.25, vis, 0.75, 0)

        # Draw grid lines
        for r in range(self.grid_rows + 1):
            y = int(r * cell_h)
            cv2.line(vis, (0, y), (w, y), (255, 255, 255), 1)
        for c in range(self.grid_cols + 1):
            x = int(c * cell_w)
            cv2.line(vis, (x, 0), (x, h), (255, 255, 255), 1)

        # Draw cell labels (E = empty, O = occupied)
        for r in range(self.grid_rows):
            for c in range(self.grid_cols):
                x = int(c * cell_w + cell_w / 2 - 8)
                y = int(r * cell_h + cell_h / 2 + 8)
                label = 'O' if grid[r, c] == 1 else 'E'
                color = (0, 255, 0) if grid[r, c] == 1 else (0, 0, 255)
                cv2.putText(vis, label, (x, y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        # Draw detection bounding boxes
        for det in detections:
            relevant = (self.relevant_classes is None or
                        det['class_name'] in self.relevant_classes)
            if relevant:
                color = (0, 255, 0)
            else:
                color = (128, 128, 128)

            x1 = int(det['x1'])
            y1 = int(det['y1'])
            x2 = int(det['x2'])
            y2 = int(det['y2'])
            cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)

            label = f"{det['class_name']} {det['confidence']:.0%}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)
            cv2.rectangle(vis, (x1, y2), (x1 + tw, y2 + th + 6), color, -1)
            cv2.putText(vis, label, (x1, y2 + th + 3),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

        # HUD panel at top
        panel_h = 80
        cv2.rectangle(vis, (0, 0), (w, panel_h), (0, 0, 0), -1)

        occ = analysis['occupancy_pct']
        occ_color = (0, 255, 0) if occ > 70 else (0, 255, 255) if occ > 40 else (0, 0, 255)

        cv2.putText(vis, f"SHELF OCCUPANCY: {occ:.1f}%", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, occ_color, 2)
        cv2.putText(vis,
                    f"Occupied: {analysis['occupied_cells']}/{analysis['total_cells']} cells | "
                    f"Objects: {analysis['total_detections']} | "
                    f"Empty gaps: {len(analysis['empty_regions'])}",
                    (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)

        # Occupancy bar
        bar_x = w - 210
        bar_w_total = 200
        bar_h_size = 25
        bar_y = 10
        cv2.rectangle(vis, (bar_x, bar_y),
                      (bar_x + bar_w_total, bar_y + bar_h_size),
                      (40, 40, 40), -1)
        filled_w = int(bar_w_total * occ / 100)
        cv2.rectangle(vis, (bar_x, bar_y),
                      (bar_x + filled_w, bar_y + bar_h_size),
                      occ_color, -1)
        cv2.rectangle(vis, (bar_x, bar_y),
                      (bar_x + bar_w_total, bar_y + bar_h_size),
                      (255, 255, 255), 1)

        return vis


def parse_args():
    parser = argparse.ArgumentParser(
        description='Retail Shelf Monitor — Empty Space Detection'
    )
    parser.add_argument('--image', type=str, default='',
                        help='Single image to analyze')
    parser.add_argument('--image-dir', type=str, default='',
                        help='Directory of shelf images')
    parser.add_argument('--model', type=str, default='yolov8n.pt',
                        help='YOLO model path')
    parser.add_argument('--output-dir', type=str,
                        default='./results/shelf_monitor',
                        help='Output directory')
    parser.add_argument('--conf', type=float, default=0.25,
                        help='Detection confidence threshold')
    parser.add_argument('--grid-rows', type=int, default=4,
                        help='Number of grid rows')
    parser.add_argument('--grid-cols', type=int, default=6,
                        help='Number of grid columns')
    parser.add_argument('--all-classes', action='store_true', default=False,
                        help='Use all COCO classes (not just shelf-relevant)')
    return parser.parse_args()


def process_image(model, analyzer, image_path, output_dir, conf, relevant_classes):
    """Process a single shelf image."""
    image = cv2.imread(str(image_path))
    if image is None:
        print(f'  [!] Cannot read: {image_path}')
        return None

    # Detect objects
    results = model.predict(image, conf=conf, verbose=False)
    class_names = model.names if hasattr(model, 'names') else {}

    detections = []
    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            cls_id = int(box.cls[0])
            c = float(box.conf[0])
            cls_name = class_names.get(cls_id, f'class_{cls_id}')
            detections.append({
                'class_name': cls_name,
                'class_id': cls_id,
                'confidence': c,
                'x1': float(x1), 'y1': float(y1),
                'x2': float(x2), 'y2': float(y2),
            })

    # Analyze shelf
    analysis = analyzer.analyze(image, detections)

    # Draw visualization
    vis = analyzer.draw_overlay(image, analysis, detections)

    # Save outputs
    stem = Path(image_path).stem
    vis_path = output_dir / f'{stem}_analyzed.jpg'
    cv2.imwrite(str(vis_path), vis)

    report = {
        'image': os.path.basename(str(image_path)),
        'image_size': {'width': image.shape[1], 'height': image.shape[0]},
        'grid_size': {'rows': analyzer.grid_rows, 'cols': analyzer.grid_cols},
        'occupancy_pct': analysis['occupancy_pct'],
        'occupied_cells': analysis['occupied_cells'],
        'empty_cells': analysis['empty_cells'],
        'total_cells': analysis['total_cells'],
        'total_detections': analysis['total_detections'],
        'all_detections': analysis['all_detections'],
        'empty_regions': [
            {'size': reg['size'], 'cells': reg['cells']}
            for reg in analysis['empty_regions']
        ],
        'class_counts': dict(defaultdict(int)),
    }

    # Count per class
    cls_counts = defaultdict(int)
    for det in detections:
        if relevant_classes is None or det['class_name'] in relevant_classes:
            cls_counts[det['class_name']] += 1
    report['class_counts'] = dict(cls_counts)

    json_path = output_dir / f'{stem}_report.json'
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2, default=str)

    return analysis


def main():
    args = parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Collect images to process
    image_paths = []
    if args.image:
        p = Path(args.image)
        if p.exists():
            image_paths.append(p)
        else:
            raise FileNotFoundError(f'Image not found: {p}')
    elif args.image_dir:
        d = Path(args.image_dir)
        if not d.exists():
            raise FileNotFoundError(f'Directory not found: {d}')
        exts = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
        image_paths = sorted([f for f in d.iterdir() if f.suffix.lower() in exts])
    else:
        # Default: try sample input directory
        default_dir = Path('./sample input')
        if default_dir.exists():
            exts = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
            image_paths = sorted([f for f in default_dir.iterdir()
                                  if f.suffix.lower() in exts])

    if not image_paths:
        print('[!] No images found. Use --image or --image-dir to specify input.')
        print('    Example: python shelf_monitor.py --image shelf_photo.jpg')
        return

    model_path = resolve_model_path(args.model)
    relevant_classes = None if args.all_classes else SHELF_RELEVANT_CLASSES

    print('=' * 70)
    print('RETAIL SHELF MONITOR — EMPTY SPACE DETECTION')
    print('=' * 70)
    print(f'Model       : {model_path}')
    print(f'Images      : {len(image_paths)}')
    print(f'Grid size   : {args.grid_rows} × {args.grid_cols}')
    print(f'Confidence  : {args.conf}')
    print(f'Classes     : {"All COCO" if args.all_classes else "Shelf-relevant only"}')
    print(f'Output dir  : {output_dir}')
    print('=' * 70)

    model = YOLO(str(model_path))
    analyzer = ShelfAnalyzer(
        grid_rows=args.grid_rows,
        grid_cols=args.grid_cols,
        relevant_classes=relevant_classes,
    )

    start_time = time.time()
    results_summary = []

    print(f'\nAnalyzing {len(image_paths)} image(s)...\n')

    for i, image_path in enumerate(image_paths, 1):
        analysis = process_image(model, analyzer, image_path, output_dir,
                                 args.conf, relevant_classes)

        if analysis:
            occ = analysis['occupancy_pct']
            status = '🟢 STOCKED' if occ > 70 else '🟡 PARTIAL' if occ > 40 else '🔴 LOW'
            print(f'  [{i}/{len(image_paths)}] {image_path.name:30s} → '
                  f'Occupancy: {occ:5.1f}% ({analysis["occupied_cells"]}/'
                  f'{analysis["total_cells"]} cells) {status}')
            results_summary.append({
                'image': image_path.name,
                'occupancy_pct': occ,
                'occupied': analysis['occupied_cells'],
                'empty': analysis['empty_cells'],
                'detections': analysis['total_detections'],
            })

    elapsed = time.time() - start_time

    # Overall summary
    if results_summary:
        avg_occ = np.mean([r['occupancy_pct'] for r in results_summary])
        total_empty = sum(r['empty'] for r in results_summary)
        total_dets = sum(r['detections'] for r in results_summary)

        # Save combined report
        combined = {
            'total_images': len(results_summary),
            'avg_occupancy_pct': round(avg_occ, 1),
            'total_empty_cells': total_empty,
            'total_detections': total_dets,
            'per_image': results_summary,
        }
        combined_path = output_dir / 'shelf_summary.json'
        with open(combined_path, 'w', encoding='utf-8') as f:
            json.dump(combined, f, indent=2)

        print('\n' + '=' * 70)
        print('SHELF MONITORING SUMMARY')
        print('=' * 70)
        print(f'Images analyzed    : {len(results_summary)}')
        print(f'Avg occupancy      : {avg_occ:.1f}%')
        print(f'Total empty cells  : {total_empty}')
        print(f'Total detections   : {total_dets}')
        print(f'Processing time    : {elapsed:.1f} sec')
        print(f'\nOutputs:')
        print(f'  Analyzed images  : {output_dir}/*_analyzed.jpg')
        print(f'  Per-image reports: {output_dir}/*_report.json')
        print(f'  Summary          : {combined_path}')
        print('=' * 70 + '\n')


if __name__ == '__main__':
    main()
