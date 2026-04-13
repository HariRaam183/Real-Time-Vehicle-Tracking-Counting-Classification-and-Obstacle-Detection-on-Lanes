"""
Unified Demo — Run ALL Features in One Command
=================================================
Processes video with ALL features combined into a single annotated output:
  - Object tracking with IDs (centroid tracker)
  - Traffic violation detection (stop-line, wrong-way, speed)
  - Live object counting with per-class stats
  - Restricted zone intrusion alerts
Then runs image-based features:
  - Auto annotation on sample images
  - Shelf monitoring analysis

Usage:
    python run_all_features.py
    python run_all_features.py --video ./Dataset/Sample_Video_HighQuality.mp4 --show
    python run_all_features.py --max-frames 300 --show
"""

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from collections import defaultdict, deque
from pathlib import Path

import cv2
import numpy as np

from ultralytics import YOLO

try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False


# =============================================================================
# Centroid Tracker
# =============================================================================

class CentroidTracker:
    """Simple centroid-based multi-object tracker."""

    def __init__(self, max_disappeared=30, max_distance=80):
        self.next_id = 0
        self.objects = {}
        self.bboxes = {}
        self.disappeared = {}
        self.max_disappeared = max_disappeared
        self.max_distance = max_distance

    def register(self, centroid, bbox):
        obj_id = self.next_id
        self.objects[obj_id] = centroid
        self.bboxes[obj_id] = bbox
        self.disappeared[obj_id] = 0
        self.next_id += 1
        return obj_id

    def deregister(self, obj_id):
        del self.objects[obj_id]
        del self.bboxes[obj_id]
        del self.disappeared[obj_id]

    def update(self, detections):
        if len(detections) == 0:
            for obj_id in list(self.disappeared.keys()):
                self.disappeared[obj_id] += 1
                if self.disappeared[obj_id] > self.max_disappeared:
                    self.deregister(obj_id)
            return {}

        input_centroids = []
        input_bboxes = []
        input_meta = []
        for det in detections:
            x1, y1, x2, y2, cls_id, conf = det
            cx = (x1 + x2) / 2
            cy = (y1 + y2) / 2
            input_centroids.append((cx, cy))
            input_bboxes.append((x1, y1, x2, y2))
            input_meta.append((cls_id, conf))

        if len(self.objects) == 0:
            result = {}
            for i in range(len(input_centroids)):
                tid = self.register(input_centroids[i], input_bboxes[i])
                x1, y1, x2, y2 = input_bboxes[i]
                cls_id, conf = input_meta[i]
                result[tid] = (x1, y1, x2, y2, cls_id, conf)
            return result

        obj_ids = list(self.objects.keys())
        obj_centroids = list(self.objects.values())

        D = np.zeros((len(obj_centroids), len(input_centroids)))
        for i, (ox, oy) in enumerate(obj_centroids):
            for j, (ix, iy) in enumerate(input_centroids):
                D[i, j] = np.sqrt((ox - ix) ** 2 + (oy - iy) ** 2)

        rows = D.min(axis=1).argsort()
        cols = D.argmin(axis=1)[rows]

        used_rows = set()
        used_cols = set()
        result = {}

        for row, col in zip(rows, cols):
            if row in used_rows or col in used_cols:
                continue
            if D[row, col] > self.max_distance:
                continue
            obj_id = obj_ids[row]
            self.objects[obj_id] = input_centroids[col]
            self.bboxes[obj_id] = input_bboxes[col]
            self.disappeared[obj_id] = 0
            x1, y1, x2, y2 = input_bboxes[col]
            cls_id, conf = input_meta[col]
            result[obj_id] = (x1, y1, x2, y2, cls_id, conf)
            used_rows.add(row)
            used_cols.add(col)

        for row in range(len(obj_centroids)):
            if row not in used_rows:
                obj_id = obj_ids[row]
                self.disappeared[obj_id] += 1
                if self.disappeared[obj_id] > self.max_disappeared:
                    self.deregister(obj_id)

        for col in range(len(input_centroids)):
            if col not in used_cols:
                tid = self.register(input_centroids[col], input_bboxes[col])
                x1, y1, x2, y2 = input_bboxes[col]
                cls_id, conf = input_meta[col]
                result[tid] = (x1, y1, x2, y2, cls_id, conf)

        return result


# =============================================================================
# Restricted Zone
# =============================================================================

class RestrictedZone:
    def __init__(self, zone_id, x1_pct, y1_pct, x2_pct, y2_pct, label=None):
        self.zone_id = zone_id
        self.x1_pct = x1_pct
        self.y1_pct = y1_pct
        self.x2_pct = x2_pct
        self.y2_pct = y2_pct
        self.label = label or f'Zone-{zone_id}'

    def get_pixel_coords(self, fw, fh):
        return (int(fw * self.x1_pct / 100), int(fh * self.y1_pct / 100),
                int(fw * self.x2_pct / 100), int(fh * self.y2_pct / 100))

    def contains_point(self, cx, cy, fw, fh):
        x1, y1, x2, y2 = self.get_pixel_coords(fw, fh)
        return x1 <= cx <= x2 and y1 <= cy <= y2


# =============================================================================
# Analytics Generator
# =============================================================================

def generate_analytics(frame_data, class_totals, all_centers,
                       frame_w, frame_h, fps, output_dir, video_name,
                       total_frames, elapsed, violation_log, zone_alerts):
    """Generate all charts, CSV, JSON, and HTML report."""
    output_dir = Path(output_dir)

    # --- CSV: frame counts ---
    all_class_names = sorted(class_totals.keys())
    csv_path = output_dir / 'frame_counts.csv'
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        fieldnames = ['frame', 'time_sec', 'total'] + all_class_names
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for d in frame_data:
            row = {'frame': d['frame'], 'time_sec': round(d['frame'] / fps, 2),
                   'total': d['total']}
            for cls in all_class_names:
                row[cls] = d['classes'].get(cls, 0)
            writer.writerow(row)

    # --- CSV: violations ---
    if violation_log:
        viol_csv = output_dir / 'violation_report.csv'
        with open(viol_csv, 'w', newline='', encoding='utf-8') as f:
            fieldnames = ['frame', 'time_sec', 'track_id', 'class',
                          'confidence', 'violation', 'cx', 'cy']
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(violation_log)

    # --- CSV: zone alerts ---
    if zone_alerts:
        zone_csv = output_dir / 'zone_alerts.csv'
        with open(zone_csv, 'w', newline='', encoding='utf-8') as f:
            fieldnames = ['frame', 'time_sec', 'class', 'confidence',
                          'zone', 'cx', 'cy']
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(zone_alerts)

    # --- JSON summary ---
    summary = {
        'video': video_name,
        'total_frames': total_frames,
        'fps': fps,
        'processing_time_sec': round(elapsed, 2),
        'total_detections': sum(class_totals.values()),
        'avg_objects_per_frame': round(np.mean([d['total'] for d in frame_data]), 2) if frame_data else 0,
        'peak_count': max((d['total'] for d in frame_data), default=0),
        'class_totals': dict(class_totals),
        'total_violations': len(violation_log),
        'total_zone_alerts': len(zone_alerts),
    }
    with open(output_dir / 'summary.json', 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2)

    # --- Charts ---
    if HAS_MATPLOTLIB and frame_data:
        time_sec = [d['frame'] / fps for d in frame_data]
        totals = [d['total'] for d in frame_data]

        # Chart 1: Count over time
        fig, ax = plt.subplots(figsize=(14, 5))
        ax.fill_between(time_sec, totals, alpha=0.3, color='#2196F3')
        ax.plot(time_sec, totals, color='#1565C0', linewidth=1.5)
        ax.set_xlabel('Time (seconds)', fontsize=12)
        ax.set_ylabel('Object Count', fontsize=12)
        ax.set_title('Object Count Over Time', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(str(output_dir / 'count_over_time.png'), dpi=150)
        plt.close()

        # Chart 2: Class distribution
        if class_totals:
            sorted_items = sorted(class_totals.items(), key=lambda x: x[1], reverse=True)
            classes = [x[0] for x in sorted_items]
            counts = [x[1] for x in sorted_items]
            colors = plt.cm.Set3(np.linspace(0, 1, max(len(classes), 3)))

            fig, ax = plt.subplots(figsize=(10, max(4, len(classes) * 0.5)))
            bars = ax.barh(range(len(classes)), counts,
                           color=[colors[i % len(colors)] for i in range(len(classes))])
            ax.set_yticks(range(len(classes)))
            ax.set_yticklabels(classes, fontsize=11)
            ax.set_xlabel('Total Detections', fontsize=12)
            ax.set_title('Detection Count by Class', fontsize=14, fontweight='bold')
            ax.invert_yaxis()
            for bar, count in zip(bars, counts):
                ax.text(bar.get_width() + max(counts) * 0.01,
                        bar.get_y() + bar.get_height() / 2,
                        str(count), va='center', fontsize=10, fontweight='bold')
            plt.tight_layout()
            plt.savefig(str(output_dir / 'class_distribution.png'), dpi=150)
            plt.close()

        # Chart 3: Heatmap
        if all_centers:
            heatmap = np.zeros((frame_h, frame_w), dtype=np.float32)
            for cx, cy in all_centers:
                x = min(max(int(cx), 0), frame_w - 1)
                y = min(max(int(cy), 0), frame_h - 1)
                heatmap[y, x] += 1
            heatmap = cv2.GaussianBlur(heatmap, (0, 0), sigmaX=30, sigmaY=30)

            fig, ax = plt.subplots(figsize=(12, 8))
            ax.imshow(heatmap, cmap='hot', interpolation='bilinear', aspect='auto')
            ax.set_title('Detection Density Heatmap', fontsize=14, fontweight='bold')
            plt.colorbar(ax.images[0], ax=ax, label='Density')
            plt.tight_layout()
            plt.savefig(str(output_dir / 'density_heatmap.png'), dpi=150)
            plt.close()

        # Chart 4: Violations over time
        if violation_log:
            viol_frames = [v['frame'] for v in violation_log]
            viol_times = [v['frame'] / fps for v in violation_log]
            cumulative = list(range(1, len(viol_times) + 1))

            fig, ax = plt.subplots(figsize=(14, 5))
            ax.plot(viol_times, cumulative, color='#e53935', linewidth=2)
            ax.fill_between(viol_times, cumulative, alpha=0.2, color='#e53935')
            ax.set_xlabel('Time (seconds)', fontsize=12)
            ax.set_ylabel('Cumulative Violations', fontsize=12)
            ax.set_title('Traffic Violations Over Time', fontsize=14, fontweight='bold')
            ax.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig(str(output_dir / 'violations_over_time.png'), dpi=150)
            plt.close()

        print('  [+] Charts saved')

    # --- HTML Report ---
    total_dets = sum(class_totals.values())
    avg_count = summary['avg_objects_per_frame']
    peak = summary['peak_count']

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"><meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>All Features Analytics — {video_name}</title>
<style>
* {{ margin:0; padding:0; box-sizing:border-box; }}
body {{ font-family:'Segoe UI',sans-serif; background:#0f172a; color:#e2e8f0; padding:20px; }}
.container {{ max-width:1200px; margin:0 auto; }}
h1 {{ color:#60a5fa; font-size:2em; margin-bottom:10px; }}
h2 {{ color:#93c5fd; font-size:1.4em; margin:30px 0 15px; border-bottom:1px solid #334155; padding-bottom:8px; }}
.stats-grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(180px,1fr)); gap:15px; margin:20px 0; }}
.stat-card {{ background:#1e293b; border-radius:12px; padding:20px; text-align:center; border:1px solid #334155; }}
.stat-value {{ font-size:2em; font-weight:bold; color:#60a5fa; }}
.stat-label {{ font-size:0.9em; color:#94a3b8; margin-top:5px; }}
.stat-card.danger .stat-value {{ color:#f87171; }}
.stat-card.warning .stat-value {{ color:#fbbf24; }}
.chart-grid {{ display:grid; grid-template-columns:1fr; gap:20px; }}
.chart-card {{ background:#1e293b; border-radius:12px; padding:15px; border:1px solid #334155; }}
.chart-card img {{ width:100%; border-radius:8px; }}
table {{ width:100%; border-collapse:collapse; margin:15px 0; }}
th,td {{ padding:10px 15px; text-align:left; border-bottom:1px solid #334155; }}
th {{ background:#1e293b; color:#60a5fa; font-weight:600; }}
.footer {{ margin-top:40px; padding-top:20px; border-top:1px solid #334155; color:#64748b; font-size:0.85em; text-align:center; }}
.badge {{ display:inline-block; padding:3px 10px; border-radius:8px; font-size:0.8em; font-weight:600; }}
.badge-red {{ background:#7f1d1d; color:#fca5a5; }}
.badge-green {{ background:#14532d; color:#86efac; }}
.badge-yellow {{ background:#713f12; color:#fde68a; }}
</style>
</head>
<body>
<div class="container">
<h1>🎯 Unified Object Detection — All Features Report</h1>
<p style="color:#94a3b8">Video: {video_name} | Processed {total_frames} frames in {elapsed:.1f}s</p>

<h2>📊 Overview Statistics</h2>
<div class="stats-grid">
<div class="stat-card"><div class="stat-value">{total_frames}</div><div class="stat-label">Frames Processed</div></div>
<div class="stat-card"><div class="stat-value">{total_dets:,}</div><div class="stat-label">Total Detections</div></div>
<div class="stat-card"><div class="stat-value">{avg_count:.1f}</div><div class="stat-label">Avg Objects/Frame</div></div>
<div class="stat-card"><div class="stat-value">{peak}</div><div class="stat-label">Peak Count</div></div>
<div class="stat-card danger"><div class="stat-value">{len(violation_log)}</div><div class="stat-label">Traffic Violations</div></div>
<div class="stat-card warning"><div class="stat-value">{len(zone_alerts)}</div><div class="stat-label">Zone Intrusions</div></div>
<div class="stat-card"><div class="stat-value">{len(class_totals)}</div><div class="stat-label">Unique Classes</div></div>
<div class="stat-card"><div class="stat-value">{elapsed:.1f}s</div><div class="stat-label">Processing Time</div></div>
</div>

<h2>📈 Analytics Charts</h2>
<div class="chart-grid">
<div class="chart-card"><img src="count_over_time.png" alt="Count over time"></div>
<div class="chart-card"><img src="class_distribution.png" alt="Class distribution"></div>
<div class="chart-card"><img src="density_heatmap.png" alt="Heatmap"></div>
<div class="chart-card"><img src="violations_over_time.png" alt="Violations"></div>
</div>

<h2>📋 Class Summary</h2>
<table><tr><th>Class</th><th>Total Detections</th><th>Percentage</th></tr>
"""
    for cls, count in sorted(class_totals.items(), key=lambda x: x[1], reverse=True):
        pct = (count / total_dets * 100) if total_dets > 0 else 0
        html += f'<tr><td>{cls}</td><td>{count:,}</td><td>{pct:.1f}%</td></tr>\n'

    html += f"""</table>
<div class="footer">Generated at {time.strftime('%Y-%m-%d %H:%M:%S')} | Unified Object Detection Dashboard</div>
</div></body></html>"""

    with open(output_dir / 'full_report.html', 'w', encoding='utf-8') as f:
        f.write(html)
    print(f'  [+] HTML report saved: {output_dir / "full_report.html"}')


# =============================================================================
# Main Unified Pipeline
# =============================================================================

def resolve_model_path(model_path):
    candidate = Path(model_path)
    if candidate.exists():
        return candidate
    runs = sorted(Path('./models').glob('**/weights/best.pt'),
                  key=lambda p: p.stat().st_mtime)
    if runs:
        return runs[-1]
    base = Path('yolov8n.pt')
    if base.exists():
        return base
    raise FileNotFoundError('No model found.')


def parse_args():
    parser = argparse.ArgumentParser(
        description='Unified Demo — Run ALL Features in One Command'
    )
    parser.add_argument('--model', type=str,
                        default='./models/vehicles_yolo/weights/best.pt',
                        help='YOLO model path')
    parser.add_argument('--video', type=str,
                        default='./Dataset/Sample_Video_HighQuality.mp4',
                        help='Input video')
    parser.add_argument('--output-dir', type=str,
                        default='./results/all_features',
                        help='Output directory')
    parser.add_argument('--conf', type=float, default=0.30,
                        help='Detection confidence')
    parser.add_argument('--stop-line', type=float, default=60,
                        help='Stop-line %% of frame height')
    parser.add_argument('--direction', type=str, default='down',
                        choices=['up', 'down'])
    parser.add_argument('--speed-threshold', type=float, default=50)
    parser.add_argument('--zone', type=str, default='20,50,80,90',
                        help='Restricted zone as x1,y1,x2,y2 in %%')
    parser.add_argument('--max-frames', type=int, default=0,
                        help='Max frames (0=all)')
    parser.add_argument('--show', action='store_true', default=False,
                        help='Show live video window')
    parser.add_argument('--image-dir', type=str, default='./sample input',
                        help='Image dir for auto-annotation and shelf monitor')
    return parser.parse_args()


def main():
    args = parse_args()

    video_path = Path(args.video)
    if not video_path.exists():
        raise FileNotFoundError(f'Video not found: {video_path}')

    model_path = resolve_model_path(args.model)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / 'violation_crops').mkdir(exist_ok=True)
    (output_dir / 'annotations').mkdir(exist_ok=True)
    (output_dir / 'shelf_analysis').mkdir(exist_ok=True)

    # Parse zone
    zone_parts = [float(x.strip()) for x in args.zone.split(',')]
    zone = RestrictedZone(0, *zone_parts, label='RESTRICTED')

    print()
    print('=' * 70)
    print('  UNIFIED OBJECT DETECTION — ALL FEATURES DEMO')
    print('=' * 70)
    print(f'  Model        : {model_path}')
    print(f'  Video        : {video_path}')
    print(f'  Confidence   : {args.conf}')
    print(f'  Stop-line    : {args.stop_line}% of frame height')
    print(f'  Direction    : {args.direction}')
    print(f'  Zone         : ({zone.x1_pct}%, {zone.y1_pct}%) → ({zone.x2_pct}%, {zone.y2_pct}%)')
    print(f'  Output       : {output_dir}')
    print()
    print('  Features active:')
    print('    🚦 1. Traffic Violation Detection (tracking + stop-line + speed)')
    print('    📊 2. Object Counting & Analytics (live count + charts)')
    print('    🔒 3. Restricted Zone Intrusion Alerts')
    print('    🏷️  4. Auto Annotation (runs after video)')
    print('    🏪 5. Shelf Monitor (runs after video)')
    print('=' * 70)

    # Load model
    model = YOLO(str(model_path))
    class_names = model.names if hasattr(model, 'names') else {}

    # Open video
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f'Cannot open video: {video_path}')

    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    fw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    fh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # Output video
    out_path = str(output_dir / f'all_features_{video_path.stem}.mp4')
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(out_path, fourcc, fps, (fw, fh))

    # Tracker
    tracker = CentroidTracker(max_disappeared=30, max_distance=80)
    track_history = defaultdict(lambda: deque(maxlen=15))
    stop_line_crossed = set()

    # Counters
    violation_log = []
    zone_alerts = []
    frame_data = []
    class_totals = defaultdict(int)
    all_centers = []

    stop_line_pct = args.stop_line
    expected_dir = args.direction
    speed_thresh = args.speed_threshold

    frame_idx = 0
    start_time = time.time()

    print(f'\n  Processing {total_frames} frames at {fps:.0f} FPS...\n')

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if args.max_frames > 0 and frame_idx >= args.max_frames:
            break

        # ============ DETECT ============
        results = model.predict(frame, conf=args.conf, verbose=False)
        detections = []
        frame_classes = defaultdict(int)

        for r in results:
            for box in r.boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                detections.append((x1, y1, x2, y2, cls_id, conf))

                cls_name = class_names.get(cls_id, f'class_{cls_id}')
                frame_classes[cls_name] += 1
                class_totals[cls_name] += 1
                all_centers.append(((x1 + x2) / 2, (y1 + y2) / 2))

        total_this_frame = sum(frame_classes.values())
        frame_data.append({
            'frame': frame_idx,
            'total': total_this_frame,
            'classes': dict(frame_classes),
        })

        # ============ TRACK ============
        tracked = tracker.update(detections)

        # ============ DRAW RESTRICTED ZONE (Feature 3) ============
        zx1, zy1, zx2, zy2 = zone.get_pixel_coords(fw, fh)
        overlay = frame.copy()
        cv2.rectangle(overlay, (zx1, zy1), (zx2, zy2), (0, 0, 200), -1)
        frame = cv2.addWeighted(overlay, 0.12, frame, 0.88, 0)
        cv2.rectangle(frame, (zx1, zy1), (zx2, zy2), (0, 0, 255), 2)
        cv2.putText(frame, '!! RESTRICTED ZONE !!', (zx1 + 5, zy1 + 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

        # ============ DRAW STOP LINE (Feature 1) ============
        stop_y = int(fh * stop_line_pct / 100)
        cv2.line(frame, (0, stop_y), (fw, stop_y), (0, 200, 255), 2)
        cv2.putText(frame, 'STOP LINE', (fw - 150, stop_y - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2)

        # ============ PROCESS EACH TRACKED OBJECT ============
        intrusion_this_frame = False

        for tid, (x1, y1, x2, y2, cls_id, conf) in tracked.items():
            cx = (x1 + x2) / 2
            cy = (y1 + y2) / 2
            cls_name = class_names.get(cls_id, f'class_{cls_id}')
            track_history[tid].append((cx, cy))
            history = track_history[tid]

            violations = []

            # --- Stop-line violation ---
            if len(history) >= 2 and tid not in stop_line_crossed:
                prev_cy = history[-2][1]
                curr_cy = history[-1][1]
                if expected_dir == 'down' and prev_cy < stop_y <= curr_cy:
                    violations.append('STOP_LINE')
                    stop_line_crossed.add(tid)
                elif expected_dir == 'up' and prev_cy > stop_y >= curr_cy:
                    violations.append('STOP_LINE')
                    stop_line_crossed.add(tid)

            # --- Wrong-way ---
            if len(history) >= 5:
                dy = history[-1][1] - history[-5][1]
                if expected_dir == 'down' and dy < -20:
                    violations.append('WRONG_WAY')
                elif expected_dir == 'up' and dy > 20:
                    violations.append('WRONG_WAY')

            # --- Speed ---
            if len(history) >= 2:
                dx = history[-1][0] - history[-2][0]
                dy_speed = history[-1][1] - history[-2][1]
                speed = np.sqrt(dx ** 2 + dy_speed ** 2)
                if speed > speed_thresh:
                    violations.append(f'SPEED({speed:.0f})')

            # --- Zone intrusion ---
            in_zone = zone.contains_point(cx, cy, fw, fh)
            if in_zone:
                intrusion_this_frame = True
                zone_alerts.append({
                    'frame': frame_idx,
                    'time_sec': round(frame_idx / fps, 2),
                    'class': cls_name,
                    'confidence': round(conf, 3),
                    'zone': zone.label,
                    'cx': int(cx), 'cy': int(cy),
                })

            # Log violations
            for v in violations:
                violation_log.append({
                    'frame': frame_idx,
                    'time_sec': round(frame_idx / fps, 2),
                    'track_id': tid,
                    'class': cls_name,
                    'confidence': round(conf, 3),
                    'violation': v,
                    'cx': int(cx), 'cy': int(cy),
                })

            # --- Determine box color ---
            if violations:
                color = (0, 0, 255)  # Red for violations
            elif in_zone:
                color = (0, 100, 255)  # Orange for zone intrusion
            else:
                color = (0, 220, 0)  # Green for normal

            # --- Draw tracking trail ---
            if len(history) >= 2:
                pts = np.array(list(history), dtype=np.int32)
                cv2.polylines(frame, [pts], False, (255, 200, 0), 2)

            # --- Draw bounding box ---
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)

            # --- Build label ---
            tags = []
            if violations:
                tags.extend(violations)
            if in_zone:
                tags.append('INTRUSION')
            tag_str = ' | '.join(tags)
            if tag_str:
                label = f'[!] ID:{tid} {cls_name} {tag_str}'
            else:
                label = f'ID:{tid} {cls_name} {conf:.0%}'

            # --- Draw label ---
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            cv2.rectangle(frame, (int(x1), int(y1) - th - 8),
                          (int(x1) + tw + 4, int(y1)), color, -1)
            cv2.putText(frame, label, (int(x1) + 2, int(y1) - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)

        # --- Zone flash effect ---
        if intrusion_this_frame and frame_idx % 4 < 2:
            flash = frame.copy()
            cv2.rectangle(flash, (zx1, zy1), (zx2, zy2), (0, 0, 255), -1)
            frame = cv2.addWeighted(flash, 0.2, frame, 0.8, 0)

        # ============ HUD PANEL (top bar) ============
        panel_h = 110
        hud = frame.copy()
        cv2.rectangle(hud, (0, 0), (fw, panel_h), (0, 0, 0), -1)
        frame = cv2.addWeighted(hud, 0.7, frame, 0.3, 0)
        # Restore only the HUD area
        frame[0:panel_h, :] = cv2.addWeighted(
            hud[0:panel_h, :], 0.7,
            frame[0:panel_h, :], 0.3, 0
        )

        # Title bar
        cv2.putText(frame, 'UNIFIED OBJECT DETECTION — ALL FEATURES',
                    (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (96, 165, 250), 2)

        # Row 1: frame info + tracking
        elapsed_now = time.time() - start_time
        actual_fps = frame_idx / elapsed_now if elapsed_now > 0 else 0
        cv2.putText(frame,
                    f'Frame: {frame_idx}/{total_frames} | '
                    f'FPS: {actual_fps:.1f} | '
                    f'Tracked: {len(tracked)}',
                    (10, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        # Row 2: counting
        top_classes = sorted(frame_classes.items(), key=lambda x: x[1], reverse=True)[:4]
        count_str = ' | '.join(f'{c}: {n}' for c, n in top_classes)
        cv2.putText(frame,
                    f'Objects: {total_this_frame}  [{count_str}]',
                    (10, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (134, 239, 172), 1)

        # Row 3: violations + zone alerts
        viol_color = (252, 165, 165) if violation_log else (100, 200, 100)
        cv2.putText(frame,
                    f'Violations: {len(violation_log)} | '
                    f'Zone Alerts: {len(zone_alerts)} | '
                    f'{"!! INTRUSION !!" if intrusion_this_frame else "Zone: Clear"}',
                    (10, 96), cv2.FONT_HERSHEY_SIMPLEX, 0.5, viol_color, 1)

        # Feature badges (bottom-right)
        badge_y = fh - 15
        badges = ['TRACKING', 'COUNTING', 'VIOLATIONS', 'ZONE ALERT']
        badge_colors = [(41, 128, 185), (39, 174, 96), (192, 57, 43), (243, 156, 18)]
        bx = fw - 10
        for badge_text, badge_color in reversed(list(zip(badges, badge_colors))):
            (tw, th), _ = cv2.getTextSize(badge_text, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)
            bx -= tw + 16
            cv2.rectangle(frame, (bx, badge_y - th - 6), (bx + tw + 12, badge_y + 4),
                          badge_color, -1)
            cv2.putText(frame, badge_text, (bx + 6, badge_y - 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
            bx -= 8

        # ============ WRITE FRAME ============
        writer.write(frame)

        if args.show:
            cv2.imshow('All Features Demo', frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        frame_idx += 1
        if frame_idx % 50 == 0:
            print(f'  Frame {frame_idx:>5}/{total_frames} | '
                  f'Objects: {total_this_frame:>3} | '
                  f'Violations: {len(violation_log):>4} | '
                  f'Zone Alerts: {len(zone_alerts):>4} | '
                  f'{actual_fps:.1f} FPS')

    cap.release()
    writer.release()
    if args.show:
        cv2.destroyAllWindows()

    elapsed = time.time() - start_time

    # ========================================================================
    # PHASE 2: Generate Analytics
    # ========================================================================
    print('\n' + '-' * 70)
    print('  PHASE 2: Generating Analytics & Charts...')
    print('-' * 70)
    generate_analytics(frame_data, dict(class_totals), all_centers,
                       fw, fh, fps, str(output_dir), video_path.name,
                       frame_idx, elapsed, violation_log, zone_alerts)

    # ========================================================================
    # PHASE 3: Auto Annotation on sample images
    # ========================================================================
    image_dir = Path(args.image_dir)
    if image_dir.exists():
        print('\n' + '-' * 70)
        print('  PHASE 3: Auto Annotation on sample images...')
        print('-' * 70)
        anno_dir = output_dir / 'annotations'
        for fmt in ['voc_xml', 'yolo_txt', 'json', 'visualizations']:
            (anno_dir / fmt).mkdir(parents=True, exist_ok=True)

        exts = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}
        image_files = sorted([f for f in image_dir.iterdir()
                              if f.suffix.lower() in exts])

        if image_files:
            from xml.etree.ElementTree import Element, SubElement, tostring
            from xml.dom.minidom import parseString

            for img_path in image_files:
                image = cv2.imread(str(img_path))
                if image is None:
                    continue
                ih, iw = image.shape[:2]
                results = model.predict(image, conf=args.conf, verbose=False)

                dets = []
                for r in results:
                    for box in r.boxes:
                        bx1, by1, bx2, by2 = box.xyxy[0].cpu().numpy()
                        cid = int(box.cls[0])
                        cf = float(box.conf[0])
                        cn = class_names.get(cid, f'class_{cid}')
                        dets.append({'class_name': cn, 'class_id': cid,
                                     'confidence': cf,
                                     'x1': float(bx1), 'y1': float(by1),
                                     'x2': float(bx2), 'y2': float(by2)})

                stem = img_path.stem

                # VOC XML
                annotation = Element('annotation')
                SubElement(annotation, 'filename').text = img_path.name
                size = SubElement(annotation, 'size')
                SubElement(size, 'width').text = str(iw)
                SubElement(size, 'height').text = str(ih)
                SubElement(size, 'depth').text = '3'
                for det in dets:
                    obj = SubElement(annotation, 'object')
                    SubElement(obj, 'name').text = det['class_name']
                    SubElement(obj, 'confidence').text = str(round(det['confidence'], 4))
                    bndbox = SubElement(obj, 'bndbox')
                    SubElement(bndbox, 'xmin').text = str(int(det['x1']))
                    SubElement(bndbox, 'ymin').text = str(int(det['y1']))
                    SubElement(bndbox, 'xmax').text = str(int(det['x2']))
                    SubElement(bndbox, 'ymax').text = str(int(det['y2']))
                xml_str = parseString(tostring(annotation)).toprettyxml(indent='  ')
                with open(anno_dir / 'voc_xml' / f'{stem}.xml', 'w') as f:
                    f.write('\n'.join(xml_str.split('\n')[1:]))

                # YOLO TXT
                class_to_id = {name: idx for idx, name in class_names.items()}
                with open(anno_dir / 'yolo_txt' / f'{stem}.txt', 'w') as f:
                    for det in dets:
                        cid = class_to_id.get(det['class_name'], 0)
                        ncx = ((det['x1'] + det['x2']) / 2) / iw
                        ncy = ((det['y1'] + det['y2']) / 2) / ih
                        nw = (det['x2'] - det['x1']) / iw
                        nh = (det['y2'] - det['y1']) / ih
                        f.write(f'{cid} {ncx:.6f} {ncy:.6f} {nw:.6f} {nh:.6f}\n')

                # JSON
                with open(anno_dir / 'json' / f'{stem}.json', 'w') as f:
                    json.dump({'image': img_path.name, 'width': iw, 'height': ih,
                               'annotations': dets}, f, indent=2, default=str)

                # Visualization
                vis = image.copy()
                for det in dets:
                    cv2.rectangle(vis, (int(det['x1']), int(det['y1'])),
                                  (int(det['x2']), int(det['y2'])), (0, 255, 0), 2)
                    lbl = f"{det['class_name']} {det['confidence']:.0%}"
                    cv2.putText(vis, lbl, (int(det['x1']), int(det['y1']) - 5),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
                cv2.imwrite(str(anno_dir / 'visualizations' / f'{stem}_annotated.jpg'), vis)

                print(f'    {img_path.name:30s} → {len(dets)} objects annotated '
                      f'(VOC XML + YOLO TXT + JSON)')

            # classes.txt
            sorted_names = [class_names[i] for i in sorted(class_names.keys())]
            with open(anno_dir / 'yolo_txt' / 'classes.txt', 'w') as f:
                f.write('\n'.join(sorted_names) + '\n')
        else:
            print(f'    No images found in {image_dir}')
    else:
        print(f'\n  [!] Image dir not found: {image_dir} — skipping annotation & shelf monitor')

    # ========================================================================
    # PHASE 4: Shelf Monitor on sample images
    # ========================================================================
    if image_dir.exists():
        print('\n' + '-' * 70)
        print('  PHASE 4: Shelf Monitor Analysis...')
        print('-' * 70)
        shelf_dir = output_dir / 'shelf_analysis'
        image_files = sorted([f for f in image_dir.iterdir()
                              if f.suffix.lower() in {'.jpg', '.jpeg', '.png', '.webp'}])

        SHELF_CLASSES = {
            'bottle', 'cup', 'bowl', 'banana', 'apple', 'sandwich', 'orange',
            'broccoli', 'carrot', 'vase', 'potted plant', 'book', 'cell phone',
            'teddy bear', 'clock', 'wine glass',
        }

        grid_rows, grid_cols = 4, 6

        for img_path in image_files:
            image = cv2.imread(str(img_path))
            if image is None:
                continue
            ih, iw = image.shape[:2]
            cell_h, cell_w = ih / grid_rows, iw / grid_cols

            results = model.predict(image, conf=args.conf, verbose=False)
            grid = np.zeros((grid_rows, grid_cols), dtype=np.int32)

            det_count = 0
            for r in results:
                for box in r.boxes:
                    bx1, by1, bx2, by2 = box.xyxy[0].cpu().numpy()
                    cid = int(box.cls[0])
                    cn = class_names.get(cid, f'class_{cid}')
                    # Mark grid cells
                    col_s = max(0, int(bx1 / cell_w))
                    col_e = min(grid_cols - 1, int(bx2 / cell_w))
                    row_s = max(0, int(by1 / cell_h))
                    row_e = min(grid_rows - 1, int(by2 / cell_h))
                    for rr in range(row_s, row_e + 1):
                        for cc in range(col_s, col_e + 1):
                            grid[rr, cc] = 1
                    det_count += 1

            occupied = int(grid.sum())
            total_cells = grid_rows * grid_cols
            occ_pct = (occupied / total_cells) * 100

            # Draw overlay
            vis = image.copy()
            overlay_img = vis.copy()
            for rr in range(grid_rows):
                for cc in range(grid_cols):
                    gx1 = int(cc * cell_w)
                    gy1 = int(rr * cell_h)
                    gx2 = int((cc + 1) * cell_w)
                    gy2 = int((rr + 1) * cell_h)
                    clr = (0, 180, 0) if grid[rr, cc] == 1 else (0, 0, 200)
                    cv2.rectangle(overlay_img, (gx1, gy1), (gx2, gy2), clr, -1)
            vis = cv2.addWeighted(overlay_img, 0.25, vis, 0.75, 0)

            # Grid lines
            for rr in range(grid_rows + 1):
                gy = int(rr * cell_h)
                cv2.line(vis, (0, gy), (iw, gy), (255, 255, 255), 1)
            for cc in range(grid_cols + 1):
                gx = int(cc * cell_w)
                cv2.line(vis, (gx, 0), (gx, ih), (255, 255, 255), 1)

            # HUD
            clr = (0, 255, 0) if occ_pct > 70 else (0, 255, 255) if occ_pct > 40 else (0, 0, 255)
            cv2.rectangle(vis, (0, 0), (iw, 40), (0, 0, 0), -1)
            cv2.putText(vis, f'SHELF OCCUPANCY: {occ_pct:.1f}% '
                        f'({occupied}/{total_cells} cells) | Objects: {det_count}',
                        (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, clr, 2)

            cv2.imwrite(str(shelf_dir / f'{img_path.stem}_shelf.jpg'), vis)

            status = 'STOCKED' if occ_pct > 70 else 'PARTIAL' if occ_pct > 40 else 'LOW'
            print(f'    {img_path.name:30s} → Occupancy: {occ_pct:.1f}% [{status}]')

            with open(shelf_dir / f'{img_path.stem}_shelf.json', 'w') as f:
                json.dump({
                    'image': img_path.name, 'occupancy_pct': occ_pct,
                    'occupied_cells': occupied, 'total_cells': total_cells,
                    'detections': det_count, 'grid': grid.tolist(),
                }, f, indent=2)

    # ========================================================================
    # FINAL SUMMARY
    # ========================================================================
    print('\n' + '=' * 70)
    print('  ALL FEATURES — FINAL SUMMARY')
    print('=' * 70)
    print(f'  Frames processed      : {frame_idx}')
    print(f'  Total time            : {elapsed:.1f} sec')
    print(f'  Processing speed      : {frame_idx / elapsed:.1f} FPS')
    print(f'  Total detections      : {sum(class_totals.values()):,}')
    print(f'  Avg objects/frame     : {np.mean([d["total"] for d in frame_data]):.1f}')
    print(f'  Total violations      : {len(violation_log)}')
    print(f'  Total zone alerts     : {len(zone_alerts)}')
    print(f'  Unique classes        : {len(class_totals)}')

    if class_totals:
        print(f'\n  Class breakdown:')
        for cls, count in sorted(class_totals.items(), key=lambda x: x[1], reverse=True):
            print(f'    {cls:25s} : {count:,}')

    if violation_log:
        vtypes = defaultdict(int)
        for v in violation_log:
            vtypes[v['violation']] += 1
        print(f'\n  Violation breakdown:')
        for vt, c in sorted(vtypes.items()):
            print(f'    {vt:25s} : {c}')

    print(f'\n  Outputs:')
    print(f'    📹 Video          : {out_path}')
    print(f'    📊 Charts         : {output_dir}/*.png')
    print(f'    📄 HTML report    : {output_dir}/full_report.html')
    print(f'    📋 CSV data       : {output_dir}/*.csv')
    print(f'    🏷️  Annotations    : {output_dir}/annotations/')
    print(f'    🏪 Shelf analysis : {output_dir}/shelf_analysis/')
    print('=' * 70 + '\n')


if __name__ == '__main__':
    main()
