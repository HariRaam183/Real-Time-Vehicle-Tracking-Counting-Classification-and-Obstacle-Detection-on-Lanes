"""
Object Counting & Analytics Dashboard
=======================================
Processes video frame-by-frame with YOLOv8, counts detected objects per class,
and generates comprehensive analytics: charts, heatmaps, CSV export, and an
HTML report.

Usage:
    python object_counter_analytics.py --video ./Dataset/Sample_Video_HighQuality.mp4
    python object_counter_analytics.py --video input.mp4 --conf 0.3 --max-frames 500
"""

import argparse
import csv
import json
import os
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

try:
    import matplotlib
    matplotlib.use('Agg')  # Non-interactive backend
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False
    print('[!] matplotlib not installed. Charts will be skipped.')
    print('    Install: pip install matplotlib')

from ultralytics import YOLO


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
    raise FileNotFoundError(
        'No model found. Train first with train_yolo.py or pass --model.'
    )


def parse_args():
    parser = argparse.ArgumentParser(
        description='Object Counting & Analytics Dashboard'
    )
    parser.add_argument('--model', type=str,
                        default='./models/vehicles_yolo/weights/best.pt',
                        help='Path to YOLO model')
    parser.add_argument('--video', type=str,
                        default='./Dataset/Sample_Video_HighQuality.mp4',
                        help='Input video path')
    parser.add_argument('--output-dir', type=str,
                        default='./results/analytics',
                        help='Output directory')
    parser.add_argument('--conf', type=float, default=0.30,
                        help='Detection confidence threshold')
    parser.add_argument('--max-frames', type=int, default=0,
                        help='Max frames to process (0 = all)')
    parser.add_argument('--sample-every', type=int, default=1,
                        help='Process every Nth frame (increase for speed)')
    return parser.parse_args()


def generate_charts(frame_data, class_totals, output_dir, fps):
    """Generate matplotlib analytics charts."""
    if not HAS_MATPLOTLIB:
        return

    chart_dir = Path(output_dir)
    chart_dir.mkdir(parents=True, exist_ok=True)

    # Color palette
    colors = plt.cm.Set3(np.linspace(0, 1, max(len(class_totals), 3)))

    # ---- Chart 1: Object Count Over Time (line chart) ----
    fig, ax = plt.subplots(figsize=(14, 5))
    frames = [d['frame'] for d in frame_data]
    time_sec = [d['frame'] / fps for d in frame_data]
    total_counts = [d['total'] for d in frame_data]

    ax.fill_between(time_sec, total_counts, alpha=0.3, color='#2196F3')
    ax.plot(time_sec, total_counts, color='#1565C0', linewidth=1.5, label='Total Objects')
    ax.set_xlabel('Time (seconds)', fontsize=12)
    ax.set_ylabel('Object Count', fontsize=12)
    ax.set_title('Object Count Over Time', fontsize=14, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(str(chart_dir / 'count_over_time.png'), dpi=150)
    plt.close()

    # ---- Chart 2: Per-Class Count Over Time (stacked area) ----
    if len(class_totals) > 0:
        fig, ax = plt.subplots(figsize=(14, 5))
        sorted_classes = sorted(class_totals.keys(), key=lambda c: class_totals[c],
                                reverse=True)[:10]  # Top 10 classes
        class_series = {}
        for cls in sorted_classes:
            class_series[cls] = [d['classes'].get(cls, 0) for d in frame_data]

        ax.stackplot(time_sec, *class_series.values(),
                     labels=class_series.keys(), alpha=0.8)
        ax.set_xlabel('Time (seconds)', fontsize=12)
        ax.set_ylabel('Count', fontsize=12)
        ax.set_title('Per-Class Object Count Over Time', fontsize=14, fontweight='bold')
        ax.legend(loc='upper left', fontsize=9)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(str(chart_dir / 'per_class_over_time.png'), dpi=150)
        plt.close()

    # ---- Chart 3: Class Distribution (horizontal bar chart) ----
    if class_totals:
        sorted_items = sorted(class_totals.items(), key=lambda x: x[1], reverse=True)
        classes = [x[0] for x in sorted_items]
        counts = [x[1] for x in sorted_items]

        fig, ax = plt.subplots(figsize=(10, max(4, len(classes) * 0.5)))
        bars = ax.barh(range(len(classes)), counts,
                       color=[colors[i % len(colors)] for i in range(len(classes))],
                       edgecolor='white', linewidth=0.5)
        ax.set_yticks(range(len(classes)))
        ax.set_yticklabels(classes, fontsize=11)
        ax.set_xlabel('Total Detections (across all frames)', fontsize=12)
        ax.set_title('Detection Count by Class', fontsize=14, fontweight='bold')
        ax.invert_yaxis()

        for bar, count in zip(bars, counts):
            ax.text(bar.get_width() + max(counts) * 0.01, bar.get_y() + bar.get_height() / 2,
                    str(count), va='center', fontsize=10, fontweight='bold')

        plt.tight_layout()
        plt.savefig(str(chart_dir / 'class_distribution.png'), dpi=150)
        plt.close()

    print(f'  [✓] Charts saved to {chart_dir}/')


def generate_heatmap(all_centers, frame_w, frame_h, output_dir):
    """Generate spatial detection density heatmap."""
    if not HAS_MATPLOTLIB or len(all_centers) == 0:
        return

    heatmap = np.zeros((frame_h, frame_w), dtype=np.float32)
    for cx, cy in all_centers:
        x = min(max(int(cx), 0), frame_w - 1)
        y = min(max(int(cy), 0), frame_h - 1)
        heatmap[y, x] += 1

    # Apply Gaussian blur for smoother heatmap
    heatmap = cv2.GaussianBlur(heatmap, (0, 0), sigmaX=30, sigmaY=30)

    fig, ax = plt.subplots(figsize=(12, 8))
    im = ax.imshow(heatmap, cmap='hot', interpolation='bilinear', aspect='auto')
    ax.set_title('Detection Density Heatmap', fontsize=14, fontweight='bold')
    ax.set_xlabel('X (pixels)')
    ax.set_ylabel('Y (pixels)')
    plt.colorbar(im, ax=ax, label='Detection density')
    plt.tight_layout()
    plt.savefig(str(Path(output_dir) / 'density_heatmap.png'), dpi=150)
    plt.close()

    print(f'  [✓] Heatmap saved')


def generate_html_report(frame_data, class_totals, output_dir, video_name,
                         total_frames, fps, elapsed):
    """Generate an HTML analytics report."""
    chart_dir = Path(output_dir)

    peak_frame = max(frame_data, key=lambda d: d['total']) if frame_data else None
    avg_count = np.mean([d['total'] for d in frame_data]) if frame_data else 0
    total_detections = sum(class_totals.values())

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Object Counting Analytics — {video_name}</title>
    <style>
        * {{ margin: 0; padding: 0; box-sizing: border-box; }}
        body {{ font-family: 'Segoe UI', Tahoma, sans-serif; background: #0f172a; color: #e2e8f0; padding: 20px; }}
        .container {{ max-width: 1200px; margin: 0 auto; }}
        h1 {{ color: #60a5fa; font-size: 2em; margin-bottom: 10px; }}
        h2 {{ color: #93c5fd; font-size: 1.4em; margin: 30px 0 15px; border-bottom: 1px solid #334155; padding-bottom: 8px; }}
        .stats-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 15px; margin: 20px 0; }}
        .stat-card {{ background: #1e293b; border-radius: 12px; padding: 20px; text-align: center; border: 1px solid #334155; }}
        .stat-value {{ font-size: 2.2em; font-weight: bold; color: #60a5fa; }}
        .stat-label {{ font-size: 0.9em; color: #94a3b8; margin-top: 5px; }}
        .chart-grid {{ display: grid; grid-template-columns: 1fr; gap: 20px; }}
        .chart-card {{ background: #1e293b; border-radius: 12px; padding: 15px; border: 1px solid #334155; }}
        .chart-card img {{ width: 100%; border-radius: 8px; }}
        table {{ width: 100%; border-collapse: collapse; margin: 15px 0; }}
        th, td {{ padding: 10px 15px; text-align: left; border-bottom: 1px solid #334155; }}
        th {{ background: #1e293b; color: #60a5fa; font-weight: 600; }}
        tr:hover {{ background: #1e293b; }}
        .footer {{ margin-top: 40px; padding-top: 20px; border-top: 1px solid #334155; color: #64748b; font-size: 0.85em; text-align: center; }}
    </style>
</head>
<body>
    <div class="container">
        <h1>📊 Object Counting Analytics</h1>
        <p style="color:#94a3b8">Video: {video_name} | Generated by Object Counter Analytics</p>

        <div class="stats-grid">
            <div class="stat-card">
                <div class="stat-value">{total_frames}</div>
                <div class="stat-label">Frames Processed</div>
            </div>
            <div class="stat-card">
                <div class="stat-value">{total_detections:,}</div>
                <div class="stat-label">Total Detections</div>
            </div>
            <div class="stat-card">
                <div class="stat-value">{avg_count:.1f}</div>
                <div class="stat-label">Avg Objects / Frame</div>
            </div>
            <div class="stat-card">
                <div class="stat-value">{peak_frame['total'] if peak_frame else 0}</div>
                <div class="stat-label">Peak Count (Frame {peak_frame['frame'] if peak_frame else 'N/A'})</div>
            </div>
            <div class="stat-card">
                <div class="stat-value">{len(class_totals)}</div>
                <div class="stat-label">Unique Classes</div>
            </div>
            <div class="stat-card">
                <div class="stat-value">{elapsed:.1f}s</div>
                <div class="stat-label">Processing Time</div>
            </div>
        </div>

        <h2>📈 Charts</h2>
        <div class="chart-grid">
            <div class="chart-card"><img src="count_over_time.png" alt="Count over time"></div>
            <div class="chart-card"><img src="per_class_over_time.png" alt="Per class over time"></div>
            <div class="chart-card"><img src="class_distribution.png" alt="Class distribution"></div>
            <div class="chart-card"><img src="density_heatmap.png" alt="Density heatmap"></div>
        </div>

        <h2>📋 Class Summary</h2>
        <table>
            <tr><th>Class</th><th>Total Detections</th><th>% of Total</th></tr>
"""

    sorted_classes = sorted(class_totals.items(), key=lambda x: x[1], reverse=True)
    for cls, count in sorted_classes:
        pct = (count / total_detections * 100) if total_detections > 0 else 0
        html += f'            <tr><td>{cls}</td><td>{count:,}</td><td>{pct:.1f}%</td></tr>\n'

    html += f"""        </table>

        <div class="footer">
            Generated at {time.strftime('%Y-%m-%d %H:%M:%S')} | Object Counter Analytics Dashboard
        </div>
    </div>
</body>
</html>"""

    html_path = chart_dir / 'analytics_report.html'
    with open(html_path, 'w', encoding='utf-8') as f:
        f.write(html)
    print(f'  [✓] HTML report saved: {html_path}')


def main():
    args = parse_args()

    video_path = Path(args.video)
    if not video_path.exists():
        raise FileNotFoundError(f'Video not found: {video_path}')

    model_path = resolve_model_path(args.model)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print('=' * 70)
    print('OBJECT COUNTING & ANALYTICS DASHBOARD')
    print('=' * 70)
    print(f'Model       : {model_path}')
    print(f'Video       : {video_path}')
    print(f'Confidence  : {args.conf}')
    print(f'Sample every: {args.sample_every} frame(s)')
    print(f'Output dir  : {output_dir}')
    print('=' * 70)

    model = YOLO(str(model_path))
    class_names = model.names if hasattr(model, 'names') else {}

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f'Cannot open video: {video_path}')

    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames_vid = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    frame_data = []       # Per-frame stats
    class_totals = defaultdict(int)
    all_centers = []      # For heatmap

    frame_idx = 0
    processed = 0
    start_time = time.time()

    print(f'\nProcessing {total_frames_vid} frames...\n')

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if args.max_frames > 0 and processed >= args.max_frames:
            break

        if frame_idx % args.sample_every != 0:
            frame_idx += 1
            continue

        # Detect
        results = model.predict(frame, conf=args.conf, verbose=False)

        frame_classes = defaultdict(int)
        for r in results:
            for box in r.boxes:
                cls_id = int(box.cls[0])
                cls_name = class_names.get(cls_id, f'class_{cls_id}')
                frame_classes[cls_name] += 1
                class_totals[cls_name] += 1

                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                cx = (x1 + x2) / 2
                cy = (y1 + y2) / 2
                all_centers.append((cx, cy))

        total = sum(frame_classes.values())
        frame_data.append({
            'frame': frame_idx,
            'total': total,
            'classes': dict(frame_classes),
        })

        processed += 1
        frame_idx += 1

        if processed % 100 == 0:
            elapsed = time.time() - start_time
            print(f'  Processed {processed} frames | '
                  f'{processed / elapsed:.1f} FPS | '
                  f'Objects this frame: {total}')

    cap.release()
    elapsed = time.time() - start_time

    # --- Export CSV ---
    csv_path = output_dir / 'frame_counts.csv'
    all_class_names = sorted(class_totals.keys())
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        fieldnames = ['frame', 'time_sec', 'total'] + all_class_names
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for d in frame_data:
            row = {
                'frame': d['frame'],
                'time_sec': round(d['frame'] / fps, 2),
                'total': d['total'],
            }
            for cls in all_class_names:
                row[cls] = d['classes'].get(cls, 0)
            writer.writerow(row)

    # --- Export JSON summary ---
    summary = {
        'video': str(video_path),
        'total_frames_processed': processed,
        'fps': fps,
        'processing_time_sec': round(elapsed, 2),
        'total_detections': sum(class_totals.values()),
        'avg_objects_per_frame': round(np.mean([d['total'] for d in frame_data]), 2) if frame_data else 0,
        'peak_count': max(d['total'] for d in frame_data) if frame_data else 0,
        'class_totals': dict(class_totals),
    }
    json_path = output_dir / 'summary.json'
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2)

    # --- Generate charts ---
    print('\nGenerating analytics...')
    generate_charts(frame_data, class_totals, str(output_dir), fps)
    generate_heatmap(all_centers, frame_w, frame_h, str(output_dir))
    generate_html_report(frame_data, dict(class_totals), str(output_dir),
                         video_path.name, processed, fps, elapsed)

    # --- Summary ---
    print('\n' + '=' * 70)
    print('ANALYTICS SUMMARY')
    print('=' * 70)
    print(f'Frames processed       : {processed}')
    print(f'Processing time        : {elapsed:.1f} sec')
    print(f'Total detections       : {sum(class_totals.values()):,}')
    print(f'Avg objects/frame      : {summary["avg_objects_per_frame"]}')
    print(f'Peak count             : {summary["peak_count"]}')
    print(f'Unique classes         : {len(class_totals)}')

    print('\nClass breakdown:')
    for cls, count in sorted(class_totals.items(), key=lambda x: x[1], reverse=True):
        print(f'  {cls:25s} : {count:,}')

    print(f'\nOutputs:')
    print(f'  CSV data      : {csv_path}')
    print(f'  JSON summary  : {json_path}')
    print(f'  Charts        : {output_dir}/*.png')
    print(f'  HTML report   : {output_dir}/analytics_report.html')
    print('=' * 70 + '\n')


if __name__ == '__main__':
    main()
