"""
Restricted Zone Intrusion Alert System
========================================
Define forbidden zones in a video feed. When a detected object enters a
restricted zone, an alert is logged with timestamp, object class, and
confidence.  Produces an annotated output video and a CSV alert log.

Usage:
    # Define zone via CLI (coordinates as % of frame):
    python zone_intrusion_alert.py --video input.mp4 --zones "20,30,80,90"

    # Multiple zones:
    python zone_intrusion_alert.py --video input.mp4 --zones "10,20,50,50" "60,20,90,80"

    # Interactive mode (draw zone on first frame with mouse):
    python zone_intrusion_alert.py --video input.mp4 --interactive
"""

import argparse
import csv
import os
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from ultralytics import YOLO


# =============================================================================
# Zone Definition
# =============================================================================

class RestrictedZone:
    """Represents a rectangular restricted zone."""

    def __init__(self, zone_id, x1_pct, y1_pct, x2_pct, y2_pct, label=None):
        self.zone_id = zone_id
        self.x1_pct = x1_pct
        self.y1_pct = y1_pct
        self.x2_pct = x2_pct
        self.y2_pct = y2_pct
        self.label = label or f'Zone-{zone_id}'

    def get_pixel_coords(self, frame_w, frame_h):
        x1 = int(frame_w * self.x1_pct / 100)
        y1 = int(frame_h * self.y1_pct / 100)
        x2 = int(frame_w * self.x2_pct / 100)
        y2 = int(frame_h * self.y2_pct / 100)
        return x1, y1, x2, y2

    def contains_point(self, cx, cy, frame_w, frame_h):
        x1, y1, x2, y2 = self.get_pixel_coords(frame_w, frame_h)
        return x1 <= cx <= x2 and y1 <= cy <= y2


# =============================================================================
# Interactive Zone Drawing
# =============================================================================

class InteractiveZoneDrawer:
    """Draw zones on the first frame using mouse clicks."""

    def __init__(self):
        self.zones = []
        self.current_start = None
        self.drawing = False
        self.frame = None
        self.display_frame = None

    def mouse_callback(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            self.current_start = (x, y)
            self.drawing = True

        elif event == cv2.EVENT_MOUSEMOVE and self.drawing:
            self.display_frame = self.frame.copy()
            # Draw existing zones
            for zone_rect in self.zones:
                cv2.rectangle(self.display_frame, zone_rect[0], zone_rect[1],
                              (0, 0, 255), 2)
            # Draw current zone being drawn
            cv2.rectangle(self.display_frame, self.current_start, (x, y),
                          (0, 255, 255), 2)

        elif event == cv2.EVENT_LBUTTONUP:
            self.drawing = False
            self.zones.append((self.current_start, (x, y)))
            self.display_frame = self.frame.copy()
            for zone_rect in self.zones:
                cv2.rectangle(self.display_frame, zone_rect[0], zone_rect[1],
                              (0, 0, 255), 2)

    def draw_zones(self, frame):
        self.frame = frame.copy()
        self.display_frame = frame.copy()

        window_name = 'Draw Restricted Zones (Press ENTER when done, R to reset)'
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(window_name, self.mouse_callback)

        print('\n[*] Interactive Zone Drawing Mode')
        print('    - Click and drag to draw zones')
        print('    - Press ENTER/SPACE when done')
        print('    - Press R to reset all zones')
        print('    - Press Q to cancel\n')

        while True:
            display = self.display_frame.copy()
            cv2.putText(display, f'Zones drawn: {len(self.zones)} | '
                        'ENTER=done, R=reset, Q=cancel',
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.imshow(window_name, display)

            key = cv2.waitKey(30) & 0xFF
            if key in (13, 32):  # Enter or Space
                break
            elif key == ord('r'):
                self.zones = []
                self.display_frame = self.frame.copy()
            elif key == ord('q'):
                self.zones = []
                break

        cv2.destroyWindow(window_name)
        return self.zones


def parse_zone_string(zone_str):
    """Parse 'x1,y1,x2,y2' string into coordinates (as percentages)."""
    parts = [float(x.strip()) for x in zone_str.split(',')]
    if len(parts) != 4:
        raise ValueError(f'Zone must have 4 values (x1,y1,x2,y2), got: {zone_str}')
    return parts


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
        description='Restricted Zone Intrusion Alert System'
    )
    parser.add_argument('--model', type=str,
                        default='./models/vehicles_yolo/weights/best.pt',
                        help='Path to YOLO model')
    parser.add_argument('--video', type=str,
                        default='./Dataset/Sample_Video_HighQuality.mp4',
                        help='Input video path')
    parser.add_argument('--output-dir', type=str,
                        default='./results/zone_intrusions',
                        help='Output directory')
    parser.add_argument('--zones', type=str, nargs='+',
                        default=['20,40,80,90'],
                        help='Zone(s) as "x1,y1,x2,y2" in %% of frame. '
                             'Example: --zones "20,30,80,90" "10,10,40,40"')
    parser.add_argument('--interactive', action='store_true', default=False,
                        help='Draw zones interactively on first frame')
    parser.add_argument('--conf', type=float, default=0.30,
                        help='Detection confidence threshold')
    parser.add_argument('--max-frames', type=int, default=0,
                        help='Max frames to process (0 = all)')
    parser.add_argument('--show', action='store_true', default=False,
                        help='Show live window')
    parser.add_argument('--alert-classes', type=str, nargs='*', default=None,
                        help='Only alert for these classes (default: all)')
    return parser.parse_args()


def main():
    args = parse_args()

    video_path = Path(args.video)
    if not video_path.exists():
        raise FileNotFoundError(f'Video not found: {video_path}')

    model_path = resolve_model_path(args.model)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print('=' * 70)
    print('RESTRICTED ZONE INTRUSION ALERT SYSTEM')
    print('=' * 70)
    print(f'Model      : {model_path}')
    print(f'Video      : {video_path}')
    print(f'Confidence : {args.conf}')
    print(f'Output dir : {output_dir}')

    model = YOLO(str(model_path))
    class_names = model.names if hasattr(model, 'names') else {}

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f'Cannot open video: {video_path}')

    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # --- Define zones ---
    zones = []
    if args.interactive:
        ret, first_frame = cap.read()
        if not ret:
            raise RuntimeError('Cannot read first frame')
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

        drawer = InteractiveZoneDrawer()
        drawn = drawer.draw_zones(first_frame)

        for i, (start, end) in enumerate(drawn):
            x1_pct = min(start[0], end[0]) / frame_w * 100
            y1_pct = min(start[1], end[1]) / frame_h * 100
            x2_pct = max(start[0], end[0]) / frame_w * 100
            y2_pct = max(start[1], end[1]) / frame_h * 100
            zones.append(RestrictedZone(i, x1_pct, y1_pct, x2_pct, y2_pct))
    else:
        for i, zone_str in enumerate(args.zones):
            x1, y1, x2, y2 = parse_zone_string(zone_str)
            zones.append(RestrictedZone(i, x1, y1, x2, y2))

    if not zones:
        print('[!] No zones defined. Using default center zone.')
        zones.append(RestrictedZone(0, 20, 40, 80, 90))

    print(f'Zones      : {len(zones)}')
    for z in zones:
        print(f'  {z.label}: ({z.x1_pct:.0f}%, {z.y1_pct:.0f}%) → '
              f'({z.x2_pct:.0f}%, {z.y2_pct:.0f}%)')
    print('=' * 70)

    # --- Output video writer ---
    out_video_path = str(output_dir / f'intrusions_{video_path.stem}.mp4')
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(out_video_path, fourcc, fps, (frame_w, frame_h))

    alert_log = []
    csv_path = str(output_dir / 'alert_log.csv')
    zone_intrusion_counts = defaultdict(int)

    frame_idx = 0
    start_time = time.time()

    print(f'\nMonitoring {total_frames} frames...\n')

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if args.max_frames > 0 and frame_idx >= args.max_frames:
            break

        # Detect
        results = model.predict(frame, conf=args.conf, verbose=False)

        # Draw restricted zones
        overlay = frame.copy()
        for zone in zones:
            zx1, zy1, zx2, zy2 = zone.get_pixel_coords(frame_w, frame_h)
            cv2.rectangle(overlay, (zx1, zy1), (zx2, zy2), (0, 0, 200), -1)
        frame = cv2.addWeighted(overlay, 0.15, frame, 0.85, 0)

        for zone in zones:
            zx1, zy1, zx2, zy2 = zone.get_pixel_coords(frame_w, frame_h)
            cv2.rectangle(frame, (zx1, zy1), (zx2, zy2), (0, 0, 255), 2)
            cv2.putText(frame, f'RESTRICTED: {zone.label}',
                        (zx1 + 5, zy1 + 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

        # Check detections against zones
        intrusion_this_frame = False
        for r in results:
            for box in r.boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                cls_name = class_names.get(cls_id, f'class_{cls_id}')

                # Filter by alert classes if specified
                if args.alert_classes and cls_name not in args.alert_classes:
                    cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)),
                                  (200, 200, 200), 1)
                    continue

                cx = (x1 + x2) / 2
                cy = (y1 + y2) / 2

                in_zone = False
                triggered_zone = None
                for zone in zones:
                    if zone.contains_point(cx, cy, frame_w, frame_h):
                        in_zone = True
                        triggered_zone = zone
                        break

                if in_zone:
                    # INTRUSION
                    intrusion_this_frame = True
                    color = (0, 0, 255)
                    zone_intrusion_counts[triggered_zone.label] += 1

                    alert_log.append({
                        'frame': frame_idx,
                        'time_sec': round(frame_idx / fps, 2),
                        'class': cls_name,
                        'confidence': round(conf, 3),
                        'zone': triggered_zone.label,
                        'cx': int(cx),
                        'cy': int(cy),
                    })

                    label = f'[!] {cls_name} IN {triggered_zone.label}'

                    # Flash effect on intrusion frame
                    zx1, zy1, zx2, zy2 = triggered_zone.get_pixel_coords(
                        frame_w, frame_h)
                    if frame_idx % 4 < 2:  # Blink effect
                        flash_overlay = frame.copy()
                        cv2.rectangle(flash_overlay, (zx1, zy1), (zx2, zy2),
                                      (0, 0, 255), -1)
                        frame = cv2.addWeighted(flash_overlay, 0.25, frame, 0.75, 0)
                else:
                    color = (0, 255, 0)
                    label = f'{cls_name} {conf:.0%}'

                # Draw bounding box
                cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)),
                              color, 2)
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX,
                                               0.5, 1)
                cv2.rectangle(frame, (int(x1), int(y1) - th - 8),
                              (int(x1) + tw, int(y1)), color, -1)
                cv2.putText(frame, label, (int(x1), int(y1) - 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        # HUD
        status_color = (0, 0, 255) if intrusion_this_frame else (0, 200, 0)
        status_text = 'INTRUSION DETECTED!' if intrusion_this_frame else 'CLEAR'
        cv2.putText(frame, f'Frame: {frame_idx}/{total_frames}', (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, f'Status: {status_text}', (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)
        cv2.putText(frame, f'Total Alerts: {len(alert_log)}', (10, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        writer.write(frame)

        if args.show:
            cv2.imshow('Zone Intrusion Monitor', frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        frame_idx += 1
        if frame_idx % 100 == 0:
            elapsed = time.time() - start_time
            actual_fps = frame_idx / elapsed if elapsed > 0 else 0
            print(f'  Frame {frame_idx}/{total_frames} | '
                  f'Alerts: {len(alert_log)} | '
                  f'{actual_fps:.1f} FPS')

    cap.release()
    writer.release()
    if args.show:
        cv2.destroyAllWindows()

    # Save CSV
    if alert_log:
        with open(csv_path, 'w', newline='', encoding='utf-8') as f:
            fieldnames = ['frame', 'time_sec', 'class', 'confidence',
                          'zone', 'cx', 'cy']
            csv_writer = csv.DictWriter(f, fieldnames=fieldnames)
            csv_writer.writeheader()
            csv_writer.writerows(alert_log)

    elapsed = time.time() - start_time

    print('\n' + '=' * 70)
    print('INTRUSION ALERT SUMMARY')
    print('=' * 70)
    print(f'Frames processed  : {frame_idx}')
    print(f'Processing time   : {elapsed:.1f} sec')
    print(f'Total alerts      : {len(alert_log)}')

    if zone_intrusion_counts:
        print('\nAlerts per zone:')
        for zone_label, count in sorted(zone_intrusion_counts.items()):
            print(f'  {zone_label:20s} : {count}')

    if alert_log:
        class_counts = defaultdict(int)
        for a in alert_log:
            class_counts[a['class']] += 1
        print('\nAlerts per class:')
        for cls, count in sorted(class_counts.items(), key=lambda x: x[1],
                                 reverse=True):
            print(f'  {cls:20s} : {count}')

    print(f'\nOutput video : {out_video_path}')
    print(f'Alert log    : {csv_path}')
    print('=' * 70 + '\n')


if __name__ == '__main__':
    main()
