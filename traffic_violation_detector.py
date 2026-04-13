"""
Smart Traffic Violation Detection System
=========================================
Extends YOLOv8 video pipeline with centroid-based object tracking and
rule-based violation detection (stop-line crossing, wrong-way driving,
speed estimation).

Usage:
    python traffic_violation_detector.py --video ./Dataset/Sample_Video_HighQuality.mp4
    python traffic_violation_detector.py --video input.mp4 --stop-line 60 --direction down
"""

import argparse
import csv
import os
import time
from collections import defaultdict, deque
from pathlib import Path

import cv2
import numpy as np

from ultralytics import YOLO


# =============================================================================
# Centroid Tracker (no external dependency)
# =============================================================================

class CentroidTracker:
    """Simple centroid-based multi-object tracker."""

    def __init__(self, max_disappeared=30, max_distance=80):
        self.next_id = 0
        self.objects = {}          # id -> centroid (cx, cy)
        self.bboxes = {}           # id -> (x1, y1, x2, y2)
        self.disappeared = {}      # id -> count of consecutive missing frames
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
        """
        Update tracker with current frame detections.
        detections: list of (x1, y1, x2, y2, class_id, conf)
        Returns dict of {track_id: (x1, y1, x2, y2, class_id, conf)}
        """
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

        # Compute distance matrix
        D = np.zeros((len(obj_centroids), len(input_centroids)))
        for i, (ox, oy) in enumerate(obj_centroids):
            for j, (ix, iy) in enumerate(input_centroids):
                D[i, j] = np.sqrt((ox - ix) ** 2 + (oy - iy) ** 2)

        # Greedy matching (rows = existing, cols = new detections)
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

        # Handle unmatched existing objects
        for row in range(len(obj_centroids)):
            if row not in used_rows:
                obj_id = obj_ids[row]
                self.disappeared[obj_id] += 1
                if self.disappeared[obj_id] > self.max_disappeared:
                    self.deregister(obj_id)

        # Register new unmatched detections
        for col in range(len(input_centroids)):
            if col not in used_cols:
                tid = self.register(input_centroids[col], input_bboxes[col])
                x1, y1, x2, y2 = input_bboxes[col]
                cls_id, conf = input_meta[col]
                result[tid] = (x1, y1, x2, y2, cls_id, conf)

        return result


# =============================================================================
# Violation Detector
# =============================================================================

class ViolationDetector:
    """Rule-based traffic violation detection engine."""

    def __init__(self, stop_line_pct=60, expected_direction='down',
                 speed_threshold=50, history_len=15):
        """
        Args:
            stop_line_pct: Stop-line position as % of frame height (0=top, 100=bottom)
            expected_direction: Expected traffic flow direction ('up' or 'down')
            speed_threshold: Pixel displacement per frame to flag as speeding
            history_len: Number of frames to keep centroid history for each track
        """
        self.stop_line_pct = stop_line_pct
        self.expected_direction = expected_direction
        self.speed_threshold = speed_threshold
        self.history_len = history_len

        self.track_history = defaultdict(lambda: deque(maxlen=history_len))
        self.stop_line_crossed = set()  # Track IDs that already crossed

    def get_stop_line_y(self, frame_h):
        return int(frame_h * self.stop_line_pct / 100)

    def update(self, track_id, centroid, frame_h):
        """
        Update history and check violations for a tracked object.
        Returns list of violation strings (may be empty).
        """
        self.track_history[track_id].append(centroid)
        violations = []

        history = self.track_history[track_id]
        if len(history) < 3:
            return violations

        # --- Stop-Line Violation ---
        stop_y = self.get_stop_line_y(frame_h)
        prev_cy = history[-2][1]
        curr_cy = history[-1][1]

        if track_id not in self.stop_line_crossed:
            if self.expected_direction == 'down':
                if prev_cy < stop_y <= curr_cy:
                    violations.append('STOP_LINE_CROSSED')
                    self.stop_line_crossed.add(track_id)
            else:
                if prev_cy > stop_y >= curr_cy:
                    violations.append('STOP_LINE_CROSSED')
                    self.stop_line_crossed.add(track_id)

        # --- Wrong-Way Detection ---
        if len(history) >= 5:
            dy = history[-1][1] - history[-5][1]
            if self.expected_direction == 'down' and dy < -20:
                violations.append('WRONG_WAY')
            elif self.expected_direction == 'up' and dy > 20:
                violations.append('WRONG_WAY')

        # --- Speed Estimation ---
        if len(history) >= 2:
            dx = history[-1][0] - history[-2][0]
            dy = history[-1][1] - history[-2][1]
            speed = np.sqrt(dx ** 2 + dy ** 2)
            if speed > self.speed_threshold:
                violations.append(f'SPEEDING({speed:.0f}px/f)')

        return violations


# =============================================================================
# Main Pipeline
# =============================================================================

def resolve_model_path(model_path):
    candidate = Path(model_path)
    if candidate.exists():
        return candidate
    runs = sorted(Path('./models').glob('**/weights/best.pt'),
                  key=lambda p: p.stat().st_mtime)
    if runs:
        return runs[-1]
    # Fall back to base yolov8n
    base = Path('yolov8n.pt')
    if base.exists():
        return base
    raise FileNotFoundError(
        'No model found. Train first with train_yolo.py or pass --model.'
    )


def parse_args():
    parser = argparse.ArgumentParser(
        description='Smart Traffic Violation Detection System'
    )
    parser.add_argument('--model', type=str,
                        default='./models/vehicles_yolo/weights/best.pt',
                        help='Path to YOLO model')
    parser.add_argument('--video', type=str,
                        default='./Dataset/Sample_Video_HighQuality.mp4',
                        help='Input video path')
    parser.add_argument('--output-dir', type=str, default='./results/traffic_violations',
                        help='Output directory')
    parser.add_argument('--conf', type=float, default=0.30,
                        help='Detection confidence threshold')
    parser.add_argument('--stop-line', type=float, default=60,
                        help='Stop-line position as %% of frame height (0=top, 100=bottom)')
    parser.add_argument('--direction', type=str, default='down',
                        choices=['up', 'down'],
                        help='Expected traffic flow direction')
    parser.add_argument('--speed-threshold', type=float, default=50,
                        help='Speed threshold (px/frame) to flag as speeding')
    parser.add_argument('--max-frames', type=int, default=0,
                        help='Max frames to process (0 for all)')
    parser.add_argument('--show', action='store_true', default=False,
                        help='Show live window')
    return parser.parse_args()


def main():
    args = parse_args()

    video_path = Path(args.video)
    if not video_path.exists():
        raise FileNotFoundError(f'Video not found: {video_path}')

    model_path = resolve_model_path(args.model)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    crops_dir = output_dir / 'violation_crops'
    crops_dir.mkdir(exist_ok=True)

    print('=' * 70)
    print('SMART TRAFFIC VIOLATION DETECTION SYSTEM')
    print('=' * 70)
    print(f'Model        : {model_path}')
    print(f'Video        : {video_path}')
    print(f'Stop-line    : {args.stop_line}% of frame height')
    print(f'Direction    : {args.direction}')
    print(f'Speed thresh : {args.speed_threshold} px/frame')
    print(f'Confidence   : {args.conf}')
    print(f'Output dir   : {output_dir}')
    print('=' * 70)

    model = YOLO(str(model_path))
    tracker = CentroidTracker(max_disappeared=30, max_distance=80)
    violation_engine = ViolationDetector(
        stop_line_pct=args.stop_line,
        expected_direction=args.direction,
        speed_threshold=args.speed_threshold,
    )

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f'Cannot open video: {video_path}')

    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    out_video_path = str(output_dir / f'violations_{video_path.stem}.mp4')
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(out_video_path, fourcc, fps, (w, h))

    # Violation log
    violation_log = []
    csv_path = str(output_dir / 'violation_report.csv')

    frame_idx = 0
    start_time = time.time()

    print(f'\nProcessing {total_frames} frames at {fps:.1f} FPS...\n')

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if args.max_frames > 0 and frame_idx >= args.max_frames:
            break

        # --- Detect ---
        results = model.predict(frame, conf=args.conf, verbose=False)
        detections = []
        for r in results:
            for box in r.boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                detections.append((x1, y1, x2, y2, cls_id, conf))

        # --- Track ---
        tracked = tracker.update(detections)

        # Get class names from model
        class_names = model.names if hasattr(model, 'names') else {}

        # --- Draw stop-line ---
        stop_y = violation_engine.get_stop_line_y(h)
        cv2.line(frame, (0, stop_y), (w, stop_y), (0, 0, 255), 2)
        cv2.putText(frame, 'STOP LINE', (10, stop_y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        # --- Check each tracked object ---
        for tid, (x1, y1, x2, y2, cls_id, conf) in tracked.items():
            cx = (x1 + x2) / 2
            cy = (y1 + y2) / 2

            violations = violation_engine.update(tid, (cx, cy), h)
            class_name = class_names.get(cls_id, f'class_{cls_id}')

            # Draw tracking trail
            history = violation_engine.track_history[tid]
            if len(history) >= 2:
                pts = np.array(list(history), dtype=np.int32)
                cv2.polylines(frame, [pts], False, (255, 200, 0), 2)

            if violations:
                # VIOLATION — red box
                color = (0, 0, 255)
                for v in violations:
                    violation_log.append({
                        'frame': frame_idx,
                        'time_sec': round(frame_idx / fps, 2),
                        'track_id': tid,
                        'class': class_name,
                        'confidence': round(conf, 3),
                        'violation': v,
                        'cx': int(cx),
                        'cy': int(cy),
                    })

                # Save crop of violating vehicle
                crop_x1 = max(0, int(x1))
                crop_y1 = max(0, int(y1))
                crop_x2 = min(w, int(x2))
                crop_y2 = min(h, int(y2))
                crop = frame[crop_y1:crop_y2, crop_x1:crop_x2]
                if crop.size > 0:
                    crop_name = f'violation_f{frame_idx}_t{tid}.jpg'
                    cv2.imwrite(str(crops_dir / crop_name), crop)

                viol_text = ' | '.join(violations)
                label = f'[!] ID:{tid} {class_name} {viol_text}'
            else:
                color = (0, 255, 0)
                label = f'ID:{tid} {class_name} {conf:.0%}'

            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)

            # Label background
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(frame, (int(x1), int(y1) - th - 8),
                          (int(x1) + tw, int(y1)), color, -1)
            cv2.putText(frame, label, (int(x1), int(y1) - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        # --- HUD overlay ---
        cv2.putText(frame, f'Frame: {frame_idx}/{total_frames}', (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, f'Tracked: {len(tracked)}', (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, f'Violations: {len(violation_log)}', (10, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        writer.write(frame)

        if args.show:
            cv2.imshow('Traffic Violation Detector', frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        frame_idx += 1
        if frame_idx % 100 == 0:
            elapsed = time.time() - start_time
            fps_actual = frame_idx / elapsed if elapsed > 0 else 0
            print(f'  Frame {frame_idx}/{total_frames} | '
                  f'Violations: {len(violation_log)} | '
                  f'{fps_actual:.1f} FPS')

    cap.release()
    writer.release()
    if args.show:
        cv2.destroyAllWindows()

    # --- Save CSV report ---
    if violation_log:
        with open(csv_path, 'w', newline='', encoding='utf-8') as f:
            fieldnames = ['frame', 'time_sec', 'track_id', 'class',
                          'confidence', 'violation', 'cx', 'cy']
            csv_writer = csv.DictWriter(f, fieldnames=fieldnames)
            csv_writer.writeheader()
            csv_writer.writerows(violation_log)

    elapsed = time.time() - start_time

    print('\n' + '=' * 70)
    print('RESULTS SUMMARY')
    print('=' * 70)
    print(f'Total frames processed : {frame_idx}')
    print(f'Total time             : {elapsed:.1f} sec')
    print(f'Processing speed       : {frame_idx / elapsed:.1f} FPS')
    print(f'Total violations found : {len(violation_log)}')

    if violation_log:
        violation_types = defaultdict(int)
        for v in violation_log:
            violation_types[v['violation']] += 1
        print('\nViolation breakdown:')
        for vtype, count in sorted(violation_types.items()):
            print(f'  {vtype:25s} : {count}')

    print(f'\nOutput video : {out_video_path}')
    print(f'CSV report   : {csv_path}')
    print(f'Crop images  : {crops_dir}/')
    print('=' * 70 + '\n')


if __name__ == '__main__':
    main()
