# Object Detection Using Vision Transformer and YOLOv8

## Overview

This project implements two distinct approaches to object detection:
1. **Vision Transformer (ViT) Detector** — Custom-built detector using a pre-trained ViT backbone on Pascal VOC 2012
2. **YOLOv8 Fine-Tuning** — Fine-tuned YOLOv8n on a custom vehicle detection dataset with video inference

Additionally, the project includes **5 real-world application modules** that extend the core detection capabilities into practical, deployable systems.

---

## Project Structure

```
FDL Mini Project/
├── model.py                        # ViT detection model architecture
├── dataset.py                      # Pascal VOC dataset loader
├── train.py                        # ViT training script
├── inference.py                    # ViT inference/testing script
├── run_pipeline.py                 # Complete ViT pipeline
├── train_yolo.py                   # YOLOv8 training script
├── infer_video_yolo.py             # YOLOv8 video inference
├── run_yolo_pipeline.py            # Complete YOLO pipeline
│
├── traffic_violation_detector.py   # 🚦 Feature 1: Traffic Violation Detection
├── object_counter_analytics.py     # 📊 Feature 2: Object Counting & Analytics
├── zone_intrusion_alert.py         # 🔒 Feature 3: Zone Intrusion Alert System
├── auto_annotator.py               # 🏷️ Feature 4: Auto Annotation Tool
├── shelf_monitor.py                # 🏪 Feature 5: Shelf Monitor
│
├── generate_report.py              # Report generator
├── requirements.txt                # Python dependencies
├── yolov8n.pt                      # Pre-trained YOLOv8 weights
├── Dataset/                        # Training datasets
├── models/                         # Saved model checkpoints
├── results/                        # Detection results
└── sample input/                   # Sample test data
```

---

## Quick Start

### Install Dependencies
```bash
pip install -r requirements.txt
```

### Run Core Pipelines

**ViT Pipeline (train + test):**
```bash
python run_pipeline.py
```

**YOLO Pipeline (train + video inference):**
```bash
python run_yolo_pipeline.py
```

---

## 🚦 Feature 1: Smart Traffic Violation Detection

Extends the YOLOv8 video pipeline with **centroid-based object tracking** and **rule-based violation detection**. Detects stop-line crossings, wrong-way driving, and speeding.

### How It Works
```
Video Input → YOLOv8 Detection → Centroid Tracker → Rule Engine → Violation Logger
```

**Capabilities:**
- **Stop-line violation**: Detects vehicles crossing a configurable virtual stop-line
- **Wrong-way detection**: Tracks vehicle direction and flags movement against expected flow
- **Speed estimation**: Estimates relative speed from pixel displacement between frames
- **Violation logging**: Saves CSV report, cropped images of violating vehicles, and annotated video

### Usage
```bash
# Default (uses trained YOLO model on sample video)
python traffic_violation_detector.py

# Custom settings
python traffic_violation_detector.py \
    --video ./Dataset/Sample_Video_HighQuality.mp4 \
    --stop-line 60 \
    --direction down \
    --speed-threshold 50 \
    --conf 0.30

# With live display
python traffic_violation_detector.py --video input.mp4 --show
```

### Options
| Argument | Default | Description |
|----------|---------|-------------|
| `--model` | `./models/vehicles_yolo/weights/best.pt` | YOLO model path |
| `--video` | `./Dataset/Sample_Video_HighQuality.mp4` | Input video |
| `--stop-line` | `60` | Stop-line position (% of frame height) |
| `--direction` | `down` | Expected traffic direction (`up`/`down`) |
| `--speed-threshold` | `50` | Speed threshold (px/frame) |
| `--conf` | `0.30` | Detection confidence |
| `--show` | `False` | Show live window |

### Output
```
results/traffic_violations/
├── violations_<video_name>.mp4    # Annotated video
├── violation_report.csv           # Detailed violation log
└── violation_crops/               # Cropped images of violations
```

### Real-World Applications
- Municipal traffic monitoring and Smart City projects
- Highway toll plaza violation logging
- Dashcam footage analysis for insurance companies

---

## 📊 Feature 2: Object Counting & Analytics Dashboard

Processes video frame-by-frame, counts detected objects per class, and generates a comprehensive **analytics dashboard** with charts, heatmaps, and an HTML report.

### How It Works
```
Video Input → YOLOv8 Detection → Per-Frame Counting → Chart Generation → HTML Report
```

**Generates:**
- Line chart of object count over time
- Stacked area chart of per-class counts
- Horizontal bar chart of class distribution
- Spatial density heatmap
- CSV data export
- Interactive HTML report with dark theme

### Usage
```bash
# Default
python object_counter_analytics.py

# Custom settings
python object_counter_analytics.py \
    --video ./Dataset/Sample_Video_HighQuality.mp4 \
    --conf 0.3 \
    --sample-every 2

# Process only first 500 frames
python object_counter_analytics.py --video input.mp4 --max-frames 500
```

### Options
| Argument | Default | Description |
|----------|---------|-------------|
| `--model` | `./models/vehicles_yolo/weights/best.pt` | YOLO model path |
| `--video` | `./Dataset/Sample_Video_HighQuality.mp4` | Input video |
| `--conf` | `0.30` | Detection confidence |
| `--max-frames` | `0` (all) | Max frames to process |
| `--sample-every` | `1` | Process every Nth frame |

### Output
```
results/analytics/
├── count_over_time.png          # Line chart
├── per_class_over_time.png      # Stacked area chart
├── class_distribution.png       # Bar chart
├── density_heatmap.png          # Spatial heatmap
├── frame_counts.csv             # Raw data
├── summary.json                 # Summary statistics
└── analytics_report.html        # Full HTML dashboard
```

### Real-World Applications
- Crowd management and footfall counting
- Retail store traffic analysis
- Wildlife population monitoring

---

## 🔒 Feature 3: Restricted Zone Intrusion Alert System

Define **forbidden rectangular zones** on a video feed and monitor for intrusions. When a detected object enters a restricted zone, an alert is logged.

### How It Works
```
Video Input → YOLOv8 Detection → Point-in-Zone Check → Alert Logger → Annotated Output
```

**Capabilities:**
- **CLI zone definition**: Specify zones as percentage coordinates
- **Interactive mode**: Draw zones on the first frame with mouse clicks
- **Real-time intrusion detection**: Checks if object center falls inside restricted zones
- **Alert logging**: Timestamps, object class, confidence, zone ID → CSV
- **Visual output**: Zones drawn in red, intrusion events highlighted with flashing overlay

### Usage
```bash
# Single zone (x1%, y1%, x2%, y2%)
python zone_intrusion_alert.py --video input.mp4 --zones "20,30,80,90"

# Multiple zones
python zone_intrusion_alert.py --video input.mp4 --zones "10,20,50,50" "60,20,90,80"

# Interactive mode (draw zones with mouse)
python zone_intrusion_alert.py --video input.mp4 --interactive

# Only alert for specific classes
python zone_intrusion_alert.py --video input.mp4 --alert-classes car truck bus

# With live display
python zone_intrusion_alert.py --video input.mp4 --show
```

### Options
| Argument | Default | Description |
|----------|---------|-------------|
| `--model` | `./models/vehicles_yolo/weights/best.pt` | YOLO model path |
| `--video` | `./Dataset/Sample_Video_HighQuality.mp4` | Input video |
| `--zones` | `"20,40,80,90"` | Zone(s) as x1,y1,x2,y2 in % |
| `--interactive` | `False` | Draw zones interactively |
| `--conf` | `0.30` | Detection confidence |
| `--alert-classes` | All | Only alert for these classes |
| `--show` | `False` | Show live window |

### Output
```
results/zone_intrusions/
├── intrusions_<video_name>.mp4   # Annotated video
└── alert_log.csv                 # Alert log with timestamps
```

### Real-World Applications
- Factory safety (keep humans away from machinery)
- Server room and restricted area security
- Construction site monitoring

---

## 🏷️ Feature 4: Automatic Image Annotation Tool

Uses trained models (ViT or YOLOv8) to **automatically generate annotations** for unlabeled images in multiple standard formats.

### How It Works
```
Unlabeled Images → Model Detection → Format Conversion → Annotation Files
```

**Supported Output Formats:**
| Format | File Type | Compatible With |
|--------|-----------|----------------|
| `voc_xml` | `.xml` | LabelImg, Pascal VOC tools |
| `yolo_txt` | `.txt` + `classes.txt` | Ultralytics, YOLO ecosystem |
| `json` | `.json` | Custom tools, web APIs |
| `all` | All above | Everything |

### Usage
```bash
# Annotate with YOLOv8 (all formats)
python auto_annotator.py --image-dir ./unlabeled_images --model yolo

# Annotate with ViT detector
python auto_annotator.py --image-dir ./unlabeled_images --model vit

# Specific format only
python auto_annotator.py --image-dir ./images --model yolo --format yolo_txt

# Custom confidence threshold
python auto_annotator.py --image-dir ./images --model yolo --conf 0.5
```

### Options
| Argument | Default | Description |
|----------|---------|-------------|
| `--image-dir` | `./sample input` | Directory of images to annotate |
| `--model` | `yolo` | Model to use: `yolo` or `vit` |
| `--model-path` | Auto-detect | Path to model weights |
| `--format` | `all` | Output format: `voc_xml`, `yolo_txt`, `json`, `all` |
| `--conf` | `0.25` | Detection confidence threshold |
| `--save-visualizations` | `True` | Save annotated images |

### Output
```
results/annotations/
├── voc_xml/                      # Pascal VOC XML files
│   ├── image1.xml
│   └── image2.xml
├── yolo_txt/                     # YOLO format files
│   ├── image1.txt
│   ├── image2.txt
│   └── classes.txt               # Class names mapping
├── json/                         # JSON annotation files
│   ├── image1.json
│   └── image2.json
└── visualizations/               # Annotated preview images
    ├── image1_annotated.jpg
    └── image2_annotated.jpg
```

### Real-World Applications
- Accelerating dataset labeling (reduce manual work by 80%+)
- Semi-supervised learning pipelines
- Quality control of existing annotations

---

## 🏪 Feature 5: Retail Shelf Monitor (Empty Space Detection)

Detects products on shelves, analyzes **grid-based occupancy**, identifies empty spaces, and generates visual heatmaps with occupancy reports.

### How It Works
```
Shelf Image → Object Detection → Grid Overlay → Occupancy Analysis → Visual Report
```

**Capabilities:**
- **Grid-based analysis**: Divides image into configurable grid cells
- **Occupancy scoring**: Reports percentage of shelf space occupied vs empty
- **Gap detection**: Identifies largest contiguous empty regions using flood-fill
- **Color-coded overlay**: Green = occupied, Red = empty
- **Occupancy bar**: Visual progress bar in the HUD

### Usage
```bash
# Analyze a single shelf image
python shelf_monitor.py --image shelf_photo.jpg

# Analyze a directory of shelf images
python shelf_monitor.py --image-dir ./shelf_images

# Custom grid size
python shelf_monitor.py --image shelf.jpg --grid-rows 5 --grid-cols 8

# Use all COCO classes (not just shelf-relevant)
python shelf_monitor.py --image shelf.jpg --all-classes

# Default: analyzes images in ./sample input/
python shelf_monitor.py
```

### Options
| Argument | Default | Description |
|----------|---------|-------------|
| `--image` | — | Single image to analyze |
| `--image-dir` | — | Directory of shelf images |
| `--model` | `yolov8n.pt` | YOLO model path |
| `--grid-rows` | `4` | Grid rows |
| `--grid-cols` | `6` | Grid columns |
| `--conf` | `0.25` | Detection confidence |
| `--all-classes` | `False` | Use all COCO classes |

### Output
```
results/shelf_monitor/
├── <image>_analyzed.jpg          # Annotated image with grid overlay
├── <image>_report.json           # Per-image occupancy report
└── shelf_summary.json            # Combined summary (for batch mode)
```

### Real-World Applications
- Retail shelf compliance checking (Walmart, Amazon Go)
- Warehouse inventory monitoring
- Vending machine stock level detection

---

## Model Details

### Vision Transformer Detector
| Property | Value |
|----------|-------|
| Architecture | ViT-Base (86M params) |
| Input size | 224 × 224 |
| Classes | 20 Pascal VOC classes |
| Max objects/image | 10 |
| Pre-training | ImageNet |

### YOLOv8n
| Property | Value |
|----------|-------|
| Architecture | CSPDarknet53 (3.2M params) |
| Input size | 640 × 640 |
| Pre-training | COCO |
| Inference | Real-time capable |

---

## Training

**ViT Detector:**
```bash
python train.py --voc-root ./Dataset/VOC2012_train_val --num-epochs 15 --batch-size 16
```

**YOLOv8:**
```bash
python train_yolo.py --epochs 30 --batch 8 --imgsz 640
```

---

## Device Support

All scripts auto-detect GPU/CPU:
```bash
python -c "import torch; print(torch.cuda.is_available())"
```

---

## 20 Pascal VOC Classes
```
aeroplane, bicycle, bird, boat, bottle, bus, car, cat, chair, cow,
diningtable, dog, horse, motorbike, person, pottedplant, sheep,
sofa, train, tvmonitor
```
