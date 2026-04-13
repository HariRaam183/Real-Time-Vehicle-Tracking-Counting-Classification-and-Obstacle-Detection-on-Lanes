"""
Inference script - Test model on sample images
"""

import os
import torch
import cv2
import numpy as np
from pathlib import Path
import argparse

from model import VisionTransformerDetector
from torchvision import transforms


class ObjectDetector:
    """Object detection inference wrapper"""
    
    CLASS_NAMES = [
        'aeroplane', 'bicycle', 'bird', 'boat', 'bottle',
        'bus', 'car', 'cat', 'chair', 'cow',
        'diningtable', 'dog', 'horse', 'motorbike', 'person',
        'pottedplant', 'sheep', 'sofa', 'train', 'tvmonitor'
    ]

    @staticmethod
    def resolve_model_path(model_path):
        """Resolve a usable checkpoint path from user input or known defaults."""
        candidate_paths = []

        if model_path:
            candidate_paths.append(Path(model_path))

        # Common fallback checkpoints in priority order.
        candidate_paths.extend([
            Path('./models/best_model.pth'),
            Path('./models/final_model.pth'),
        ])

        for candidate in candidate_paths:
            if candidate.exists():
                return str(candidate)

        # Fall back to most recent checkpoint_epoch_*.pth if available.
        ckpt_files = sorted(Path('./models').glob('checkpoint_epoch_*.pth'))
        if ckpt_files:
            return str(ckpt_files[-1])

        return None
    
    def __init__(self, model_path, device='cpu'):
        self.device = torch.device(device)
        resolved_model_path = self.resolve_model_path(model_path)
        if resolved_model_path is None:
            raise FileNotFoundError(
                "No trained checkpoint found. Expected one of: "
                "./models/best_model.pth, ./models/final_model.pth, "
                "or ./models/checkpoint_epoch_*.pth"
            )
        
        # Load model with updated architecture
        self.model = VisionTransformerDetector(
            num_classes=20,
            num_boxes=10,
            hidden_dim=512,  # Updated to match new model
            model_name='google/vit-base-patch16-224'
        )

        print(f"[*] Loading model from: {resolved_model_path}")
        checkpoint = torch.load(resolved_model_path, map_location=self.device)
        # Handle both old and new checkpoint formats
        if 'model_state_dict' in checkpoint:
            self.model.load_state_dict(checkpoint['model_state_dict'])
        else:
            self.model.load_state_dict(checkpoint)
        
        self.model = self.model.to(self.device)
        self.model.eval()
        
        # Preprocessing
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])
    
    def detect(self, image_path, conf_threshold=0.15, min_objectness=0.25, min_class_conf=0.20):
        """Detect objects in image with improved filtering"""
        
        # Load image
        if isinstance(image_path, str):
            image = cv2.imread(image_path)
            if image is None:
                print(f"[!] Could not load image: {image_path}")
                return []
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        else:
            image = image_path
        
        orig_h, orig_w = image.shape[:2]
        
        # Preprocess
        from PIL import Image
        image_pil = Image.fromarray(image)
        image_tensor = self.transform(image_pil).unsqueeze(0).to(self.device)
        
        # Inference
        with torch.no_grad():
            class_logits, bbox_pred, objectness = self.model(image_tensor)
        
        # Process predictions
        class_probs = torch.softmax(class_logits[0], dim=-1)  # [num_boxes, num_classes]
        bboxes = bbox_pred[0]  # [num_boxes, 4]
        scores = torch.sigmoid(objectness[0])  # [num_boxes]
        
        # Get top class prediction for each box
        class_ids = class_probs.argmax(dim=-1)  # [num_boxes]
        class_confidences = class_probs[torch.arange(len(class_probs)), class_ids]  # [num_boxes]
        
        # Combined score: class confidence * objectness score
        # This ensures we only keep boxes that are confident about BOTH object presence AND class
        combined_scores = class_confidences * scores
        
        # Filter by combined confidence
        detections = []
        for i in range(len(bboxes)):
            if (
                combined_scores[i] > conf_threshold
                and scores[i] > min_objectness
                and class_confidences[i] > min_class_conf
            ):
                class_id = class_ids[i].item()
                class_conf = class_confidences[i].item()
                obj_score = scores[i].item()
                combined_score = combined_scores[i].item()
                
                x1, y1, x2, y2 = bboxes[i].cpu().numpy()
                
                # Denormalize coordinates
                x1, x2 = int(x1 * orig_w), int(x2 * orig_w)
                y1, y2 = int(y1 * orig_h), int(y2 * orig_h)

                # Enforce coordinate ordering and valid image bounds.
                x1, x2 = sorted((x1, x2))
                y1, y2 = sorted((y1, y2))
                x1, x2 = max(0, x1), min(orig_w - 1, x2)
                y1, y2 = max(0, y1), min(orig_h - 1, y2)

                # Skip degenerate boxes.
                if (x2 - x1) < 2 or (y2 - y1) < 2:
                    continue
                
                detections.append({
                    'bbox': [x1, y1, x2, y2],
                    'class_id': class_id,
                    'class_name': self.CLASS_NAMES[class_id],
                    'class_confidence': class_conf,
                    'objectness': obj_score,
                    'combined_confidence': combined_score
                })
        
        # Remove near-duplicates using NMS logic
        detections = self._nms(detections, iou_threshold=0.4)
        
        # Sort by combined confidence (best predictions first)
        detections = sorted(detections, key=lambda x: x['combined_confidence'], reverse=True)
        
        # Keep only top 10 detections
        detections = detections[:10]
        
        return detections, image
    
    def _nms(self, detections, iou_threshold=0.4):
        """Simple Non-Maximum Suppression to remove overlapping boxes"""
        if not detections:
            return detections
        
        # Sort by combined confidence descending
        sorted_dets = sorted(detections, key=lambda x: x['combined_confidence'], reverse=True)
        
        keep = []
        while sorted_dets:
            # Keep the best detection
            best = sorted_dets.pop(0)
            keep.append(best)
            
            # Remove detections that overlap with the kept one
            x1_b, y1_b, x2_b, y2_b = best['bbox']
            area_b = max(0, x2_b - x1_b) * max(0, y2_b - y1_b)
            
            remaining = []
            for det in sorted_dets:
                x1_d, y1_d, x2_d, y2_d = det['bbox']
                
                # Calculate intersection
                x1_i = max(x1_b, x1_d)
                y1_i = max(y1_b, y1_d)
                x2_i = min(x2_b, x2_d)
                y2_i = min(y2_b, y2_d)
                
                if x2_i > x1_i and y2_i > y1_i:
                    inter_area = (x2_i - x1_i) * (y2_i - y1_i)
                    area_d = max(0, x2_d - x1_d) * max(0, y2_d - y1_d)
                    union_area = area_b + area_d - inter_area
                    iou = inter_area / union_area if union_area > 0 else 0
                    
                    # Keep only if IoU is below threshold
                    if iou < iou_threshold:
                        remaining.append(det)
                else:
                    remaining.append(det)
            
            sorted_dets = remaining
        
        return keep
    
    def visualize(self, image, detections, save_path=None):
        """Visualize detections on image with confidence scores"""
        
        image_vis = image.copy()
        h, w = image_vis.shape[:2]
        
        # Draw detections
        for det in detections:
            x1, y1, x2, y2 = det['bbox']
            class_name = det['class_name']
            combined_conf = det['combined_confidence']
            class_conf = det['class_confidence']
            obj_score = det['objectness']
            
            # Ensure valid coordinates
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            
            if x2 <= x1 or y2 <= y1:
                continue
            
            # Color based on confidence (green = high, yellow = medium, red = low)
            if combined_conf > 0.7:
                color = (0, 255, 0)  # Green
            elif combined_conf > 0.4:
                color = (0, 255, 255)  # Yellow
            else:
                color = (0, 0, 255)  # Red
            
            # Draw box
            cv2.rectangle(image_vis, (x1, y1), (x2, y2), color, 2)
            
            # Draw label with both scores
            label = f'{class_name}: {combined_conf:.1%}'
            label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(image_vis,
                         (x1, y1 - label_size[1] - 10),
                         (x1 + label_size[0], y1),
                         color, -1)
            cv2.putText(image_vis, label, (x1, y1 - 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Save if requested
        if save_path:
            os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
            cv2.imwrite(save_path, cv2.cvtColor(image_vis, cv2.COLOR_RGB2BGR))
            print(f"[✓] Saved: {save_path}")
        
        return image_vis


def main():
    parser = argparse.ArgumentParser(description='Test object detection on images')
    parser.add_argument('--model', type=str, default='./models/best_model.pth',
                       help='Path to model checkpoint')
    parser.add_argument('--image-dir', type=str, default='./Sample test',
                       help='Directory with test images')
    parser.add_argument('--output-dir', type=str, default='./results',
                       help='Directory to save results')
    parser.add_argument('--conf-threshold', type=float, default=0.15,
                       help='Confidence threshold (combined class+objectness)')
    parser.add_argument('--min-objectness', type=float, default=0.25,
                       help='Minimum objectness score for a valid detection')
    parser.add_argument('--min-class-conf', type=float, default=0.20,
                       help='Minimum class confidence for a valid detection')
    
    args = parser.parse_args()
    
    print("\n" + "="*70)
    print("Object Detection Inference (Improved)")
    print("="*70 + "\n")
    
    # Setup
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"[*] Device: {device}")
    print(f"[*] Confidence Threshold: {args.conf_threshold}")
    print(f"[*] Min Objectness: {args.min_objectness}")
    print(f"[*] Min Class Confidence: {args.min_class_conf}")
    print(f"[*] Using improved model with:")
    print(f"    - Multi-layer feature fusion")
    print(f"    - Combined confidence scoring (class * objectness)")
    print(f"    - NMS deduplication\n")
    
    # Create detector
    try:
        detector = ObjectDetector(args.model, device=device)
    except FileNotFoundError as e:
        print(f"[!] {e}")
        print("[*] Train first: python train.py --voc-root ./Dataset/VOC2012_train_val")
        return
    
    # Get test images
    if not os.path.exists(args.image_dir):
        print(f"[!] Image directory not found: {args.image_dir}")
        return
    
    image_files = []
    for ext in ['jpg', 'jpeg', 'png', 'webp', 'bmp']:
        image_files.extend(Path(args.image_dir).glob(f'*.{ext}'))
        image_files.extend(Path(args.image_dir).glob(f'*.{ext.upper()}'))
    
    image_files = sorted(set(image_files))
    
    if not image_files:
        print(f"[!] No images found in {args.image_dir}")
        return
    
    print(f"[+] Found {len(image_files)} image(s):\n")
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Process each image
    for image_path in image_files:
        print(f"Processing: {image_path.name}...")
        
        detections, image = detector.detect(
            str(image_path),
            conf_threshold=args.conf_threshold,
            min_objectness=args.min_objectness,
            min_class_conf=args.min_class_conf
        )
        
        # Visualize
        vis_image = detector.visualize(
            image,
            detections,
            os.path.join(args.output_dir, f'detected_{image_path.stem}.jpg')
        )
        
        # Print detections with detailed scores
        print(f"  Objects found: {len(detections)}")
        if detections:
            for i, det in enumerate(detections, 1):
                print(f"    {i}. {det['class_name']:<15} (combined: {det['combined_confidence']:.1%}, class: {det['class_confidence']:.1%}, obj: {det['objectness']:.1%})")
        else:
            print(f"    (No detections above threshold)")
        print()
    
    print("="*70)
    print(f"Results saved to: {args.output_dir}/")
    print("="*70 + "\n")


if __name__ == '__main__':
    main()
