"""
Dataset loader for Pascal VOC format
"""

import os
import xml.etree.ElementTree as ET
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


class VOCDataset(Dataset):
    """Pascal VOC 2012 Dataset Loader"""
    
    CLASS_NAMES = [
        'aeroplane', 'bicycle', 'bird', 'boat', 'bottle',
        'bus', 'car', 'cat', 'chair', 'cow',
        'diningtable', 'dog', 'horse', 'motorbike', 'person',
        'pottedplant', 'sheep', 'sofa', 'train', 'tvmonitor'
    ]
    
    def __init__(self, voc_root, year='2012', image_size=224, augment=False):
        """
        Args:
            voc_root: Path to VOC dataset root
            year: Dataset year (2012, 2007, etc.)
            image_size: Size to resize images to
            augment: Whether to apply data augmentation
        """
        self.voc_root = voc_root
        self.year = year
        self.image_size = image_size
        self.augment = augment
        
        # Find image and annotation directories
        # Handle both direct and nested folder structures
        possible_roots = [
            voc_root,
            os.path.join(voc_root, 'VOC2012'),
            os.path.join(voc_root, 'VOC2012_train_val'),
        ]
        
        actual_root = None
        for root in possible_roots:
            if os.path.exists(os.path.join(root, 'JPEGImages')):
                actual_root = root
                break
        
        if actual_root is None:
            # Try to find VOC2012 folder recursively
            for root, dirs, _ in os.walk(voc_root):
                if 'JPEGImages' in dirs:
                    actual_root = root
                    break
        
        if actual_root:
            self.image_dir = os.path.join(actual_root, 'JPEGImages')
            self.anno_dir = os.path.join(actual_root, 'Annotations')
        else:
            self.image_dir = os.path.join(voc_root, 'JPEGImages')
            self.anno_dir = os.path.join(voc_root, 'Annotations')
        
        # Get list of images
        if os.path.exists(self.image_dir):
            self.image_files = sorted([f for f in os.listdir(self.image_dir) 
                                     if f.endswith(('.jpg', '.jpeg', '.png'))])
        else:
            self.image_files = []
        
        # Transforms
        if augment:
            self.transform = transforms.Compose([
                transforms.ColorJitter(brightness=0.2, contrast=0.2),
                transforms.RandomRotation(10),
            ])
        else:
            self.transform = None
    
    def __len__(self):
        return len(self.image_files)
    
    def __getitem__(self, idx):
        img_name = self.image_files[idx]
        img_path = os.path.join(self.image_dir, img_name)
        anno_name = img_name.rsplit('.', 1)[0] + '.xml'
        anno_path = os.path.join(self.anno_dir, anno_name)
        
        # Load image
        image = cv2.imread(img_path)
        if image is None:
            # Return dummy data if image not found
            image = np.zeros((self.image_size, self.image_size, 3), dtype=np.uint8)
        
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        orig_h, orig_w = image.shape[:2]
        
        # Resize image
        image = cv2.resize(image, (self.image_size, self.image_size))
        
        # Apply augmentation
        if self.transform:
            from PIL import Image
            image_pil = Image.fromarray(image)
            image_pil = self.transform(image_pil)
            image = np.array(image_pil)
        
        # Convert to tensor
        image = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
        
        # Normalize
        image = transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )(image)
        
        # Parse annotations
        bboxes, classes = self._parse_voc_annotation(anno_path, orig_h, orig_w)
        
        # Prepare target tensors
        class_labels = torch.zeros((10, 20), dtype=torch.long)  # 10 boxes, 20 classes
        bbox_labels = torch.zeros((10, 4), dtype=torch.float32)
        objectness_labels = torch.zeros(10, dtype=torch.float32)
        
        # Fill in detections
        num_objs = min(len(bboxes), 10)
        for i in range(num_objs):
            class_labels[i, classes[i]] = 1
            
            # Normalize bbox coordinates
            x1, y1, x2, y2 = bboxes[i]
            x1 = x1 / self.image_size
            y1 = y1 / self.image_size
            x2 = x2 / self.image_size
            y2 = y2 / self.image_size
            
            bbox_labels[i] = torch.tensor([x1, y1, x2, y2])
            objectness_labels[i] = 1.0
        
        return image, (class_labels, bbox_labels, objectness_labels)
    
    def _parse_voc_annotation(self, anno_path, orig_h, orig_w):
        """Parse VOC XML annotation file"""
        bboxes = []
        classes = []
        
        if not os.path.exists(anno_path):
            return bboxes, classes
        
        try:
            tree = ET.parse(anno_path)
            root = tree.getroot()
            
            for obj in root.findall('object'):
                class_name = obj.find('name').text
                if class_name not in self.CLASS_NAMES:
                    continue
                
                class_id = self.CLASS_NAMES.index(class_name)
                
                # Get bbox
                bbox_elem = obj.find('bndbox')
                x1 = float(bbox_elem.find('xmin').text)
                y1 = float(bbox_elem.find('ymin').text)
                x2 = float(bbox_elem.find('xmax').text)
                y2 = float(bbox_elem.find('ymax').text)
                
                # Scale to new size
                x1 = int(x1 * self.image_size / orig_w)
                x2 = int(x2 * self.image_size / orig_w)
                y1 = int(y1 * self.image_size / orig_h)
                y2 = int(y2 * self.image_size / orig_h)
                
                bboxes.append([x1, y1, x2, y2])
                classes.append(class_id)
        
        except Exception as e:
            print(f"Error parsing {anno_path}: {str(e)}")
        
        return bboxes, classes


def get_voc_dataloaders(voc_root, batch_size=16, num_workers=2):
    """Get train and val dataloaders for VOC dataset"""
    
    train_dataset = VOCDataset(
        voc_root=voc_root,
        image_size=224,
        augment=True
    )
    
    val_dataset = VOCDataset(
        voc_root=voc_root,
        image_size=224,
        augment=False
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        drop_last=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers
    )
    
    return train_loader, val_loader
