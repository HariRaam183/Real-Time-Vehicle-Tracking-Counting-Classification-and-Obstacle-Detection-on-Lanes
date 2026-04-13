"""
Vision Transformer Object Detection Model
"""

import torch
import torch.nn as nn
from transformers import ViTModel


class VisionTransformerDetector(nn.Module):
    """Vision Transformer based Object Detector - Improved Architecture"""
    
    def __init__(
        self,
        num_classes=20, 
        num_boxes=10,
        hidden_dim=512,
        model_name='google/vit-base-patch16-224'
    ):
        super().__init__()
        
        self.num_classes = num_classes
        self.num_boxes = num_boxes
        self.hidden_dim = hidden_dim
        
        # Load pre-trained ViT
        self.vit = ViTModel.from_pretrained(model_name, output_hidden_states=True)
        self.vit_hidden = self.vit.config.hidden_size
        
        # Feature fusion from multiple layers
        self.fusion_layer = nn.Sequential(
            nn.Linear(self.vit_hidden * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2)
        )
        
        # Global feature aggregation from [CLS]
        self.global_head = nn.Sequential(
            nn.Linear(self.vit_hidden, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim)
        )
        
        # Detection heads with stronger layers
        self.class_head = nn.Sequential(
            nn.Linear(hidden_dim + self.vit_hidden, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim // 2, num_boxes * num_classes)
        )
        
        self.bbox_head = nn.Sequential(
            nn.Linear(hidden_dim + self.vit_hidden, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim // 2, num_boxes * 4)
        )
        
        self.objectness_head = nn.Sequential(
            nn.Linear(hidden_dim + self.vit_hidden, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, num_boxes)
        )
    
    def forward(self, x):
        # Get ViT features with multiple layers
        vit_out = self.vit(x)
        
        # Use [CLS] token from last and second-to-last layers for richer features
        cls_last = vit_out.last_hidden_state[:, 0]  # [batch, hidden_size]
        cls_prev = vit_out.hidden_states[-2][:, 0]  # [batch, hidden_size]
        
        # Fuse multi-layer features
        fused = torch.cat([cls_last, cls_prev], dim=-1)  # [batch, hidden_size * 2]
        fused_features = self.fusion_layer(fused)  # [batch, hidden_dim]
        
        # Global context
        global_context = self.global_head(cls_last)  # [batch, hidden_dim]
        
        # Combine features
        combined = torch.cat([fused_features, cls_last], dim=-1)  # [batch, hidden_dim + hidden_size]
        
        # Predict classes
        class_logits = self.class_head(combined)  # [batch, num_boxes * num_classes]
        class_logits = class_logits.reshape(-1, self.num_boxes, self.num_classes)
        
        # Predict bboxes
        bbox_pred = self.bbox_head(combined)  # [batch, num_boxes * 4]
        bbox_pred = bbox_pred.reshape(-1, self.num_boxes, 4)
        bbox_pred = torch.sigmoid(bbox_pred)  # Normalize to [0, 1]
        
        # Predict objectness
        objectness = self.objectness_head(combined)  # [batch, num_boxes]
        
        return class_logits, bbox_pred, objectness


class DetectionLoss(nn.Module):
    """Detection Loss with improved weighting - Classification focused"""
    
    def __init__(self, num_classes=20, lambda_class=2.0, lambda_coord=1.0, lambda_obj=1.0):
        super().__init__()
        self.num_classes = num_classes
        self.lambda_class = lambda_class      # Classification loss weight - HIGHER for better class accuracy
        self.lambda_coord = lambda_coord      # Localization loss weight
        self.lambda_obj = lambda_obj          # Objectness loss weight
        
        # Use weighted CrossEntropyLoss for better class balance
        self.ce_loss = nn.CrossEntropyLoss(reduction='none')
        self.l1_loss = nn.L1Loss(reduction='none')
        self.bce_loss = nn.BCEWithLogitsLoss(reduction='none')
    
    def forward(self, predictions, targets):
        class_logits, bbox_pred, objectness = predictions
        class_targets, bbox_targets, objectness_targets = targets
        
        batch_size = class_logits.size(0)
        
        # Classification loss is computed only on positive (object) slots.
        # This avoids teaching empty slots to predict class 0 via argmax on all-zero targets.
        class_targets_idx = class_targets.argmax(dim=-1)
        class_loss_all = self.ce_loss(
            class_logits.reshape(-1, self.num_classes),
            class_targets_idx.reshape(-1)
        ).reshape(batch_size, -1)

        positive_mask = objectness_targets > 0.5
        if positive_mask.any():
            class_loss = class_loss_all[positive_mask].mean()
        else:
            class_loss = torch.tensor(0.0, device=class_logits.device)
        
        # Localization loss - only for objects
        bbox_loss = self.l1_loss(bbox_pred, bbox_targets).sum(dim=-1)
        bbox_loss = (bbox_loss * objectness_targets).sum() / (objectness_targets.sum() + 1e-6)
        
        # Objectness loss
        obj_loss = self.bce_loss(objectness, objectness_targets).mean()
        
        # Total loss: EMPHASIS on classification loss for better class prediction
        total_loss = self.lambda_class * class_loss + self.lambda_coord * bbox_loss + self.lambda_obj * obj_loss
        
        return total_loss
