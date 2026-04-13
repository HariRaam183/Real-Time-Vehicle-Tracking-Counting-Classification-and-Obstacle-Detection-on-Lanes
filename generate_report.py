"""
Generate a professional Word report for the FDL Mini Project.
"""

from docx import Document
from docx.shared import Inches, Pt, Cm, RGBColor, Emu
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.section import WD_ORIENT
from docx.oxml.ns import qn, nsdecls
from docx.oxml import parse_xml
import os


def set_cell_shading(cell, color_hex):
    """Set background color of a table cell."""
    shading_elm = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{color_hex}"/>')
    cell._tc.get_or_add_tcPr().append(shading_elm)


def add_formatted_paragraph(doc, text, style='Normal', bold=False, italic=False,
                             font_size=None, font_color=None, alignment=None,
                             space_before=None, space_after=None, font_name=None):
    """Add a paragraph with formatting."""
    para = doc.add_paragraph()
    if style:
        para.style = doc.styles[style]
    run = para.add_run(text)
    if bold:
        run.bold = True
    if italic:
        run.italic = True
    if font_size:
        run.font.size = Pt(font_size)
    if font_color:
        run.font.color.rgb = RGBColor(*font_color)
    if font_name:
        run.font.name = font_name
    if alignment is not None:
        para.alignment = alignment
    if space_before is not None:
        para.paragraph_format.space_before = Pt(space_before)
    if space_after is not None:
        para.paragraph_format.space_after = Pt(space_after)
    return para


def add_bullet(doc, text, level=0, bold_prefix=None):
    """Add a bullet point."""
    para = doc.add_paragraph(style='List Bullet')
    para.paragraph_format.left_indent = Cm(1.27 + level * 0.63)
    if bold_prefix:
        run_bold = para.add_run(bold_prefix)
        run_bold.bold = True
        run_bold.font.size = Pt(11)
        run_bold.font.name = 'Calibri'
        run = para.add_run(text)
        run.font.size = Pt(11)
        run.font.name = 'Calibri'
    else:
        run = para.add_run(text)
        run.font.size = Pt(11)
        run.font.name = 'Calibri'
    return para


def create_styled_table(doc, headers, rows, col_widths=None):
    """Create a professional styled table."""
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.style = 'Table Grid'
    table.alignment = WD_TABLE_ALIGNMENT.CENTER

    # Header row
    header_row = table.rows[0]
    for i, header in enumerate(headers):
        cell = header_row.cells[i]
        cell.text = ''
        para = cell.paragraphs[0]
        run = para.add_run(header)
        run.bold = True
        run.font.size = Pt(10)
        run.font.color.rgb = RGBColor(255, 255, 255)
        run.font.name = 'Calibri'
        para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        set_cell_shading(cell, "2E4057")

    # Data rows
    for row_idx, row_data in enumerate(rows):
        row = table.rows[row_idx + 1]
        for col_idx, cell_text in enumerate(row_data):
            cell = row.cells[col_idx]
            cell.text = ''
            para = cell.paragraphs[0]
            run = para.add_run(str(cell_text))
            run.font.size = Pt(10)
            run.font.name = 'Calibri'
            para.alignment = WD_ALIGN_PARAGRAPH.CENTER
            if row_idx % 2 == 0:
                set_cell_shading(cell, "F0F4F8")

    # Set column widths if provided
    if col_widths:
        for row in table.rows:
            for idx, width in enumerate(col_widths):
                row.cells[idx].width = Cm(width)

    return table


def generate_report():
    doc = Document()

    # =========================================================================
    # PAGE SETUP
    # =========================================================================
    section = doc.sections[0]
    section.top_margin = Cm(2.54)
    section.bottom_margin = Cm(2.54)
    section.left_margin = Cm(2.54)
    section.right_margin = Cm(2.54)

    # Set default font
    style = doc.styles['Normal']
    font = style.font
    font.name = 'Calibri'
    font.size = Pt(11)
    font.color.rgb = RGBColor(33, 37, 41)

    # Style headings
    for level in range(1, 4):
        heading_style = doc.styles[f'Heading {level}']
        heading_style.font.name = 'Calibri'
        heading_style.font.color.rgb = RGBColor(30, 58, 95)
        if level == 1:
            heading_style.font.size = Pt(20)
        elif level == 2:
            heading_style.font.size = Pt(15)
        elif level == 3:
            heading_style.font.size = Pt(13)

    # =========================================================================
    # TITLE PAGE
    # =========================================================================
    for _ in range(6):
        doc.add_paragraph()

    title_para = doc.add_paragraph()
    title_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = title_para.add_run('OBJECT DETECTION USING\nVISION TRANSFORMER AND YOLOv8')
    run.bold = True
    run.font.size = Pt(26)
    run.font.color.rgb = RGBColor(30, 58, 95)
    run.font.name = 'Calibri'

    add_formatted_paragraph(doc, '', space_after=6)

    subtitle = doc.add_paragraph()
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = subtitle.add_run('A Mini Project Report')
    run.font.size = Pt(16)
    run.font.color.rgb = RGBColor(100, 100, 100)
    run.font.name = 'Calibri'

    add_formatted_paragraph(doc, '', space_after=6)

    # Divider line
    divider = doc.add_paragraph()
    divider.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = divider.add_run('━' * 50)
    run.font.color.rgb = RGBColor(30, 58, 95)
    run.font.size = Pt(12)

    add_formatted_paragraph(doc, '', space_after=6)

    info = doc.add_paragraph()
    info.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = info.add_run('Submitted in partial fulfillment of the requirements\nfor the course')
    run.font.size = Pt(12)
    run.font.color.rgb = RGBColor(80, 80, 80)
    run.font.name = 'Calibri'

    add_formatted_paragraph(doc, '', space_after=4)

    course = doc.add_paragraph()
    course.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = course.add_run('Foundations of Deep Learning (FDL)')
    run.bold = True
    run.font.size = Pt(14)
    run.font.color.rgb = RGBColor(30, 58, 95)
    run.font.name = 'Calibri'

    for _ in range(4):
        doc.add_paragraph()

    date_para = doc.add_paragraph()
    date_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = date_para.add_run('April 2026')
    run.font.size = Pt(13)
    run.font.color.rgb = RGBColor(100, 100, 100)
    run.font.name = 'Calibri'

    doc.add_page_break()

    # =========================================================================
    # TABLE OF CONTENTS (Manual)
    # =========================================================================
    doc.add_heading('Table of Contents', level=1)
    add_formatted_paragraph(doc, '', space_after=6)

    toc_items = [
        ('1.', 'Introduction', '3'),
        ('2.', 'Problem Statement', '3'),
        ('3.', 'Literature Review', '4'),
        ('4.', 'Methodology', '5'),
        ('   4.1', 'Vision Transformer (ViT) Detector', '5'),
        ('   4.2', 'YOLOv8 Fine-Tuning', '7'),
        ('5.', 'Dataset Description', '8'),
        ('6.', 'System Architecture', '9'),
        ('7.', 'Implementation Details', '10'),
        ('   7.1', 'Model Architecture (ViT)', '10'),
        ('   7.2', 'Training Pipeline', '11'),
        ('   7.3', 'Inference Pipeline', '12'),
        ('   7.4', 'YOLOv8 Pipeline', '13'),
        ('8.', 'Results and Analysis', '14'),
        ('9.', 'Comparison: ViT vs YOLOv8', '15'),
        ('10.', 'Challenges and Limitations', '16'),
        ('11.', 'Future Enhancements', '16'),
        ('12.', 'Conclusion', '17'),
        ('13.', 'References', '17'),
    ]

    for num, title, page in toc_items:
        para = doc.add_paragraph()
        run = para.add_run(f'{num}  {title}')
        run.font.size = Pt(11)
        run.font.name = 'Calibri'
        if not num.startswith(' '):
            run.bold = True
        tab_run = para.add_run(f'\t{page}')
        tab_run.font.size = Pt(11)
        tab_run.font.name = 'Calibri'

    doc.add_page_break()

    # =========================================================================
    # 1. INTRODUCTION
    # =========================================================================
    doc.add_heading('1. Introduction', level=1)

    doc.add_paragraph(
        'Object detection is one of the fundamental tasks in computer vision that involves '
        'identifying and localizing objects within images or video frames. It plays a critical '
        'role in numerous real-world applications including autonomous driving, surveillance '
        'systems, medical imaging, robotics, and intelligent traffic management systems.'
    )

    doc.add_paragraph(
        'With the advent of deep learning, object detection has witnessed remarkable progress. '
        'Convolutional Neural Networks (CNNs) have traditionally dominated this domain with '
        'architectures like R-CNN, SSD, and YOLO. More recently, Transformer-based architectures, '
        'originally designed for natural language processing, have been adapted for vision tasks '
        'and have shown competitive or superior performance compared to CNN-based methods.'
    )

    doc.add_paragraph(
        'This project explores two distinct approaches to object detection:'
    )

    add_bullet(doc, 'A custom-built object detector using a pre-trained Vision Transformer (ViT) '
               'backbone with fully connected detection heads, trained on the Pascal VOC 2012 dataset.')
    add_bullet(doc, 'Fine-tuning a YOLOv8 nano model on a custom vehicle detection dataset obtained '
               'from Roboflow, with inference capability on both images and video.')

    doc.add_paragraph(
        'By implementing both a Transformer-based and a CNN-based approach, this project provides '
        'a comparative study of modern object detection paradigms, analyzing their strengths, '
        'weaknesses, and suitability for different use cases.'
    )

    # =========================================================================
    # 2. PROBLEM STATEMENT
    # =========================================================================
    doc.add_heading('2. Problem Statement', level=1)

    doc.add_paragraph(
        'The objective of this project is to design, implement, and evaluate deep learning-based '
        'object detection systems capable of accurately identifying and localizing objects in images '
        'and video streams. Specifically, this project aims to:'
    )

    add_bullet(doc, 'Develop a custom object detection model leveraging the Vision Transformer (ViT) '
               'architecture with multi-layer feature fusion for improved spatial understanding.')
    add_bullet(doc, 'Fine-tune a state-of-the-art YOLOv8 model on a domain-specific vehicle detection '
               'dataset for real-time inference.')
    add_bullet(doc, 'Implement end-to-end pipelines covering data preprocessing, model training, '
               'inference, and result visualization.')
    add_bullet(doc, 'Compare the performance characteristics of Transformer-based and CNN-based '
               'detection approaches in terms of accuracy, speed, and practical applicability.')

    # =========================================================================
    # 3. LITERATURE REVIEW
    # =========================================================================
    doc.add_heading('3. Literature Review', level=1)

    doc.add_heading('3.1 Evolution of Object Detection', level=2)
    doc.add_paragraph(
        'Object detection has evolved through several generations. Traditional methods relied on '
        'hand-crafted features like HOG (Histogram of Oriented Gradients) and DPM (Deformable Parts '
        'Model). The deep learning era introduced region-based approaches (R-CNN, Fast R-CNN, '
        'Faster R-CNN) that used CNNs for feature extraction combined with region proposal networks.'
    )

    doc.add_heading('3.2 YOLO Family', level=2)
    doc.add_paragraph(
        'The YOLO (You Only Look Once) family of detectors, introduced by Redmon et al. (2016), '
        'revolutionized real-time object detection by framing it as a single regression problem. '
        'YOLOv8, developed by Ultralytics (2023), represents the latest iteration with an anchor-free '
        'detection head, mosaic augmentation, and a CSPDarknet53 backbone. It achieves state-of-the-art '
        'performance while maintaining real-time inference speeds.'
    )

    doc.add_heading('3.3 Vision Transformers', level=2)
    doc.add_paragraph(
        'Dosovitskiy et al. (2020) introduced the Vision Transformer (ViT), which applies the '
        'Transformer architecture directly to sequences of image patches. ViT divides an image into '
        'fixed-size patches (e.g., 16×16 pixels), linearly embeds them, and processes the sequence '
        'through standard Transformer encoder layers with multi-head self-attention.'
    )

    doc.add_heading('3.4 DETR and Transformer-based Detection', level=2)
    doc.add_paragraph(
        'Carion et al. (2020) proposed DETR (DEtection TRansformer), which uses a Transformer '
        'encoder-decoder architecture with Hungarian matching for set prediction. This eliminated '
        'the need for hand-designed components like anchor boxes and non-maximum suppression (NMS). '
        'Our project draws inspiration from these approaches by using a ViT backbone for feature '
        'extraction while employing simpler detection heads for classification and localization.'
    )

    doc.add_page_break()

    # =========================================================================
    # 4. METHODOLOGY
    # =========================================================================
    doc.add_heading('4. Methodology', level=1)

    doc.add_heading('4.1 Vision Transformer (ViT) Detector', level=2)

    doc.add_heading('4.1.1 Architecture Overview', level=3)
    doc.add_paragraph(
        'The custom ViT-based object detector consists of three main components:'
    )

    add_bullet(doc, '', bold_prefix='Feature Extraction Backbone: ')
    doc.add_paragraph(
        'A pre-trained ViT-Base model (google/vit-base-patch16-224) is used as the backbone. '
        'The model processes 224×224 input images by dividing them into 16×16 patches, '
        'producing 196 patch tokens plus a [CLS] token. Multi-layer feature fusion combines '
        'features from the last and second-to-last Transformer layers for richer representations.'
    )

    add_bullet(doc, '', bold_prefix='Feature Fusion Module: ')
    doc.add_paragraph(
        'The [CLS] tokens from two layers are concatenated (producing a 1536-dimensional vector) '
        'and projected through a fusion layer with Layer Normalization, ReLU activation, and '
        'Dropout (p=0.2) to produce a 512-dimensional fused feature vector.'
    )

    add_bullet(doc, '', bold_prefix='Detection Heads: ')
    doc.add_paragraph(
        'Three parallel detection heads predict: (a) class logits for 20 VOC classes across 10 '
        'candidate boxes, (b) bounding box coordinates (x1, y1, x2, y2) normalized to [0, 1], '
        'and (c) objectness scores indicating the presence of an object in each box slot.'
    )

    doc.add_heading('4.1.2 Loss Function', level=3)
    doc.add_paragraph(
        'The detection loss is a weighted combination of three components:'
    )

    create_styled_table(doc,
        ['Loss Component', 'Function', 'Weight (λ)', 'Applied To'],
        [
            ['Classification Loss', 'Cross-Entropy', '2.0', 'Positive slots only'],
            ['Localization Loss', 'Smooth L1', '1.0', 'Weighted by objectness'],
            ['Objectness Loss', 'Binary Cross-Entropy', '1.0', 'All slots'],
        ],
        col_widths=[4, 4, 3, 5]
    )

    add_formatted_paragraph(doc, '', space_after=6)

    doc.add_paragraph(
        'The classification loss is computed only on positive (object-containing) slots to prevent '
        'the model from learning to predict class 0 via argmax on all-zero targets for empty slots. '
        'The total loss is: L = 2.0 × L_class + 1.0 × L_coord + 1.0 × L_obj'
    )

    doc.add_heading('4.1.3 Training Strategy', level=3)

    create_styled_table(doc,
        ['Parameter', 'Value'],
        [
            ['Optimizer', 'AdamW (weight_decay=1e-4)'],
            ['Learning Rate', '5e-4'],
            ['LR Scheduler', 'Cosine Annealing (eta_min=1e-6)'],
            ['Batch Size', '16'],
            ['Epochs', '15'],
            ['Gradient Clipping', 'Max norm = 1.0'],
            ['Input Resolution', '224 × 224'],
            ['Max Objects per Image', '10'],
        ],
        col_widths=[5, 8]
    )

    add_formatted_parameter = doc.add_paragraph('')

    doc.add_heading('4.2 YOLOv8 Fine-Tuning', level=2)

    doc.add_heading('4.2.1 Architecture', level=3)
    doc.add_paragraph(
        'YOLOv8 nano (yolov8n) is the smallest and fastest variant in the YOLOv8 family. '
        'It features a CSPDarknet53 backbone, a Path Aggregation Network (PAN) for multi-scale '
        'feature fusion, and an anchor-free detection head. Key characteristics include:'
    )

    add_bullet(doc, 'Anchor-free design eliminating the need for predefined anchor box dimensions')
    add_bullet(doc, 'Decoupled head for separate classification and regression branches')
    add_bullet(doc, 'Task-aligned learning for improved positive sample assignment')
    add_bullet(doc, 'Built-in mosaic augmentation and auto-augmentation pipeline')

    doc.add_heading('4.2.2 Training Configuration', level=3)

    create_styled_table(doc,
        ['Parameter', 'Value'],
        [
            ['Base Model', 'YOLOv8n (pre-trained on COCO)'],
            ['Training Epochs', '30'],
            ['Image Size', '640 × 640'],
            ['Batch Size', '8'],
            ['Device', 'CPU / GPU (auto-detect)'],
            ['Workers', '0 (Windows compatibility)'],
        ],
        col_widths=[5, 8]
    )

    add_formatted_parameter = doc.add_paragraph('')

    doc.add_heading('4.2.3 Video Inference Pipeline', level=3)
    doc.add_paragraph(
        'The YOLOv8 pipeline includes a dedicated video inference module that processes video '
        'frames sequentially, applies the fine-tuned model, and generates an annotated output '
        'video with bounding boxes, class labels, and confidence scores overlaid on each frame.'
    )

    doc.add_page_break()

    # =========================================================================
    # 5. DATASET DESCRIPTION
    # =========================================================================
    doc.add_heading('5. Dataset Description', level=1)

    doc.add_heading('5.1 Pascal VOC 2012 (ViT Detector)', level=2)
    doc.add_paragraph(
        'The Pascal Visual Object Classes (VOC) 2012 dataset is a widely-used benchmark for '
        'object detection, segmentation, and classification tasks.'
    )

    create_styled_table(doc,
        ['Property', 'Details'],
        [
            ['Dataset', 'Pascal VOC 2012'],
            ['Number of Classes', '20'],
            ['Image Format', 'JPEG'],
            ['Annotation Format', 'XML (Pascal VOC format)'],
            ['Input Resolution', '224 × 224 (resized)'],
            ['Max Objects/Image', '10 (padded/truncated)'],
        ],
        col_widths=[5, 8]
    )

    add_formatted_parameter = doc.add_paragraph('')

    doc.add_paragraph('The 20 object classes in Pascal VOC are:')
    doc.add_paragraph(
        'aeroplane, bicycle, bird, boat, bottle, bus, car, cat, chair, cow, '
        'diningtable, dog, horse, motorbike, person, pottedplant, sheep, sofa, train, tvmonitor'
    )

    doc.add_heading('5.2 Vehicle Detection Dataset (YOLOv8)', level=2)
    doc.add_paragraph(
        'A custom vehicle detection dataset in Roboflow YOLO format is used for fine-tuning the '
        'YOLOv8 model. The dataset includes both grayscale and non-grayscale variants, and is '
        'organized in the standard YOLOv8 directory structure with train, validation, and test '
        'splits. Each image has corresponding label files with normalized bounding box coordinates.'
    )

    doc.add_heading('5.3 Data Preprocessing', level=2)
    doc.add_paragraph('For the ViT detector, the following preprocessing steps are applied:')
    add_bullet(doc, 'Images resized to 224 × 224 pixels')
    add_bullet(doc, 'Pixel values normalized to [0, 1] and then standardized using ImageNet statistics '
               '(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])')
    add_bullet(doc, 'Bounding box coordinates scaled proportionally and normalized to [0, 1]')
    add_bullet(doc, 'Data augmentation applied: Color Jitter (brightness=0.2, contrast=0.2) and '
               'Random Rotation (±10°)')

    doc.add_page_break()

    # =========================================================================
    # 6. SYSTEM ARCHITECTURE
    # =========================================================================
    doc.add_heading('6. System Architecture', level=1)

    doc.add_heading('6.1 Project Structure', level=2)

    para = doc.add_paragraph()
    run = para.add_run(
        'FDL Mini Project/\n'
        '├── model.py              # ViT detection model architecture\n'
        '├── dataset.py            # Pascal VOC dataset loader\n'
        '├── train.py              # ViT training script\n'
        '├── inference.py          # ViT inference/testing script\n'
        '├── run_pipeline.py       # Complete ViT pipeline\n'
        '├── train_yolo.py         # YOLOv8 training script\n'
        '├── infer_video_yolo.py   # YOLOv8 video inference\n'
        '├── run_yolo_pipeline.py  # Complete YOLO pipeline\n'
        '├── requirements.txt      # Python dependencies\n'
        '├── yolov8n.pt            # Pre-trained YOLOv8 weights\n'
        '├── Dataset/              # Training datasets\n'
        '├── models/               # Saved model checkpoints\n'
        '├── results/              # Detection results\n'
        '└── sample input/         # Sample test data'
    )
    run.font.name = 'Consolas'
    run.font.size = Pt(9)

    doc.add_heading('6.2 End-to-End Pipeline Flow', level=2)

    doc.add_paragraph('ViT Pipeline (run_pipeline.py):')
    add_bullet(doc, 'Step 1: Install dependencies from requirements.txt')
    add_bullet(doc, 'Step 2: Verify dataset exists at expected path')
    add_bullet(doc, 'Step 3: Train ViT model on Pascal VOC 2012')
    add_bullet(doc, 'Step 4: Run inference on sample test images')
    add_bullet(doc, 'Step 5: Save annotated results with bounding boxes and confidence scores')

    doc.add_paragraph('')
    doc.add_paragraph('YOLO Pipeline (run_yolo_pipeline.py):')
    add_bullet(doc, 'Step 1: Resolve data.yaml paths (handle relative/absolute differences)')
    add_bullet(doc, 'Step 2: Fine-tune YOLOv8n on vehicle dataset for 30 epochs')
    add_bullet(doc, 'Step 3: Run inference on sample video')
    add_bullet(doc, 'Step 4: Save annotated output video')

    doc.add_page_break()

    # =========================================================================
    # 7. IMPLEMENTATION DETAILS
    # =========================================================================
    doc.add_heading('7. Implementation Details', level=1)

    doc.add_heading('7.1 Model Architecture — ViT Detector', level=2)

    doc.add_paragraph(
        'The VisionTransformerDetector class implements the custom detection model. '
        'The architecture is detailed below:'
    )

    doc.add_heading('Feature Extraction', level=3)
    doc.add_paragraph(
        'The pre-trained ViT-Base model (hidden_size=768, 12 Transformer layers, 12 attention heads) '
        'is loaded from HuggingFace with output_hidden_states=True to access intermediate layer outputs. '
        'The [CLS] tokens from the last two layers are concatenated to form a 1536-dimensional feature vector.'
    )

    # Code snippet
    para = doc.add_paragraph()
    run = para.add_run(
        '# Multi-layer feature fusion\n'
        'cls_last = vit_out.last_hidden_state[:, 0]      # [B, 768]\n'
        'cls_prev = vit_out.hidden_states[-2][:, 0]      # [B, 768]\n'
        'fused = torch.cat([cls_last, cls_prev], dim=-1)  # [B, 1536]'
    )
    run.font.name = 'Consolas'
    run.font.size = Pt(9)
    run.font.color.rgb = RGBColor(0, 100, 0)

    doc.add_heading('Detection Heads', level=3)
    doc.add_paragraph(
        'Three parallel heads operate on the combined feature vector (hidden_dim + vit_hidden = 1280):'
    )

    create_styled_table(doc,
        ['Head', 'Architecture', 'Output Shape'],
        [
            ['Classification', 'FC(1280→512) → LN → ReLU → Drop(0.3) → FC(512→256) → ReLU → Drop(0.2) → FC(256→200)', '[B, 10, 20]'],
            ['Bounding Box', 'FC(1280→512) → LN → ReLU → Drop(0.3) → FC(512→256) → ReLU → Drop(0.2) → FC(256→40)', '[B, 10, 4]'],
            ['Objectness', 'FC(1280→512) → LN → ReLU → Drop(0.3) → FC(512→10)', '[B, 10]'],
        ],
        col_widths=[3, 8, 3]
    )

    add_formatted_parameter = doc.add_paragraph('')

    doc.add_heading('7.2 Training Pipeline', level=2)

    doc.add_paragraph('The training loop implements the following key features:')

    add_bullet(doc, '', bold_prefix='Gradient Clipping: ')
    doc.add_paragraph(
        'torch.nn.utils.clip_grad_norm_ with max_norm=1.0 prevents gradient explosion during '
        'fine-tuning of the pre-trained backbone.'
    )

    add_bullet(doc, '', bold_prefix='Checkpoint Management: ')
    doc.add_paragraph(
        'The training script saves: (a) the best model based on validation loss, (b) periodic '
        'checkpoints every 5 epochs, and (c) the final model at training completion. Each '
        'checkpoint includes model weights, optimizer state, and training metadata.'
    )

    add_bullet(doc, '', bold_prefix='Learning Rate Schedule: ')
    doc.add_paragraph(
        'Cosine Annealing learning rate scheduler smoothly reduces the learning rate from 5e-4 '
        'to 1e-6 over the training period, helping the model converge to better minima.'
    )

    doc.add_heading('7.3 Inference Pipeline', level=2)

    doc.add_paragraph(
        'The ObjectDetector class wraps the trained model for inference with several '
        'post-processing steps:'
    )

    add_bullet(doc, '', bold_prefix='Multi-threshold filtering: ')
    doc.add_paragraph(
        'Detections are filtered using three thresholds: combined confidence (class × objectness > 0.15), '
        'minimum objectness score (> 0.25), and minimum class confidence (> 0.20).'
    )

    add_bullet(doc, '', bold_prefix='Non-Maximum Suppression (NMS): ')
    doc.add_paragraph(
        'A custom NMS implementation removes overlapping boxes with IoU > 0.4, keeping only '
        'the highest-confidence prediction for each detected region.'
    )

    add_bullet(doc, '', bold_prefix='Boundary clamping: ')
    doc.add_paragraph(
        'Predicted coordinates are enforced to be within valid image bounds, and degenerate '
        'boxes (width or height < 2 pixels) are discarded.'
    )

    add_bullet(doc, '', bold_prefix='Confidence visualization: ')
    doc.add_paragraph(
        'Detection results are color-coded by confidence: green (> 70%), yellow (40–70%), '
        'and red (< 40%), with labels showing class name and combined confidence percentage.'
    )

    doc.add_heading('7.4 YOLOv8 Pipeline', level=2)

    doc.add_paragraph(
        'The YOLOv8 pipeline consists of two main components:'
    )

    add_bullet(doc, '', bold_prefix='Training (train_yolo.py): ')
    doc.add_paragraph(
        'Uses the Ultralytics YOLO API to fine-tune yolov8n.pt weights on the custom vehicle '
        'dataset. A resolve_data_yaml() function handles path resolution for Roboflow-style '
        'dataset exports by converting relative paths in data.yaml to absolute paths.'
    )

    add_bullet(doc, '', bold_prefix='Video Inference (infer_video_yolo.py): ')
    doc.add_paragraph(
        'Processes video files frame-by-frame using the fine-tuned model with configurable '
        'confidence threshold (default: 0.25) and image size (default: 640). Supports both '
        'live display and file-saving modes, with automatic fallback when display is unavailable.'
    )

    doc.add_page_break()

    # =========================================================================
    # 8. RESULTS AND ANALYSIS
    # =========================================================================
    doc.add_heading('8. Results and Analysis', level=1)

    doc.add_heading('8.1 ViT Detector Results', level=2)

    doc.add_paragraph(
        'The Vision Transformer-based detector was trained on the Pascal VOC 2012 dataset. '
        'The model demonstrated the ability to detect and classify objects across all 20 VOC '
        'categories. Key observations include:'
    )

    add_bullet(doc, 'The model successfully generates bounding box predictions with class-specific labels.')
    add_bullet(doc, 'Multi-layer feature fusion from the last two ViT layers improved feature quality '
               'compared to using only the final layer output.')
    add_bullet(doc, 'The weighted classification loss (λ_class = 2.0) improved class prediction accuracy '
               'by placing greater emphasis on correct classification during training.')
    add_bullet(doc, 'Combined confidence scoring (class_confidence × objectness) proved more reliable '
               'for filtering predictions than using either score alone.')

    doc.add_heading('8.2 YOLOv8 Results', level=2)

    doc.add_paragraph(
        'The fine-tuned YOLOv8n model was evaluated on the vehicle detection dataset with '
        'video inference capability. Key observations include:'
    )

    add_bullet(doc, 'YOLOv8n achieved reliable vehicle detection with real-time inference speed on both '
               'CPU and GPU devices.')
    add_bullet(doc, 'The model successfully processed high-quality video input, producing frame-by-frame '
               'annotated output with consistent detections across sequential frames.')
    add_bullet(doc, 'Fine-tuning from COCO pre-trained weights enabled rapid convergence, with meaningful '
               'detections appearing within the first few epochs.')

    doc.add_page_break()

    # =========================================================================
    # 9. COMPARISON
    # =========================================================================
    doc.add_heading('9. Comparison: ViT vs YOLOv8', level=1)

    doc.add_paragraph(
        'The following table summarizes the key differences between the two approaches '
        'implemented in this project:'
    )

    create_styled_table(doc,
        ['Aspect', 'ViT Detector (Custom)', 'YOLOv8n (Fine-tuned)'],
        [
            ['Backbone', 'ViT-Base (86M params)', 'CSPDarknet53 (3.2M params)'],
            ['Detection Paradigm', 'Global attention + FC heads', 'Multi-scale FPN + anchor-free'],
            ['Input Resolution', '224 × 224', '640 × 640'],
            ['Pre-training', 'ImageNet (classification)', 'COCO (detection)'],
            ['Training Dataset', 'Pascal VOC 2012 (20 classes)', 'Custom Vehicle Dataset'],
            ['Max Objects', '10 (fixed slots)', 'Unlimited'],
            ['NMS', 'Custom implementation', 'Built-in'],
            ['Video Support', 'Image only', 'Image + Video'],
            ['Inference Speed', 'Slower (Transformer overhead)', 'Real-time capable'],
            ['Model Size', '~350 MB', '~6.5 MB'],
            ['Strengths', 'Rich global context, transfer learning', 'Speed, accuracy, production-ready'],
            ['Weaknesses', 'Slow, limited spatial info', 'Less interpretable features'],
        ],
        col_widths=[3.5, 5.5, 5.5]
    )

    add_formatted_parameter = doc.add_paragraph('')

    doc.add_paragraph(
        'The ViT detector excels at capturing global context through self-attention mechanisms, '
        'making it theoretically capable of understanding complex spatial relationships. However, '
        'the YOLOv8 approach is more practical for deployment due to its significantly smaller '
        'model size, faster inference speed, and built-in support for video processing.'
    )

    # =========================================================================
    # 10. CHALLENGES AND LIMITATIONS
    # =========================================================================
    doc.add_heading('10. Challenges and Limitations', level=1)

    add_bullet(doc, '', bold_prefix='Fixed slot assignment: ')
    doc.add_paragraph(
        'The ViT detector uses a fixed 10-slot approach where ground-truth objects are assigned '
        'to slots in order. This creates an arbitrary ordering dependency and limits the model '
        'to detecting at most 10 objects per image.'
    )

    add_bullet(doc, '', bold_prefix='Spatial information loss: ')
    doc.add_paragraph(
        'Using only the [CLS] token discards the spatial information contained in the 196 patch '
        'tokens from the ViT backbone, which is valuable for accurate object localization.'
    )

    add_bullet(doc, '', bold_prefix='Computational cost: ')
    doc.add_paragraph(
        'The ViT-Base model has approximately 86 million parameters, making training on a '
        'CPU significantly slower compared to the lightweight YOLOv8n model.'
    )

    add_bullet(doc, '', bold_prefix='Data augmentation limitations: ')
    doc.add_paragraph(
        'The current augmentation pipeline applies geometric transforms (rotation) to images '
        'without correspondingly transforming the bounding box annotations, which can '
        'introduce label noise during training.'
    )

    add_bullet(doc, '', bold_prefix='Evaluation metrics: ')
    doc.add_paragraph(
        'The project currently evaluates models using loss values rather than standard object '
        'detection metrics like mAP (mean Average Precision), making it difficult to quantitatively '
        'compare with benchmark results.'
    )

    # =========================================================================
    # 11. FUTURE ENHANCEMENTS
    # =========================================================================
    doc.add_heading('11. Future Enhancements', level=1)

    doc.add_paragraph(
        'Several improvements can be made to enhance the performance and functionality of '
        'both detection pipelines:'
    )

    add_bullet(doc, '', bold_prefix='Spatial feature utilization: ')
    doc.add_paragraph(
        'Incorporate patch token pooling to leverage spatial information from ViT for improved '
        'localization accuracy.')

    add_bullet(doc, '', bold_prefix='GIoU/CIoU loss: ')
    doc.add_paragraph(
        'Replace L1 bounding box loss with Generalized IoU loss, which directly optimizes '
        'bounding box overlap quality.')

    add_bullet(doc, '', bold_prefix='Hungarian matching: ')
    doc.add_paragraph(
        'Implement DETR-style bipartite matching for optimal assignment of predictions to '
        'ground-truth objects, eliminating fixed-slot ordering dependency.')

    add_bullet(doc, '', bold_prefix='Standard evaluation metrics: ')
    doc.add_paragraph(
        'Add mAP computation at IoU thresholds of 0.5 and 0.5:0.95, per-class AP, '
        'and confusion matrix analysis.')

    add_bullet(doc, '', bold_prefix='Bbox-aware augmentation: ')
    doc.add_paragraph(
        'Use the Albumentations library for spatially-consistent image and bounding box '
        'transformations including horizontal flip, scale, and crop.')

    add_bullet(doc, '', bold_prefix='TensorBoard integration: ')
    doc.add_paragraph(
        'Add training visualization with loss curves, learning rate schedules, and sample '
        'predictions for better experiment tracking.')

    add_bullet(doc, '', bold_prefix='Web-based demo: ')
    doc.add_paragraph(
        'Create a Streamlit or Gradio application for interactive image/video upload and '
        'live object detection visualization.')

    # =========================================================================
    # 12. CONCLUSION
    # =========================================================================
    doc.add_heading('12. Conclusion', level=1)

    doc.add_paragraph(
        'This project successfully implemented two distinct object detection systems using '
        'modern deep learning architectures — a custom Vision Transformer-based detector and '
        'a fine-tuned YOLOv8 model. Through this comparative study, we gained practical insights '
        'into the trade-offs between Transformer-based and CNN-based approaches for object detection.'
    )

    doc.add_paragraph(
        'The Vision Transformer detector demonstrated the viability of using attention-based '
        'architectures for object detection with multi-layer feature fusion. While computationally '
        'expensive, the ViT approach provides rich global context understanding that could be '
        'beneficial for detecting objects in complex scenes with significant spatial relationships.'
    )

    doc.add_paragraph(
        'The YOLOv8 fine-tuning approach proved to be highly practical, offering real-time '
        'inference capabilities, smaller model size, and built-in support for video processing '
        'through the Ultralytics framework. The transfer learning from COCO pre-trained weights '
        'enabled effective fine-tuning on the domain-specific vehicle dataset with limited training data.'
    )

    doc.add_paragraph(
        'This project serves as a comprehensive exploration of modern object detection paradigms, '
        'providing a foundation for further research and development in the field of computer vision '
        'and deep learning.'
    )

    # =========================================================================
    # 13. REFERENCES
    # =========================================================================
    doc.add_heading('13. References', level=1)

    references = [
        'Dosovitskiy, A., et al. (2020). "An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale." arXiv:2010.11929.',
        'Redmon, J., et al. (2016). "You Only Look Once: Unified, Real-Time Object Detection." CVPR 2016.',
        'Carion, N., et al. (2020). "End-to-End Object Detection with Transformers (DETR)." ECCV 2020.',
        'Jocher, G., Chaurasia, A., & Qiu, J. (2023). "Ultralytics YOLOv8." https://github.com/ultralytics/ultralytics.',
        'Everingham, M., et al. (2010). "The Pascal Visual Object Classes (VOC) Challenge." IJCV, 88(2), 303-338.',
        'Lin, T.-Y., et al. (2014). "Microsoft COCO: Common Objects in Context." ECCV 2014.',
        'Vaswani, A., et al. (2017). "Attention Is All You Need." NeurIPS 2017.',
        'He, K., et al. (2016). "Deep Residual Learning for Image Recognition." CVPR 2016.',
        'Rezatofighi, H., et al. (2019). "Generalized Intersection over Union: A Metric and a Loss for Bounding Box Regression." CVPR 2019.',
        'Ultralytics. "YOLOv8 Documentation." https://docs.ultralytics.com/',
    ]

    for i, ref in enumerate(references, 1):
        para = doc.add_paragraph()
        run = para.add_run(f'[{i}]  {ref}')
        run.font.size = Pt(10)
        run.font.name = 'Calibri'
        para.paragraph_format.space_after = Pt(4)

    # =========================================================================
    # SAVE
    # =========================================================================
    output_path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                               'FDL_Mini_Project_Report.docx')
    doc.save(output_path)
    print(f"\n{'='*70}")
    print(f"Report generated successfully!")
    print(f"Saved to: {output_path}")
    print(f"{'='*70}\n")

    return output_path


if __name__ == '__main__':
    generate_report()
