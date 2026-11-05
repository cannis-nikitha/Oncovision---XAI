"""
Publication-Grade PDF Generator for Oncovision-XAI Technical & Clinical Documentation.
Uses ReportLab with custom NumberedCanvas, clinical styling, benchmark tables, and math formatting.
"""

import sys
from pathlib import Path
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.pdfgen import canvas
from reportlab.platypus import (
    HRFlowable,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


class NumberedCanvas(canvas.Canvas):
    """Canvas that performs a two-pass calculation for total page count in footers."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._saved_page_states = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self.draw_header_footer(num_pages)
            canvas.Canvas.showPage(self)
        canvas.Canvas.save(self)

    def draw_header_footer(self, page_count):
        self.saveState()
        self.setFont("Helvetica", 8)
        self.setFillColor(colors.HexColor("#64748b"))

        # Header (Pages > 1)
        if self._pageNumber > 1:
            self.drawString(36, 11 * inch - 28, "ONCOVISION-XAI: Clinical Medical Imaging Diagnostics Studio with Explainable AI")
            self.drawRightString(8.5 * inch - 36, 11 * inch - 28, "TECHNICAL & CLINICAL SPECIFICATION")
            self.setStrokeColor(colors.HexColor("#cbd5e1"))
            self.setLineWidth(0.5)
            self.line(36, 11 * inch - 32, 8.5 * inch - 36, 11 * inch - 32)

        # Footer (All pages)
        self.setStrokeColor(colors.HexColor("#cbd5e1"))
        self.setLineWidth(0.5)
        self.line(36, 36, 8.5 * inch - 36, 36)
        
        self.drawString(36, 24, "CONFIDENTIAL & PROPRIETARY  •  Research & Clinical Prototype  •  Not for autonomous diagnosis")
        page_text = f"Page {self._pageNumber} of {page_count}"
        self.drawRightString(8.5 * inch - 36, 24, page_text)
        self.restoreState()


def build_pdf(output_paths):
    styles = getSampleStyleSheet()

    # Color Palette
    PRIMARY = colors.HexColor("#0f172a")       # Deep Slate / Obsidian
    CYAN = colors.HexColor("#0284c7")          # Clinical Cyan
    CYAN_LIGHT = colors.HexColor("#e0f2fe")    # Soft Cyan Accent
    BORDER_COLOR = colors.HexColor("#94a3b8")  # Slate Border
    TEXT_DARK = colors.HexColor("#1e293b")     # Body Text
    TEXT_MUTED = colors.HexColor("#475569")    # Secondary Text
    BG_CARD = colors.HexColor("#f8fafc")       # Light Box BG
    BG_WARN = colors.HexColor("#fef2f2")       # Alert Box BG
    TEXT_WARN = colors.HexColor("#991b1b")     # Alert Text
    SUCCESS_COLOR = colors.HexColor("#059669") # Success Green

    # Typography Styles
    title_style = ParagraphStyle(
        "DocTitle",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=24,
        leading=28,
        textColor=colors.white,
    )
    subtitle_style = ParagraphStyle(
        "DocSubtitle",
        parent=styles["Normal"],
        fontName="Helvetica-Oblique",
        fontSize=11,
        leading=14,
        textColor=colors.HexColor("#93c5fd"),
    )
    h1_style = ParagraphStyle(
        "Heading1_Custom",
        parent=styles["Heading1"],
        fontName="Helvetica-Bold",
        fontSize=14,
        leading=18,
        textColor=PRIMARY,
        spaceBefore=14,
        spaceAfter=6,
        keepWithNext=True,
    )
    h2_style = ParagraphStyle(
        "Heading2_Custom",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=11,
        leading=15,
        textColor=CYAN,
        spaceBefore=10,
        spaceAfter=4,
        keepWithNext=True,
    )
    body_style = ParagraphStyle(
        "Body_Custom",
        parent=styles["BodyText"],
        fontName="Helvetica",
        fontSize=9,
        leading=13,
        textColor=TEXT_DARK,
        spaceAfter=5,
    )
    body_bold = ParagraphStyle(
        "Body_Bold",
        parent=body_style,
        fontName="Helvetica-Bold",
    )
    bullet_style = ParagraphStyle(
        "Bullet_Custom",
        parent=body_style,
        leftIndent=15,
        firstLineIndent=-10,
        spaceAfter=3,
    )
    code_style = ParagraphStyle(
        "Code_Custom",
        parent=styles["Normal"],
        fontName="Courier",
        fontSize=8,
        leading=11,
        textColor=colors.HexColor("#0f172a"),
    )
    table_cell = ParagraphStyle(
        "TableCell",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=8,
        leading=10,
        textColor=TEXT_DARK,
    )
    table_cell_bold = ParagraphStyle(
        "TableCellBold",
        parent=table_cell,
        fontName="Helvetica-Bold",
    )
    table_cell_header = ParagraphStyle(
        "TableCellHeader",
        parent=table_cell,
        fontName="Helvetica-Bold",
        textColor=colors.white,
        alignment=1, # Center
    )

    story = []

    # ==========================================
    # HEADER BANNER (Cover Block)
    # ==========================================
    header_content = [
        [Paragraph("ONCOVISION-XAI", title_style)],
        [Paragraph("Clinical Medical Imaging Diagnostics Studio with Explainable AI", ParagraphStyle(
            "DocSubHead", parent=title_style, fontSize=13, leading=16, textColor=colors.HexColor("#38bdf8")
        ))],
        [Spacer(1, 4)],
        [Paragraph("&ldquo;Transparency in Diagnostics: Making AI Decisions Easier to Understand and Evaluate.&rdquo;", subtitle_style)],
        [Spacer(1, 6)],
        [Paragraph(
            "<b>Category:</b> Deep Learning &bull; Computer Vision &bull; Explainable AI (Grad-CAM) &bull; Clinical Decision Support Systems<br/>"
            "<b>Target Scans:</b> Brain MRI (Tumor Staging) &bull; Chest CT (Lung Carcinoma) &bull; Chest X-Ray (Acute Pneumonia)",
            ParagraphStyle("DocMeta", parent=subtitle_style, fontSize=8, leading=11, textColor=colors.HexColor("#cbd5e1"))
        )]
    ]
    header_table = Table(header_content, colWidths=[7.5 * inch])
    header_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), PRIMARY),
        ('LEFTPADDING', (0, 0), (-1, -1), 18),
        ('RIGHTPADDING', (0, 0), (-1, -1), 18),
        ('TOPPADDING', (0, 0), (-1, -1), 14),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 14),
        ('LINEBELOW', (0, -1), (-1, -1), 3, CYAN),
    ]))
    story.append(header_table)
    story.append(Spacer(1, 12))

    # ==========================================
    # 1. EXECUTIVE SUMMARY & CLINICAL RATIONALE
    # ==========================================
    story.append(Paragraph("1. Executive Summary & Clinical Rationale", h1_style))
    story.append(HRFlowable(width="100%", thickness=1, color=CYAN, spaceAfter=8, spaceBefore=2))
    
    exec_summary = (
        "Medical image interpretation is among the most demanding diagnostic tasks in modern clinical practice. "
        "While deep convolutional neural networks (CNNs) have demonstrated exceptional empirical accuracy, their "
        "widespread deployment into clinical workflows has been restricted by the <b>&lsquo;Black-Box Problem&rsquo;</b>: "
        "opaque architectures output label probabilities without exposing the underlying anatomical evidence."
    )
    story.append(Paragraph(exec_summary, body_style))

    story.append(Paragraph(
        "In oncology and acute pulmonary diagnostics, this opacity poses two profound clinical hazards:",
        body_style
    ))
    story.append(Paragraph("&bull; <b>The Cost Asymmetry of Errors:</b> In medical screening, a False Positive triggers secondary confirmatory imaging, whereas a <b>False Negative</b> (failing to identify an infiltrative brain glioma or malignant lung nodule) can result in irreversible disease progression or patient death. Standard accuracy fails to penalize false negatives adequately.", bullet_style))
    story.append(Paragraph("&bull; <b>Context-Blind Spurious Correlations:</b> Standard deep networks can memorize non-clinical artifacts (e.g., scanner vendor tags, radiopaque orientation markers, or contrast injection borders) rather than authentic disease features.", bullet_style))
    story.append(Spacer(1, 4))

    story.append(Paragraph(
        "<b>Oncovision-XAI</b> addresses these fundamental barriers by uniting <b>Explainable AI (Grad-CAM)</b>, "
        "<b>inverse-frequency class weighting</b>, <b>F2-score screening optimization</b>, <b>confidence-based triage alerts</b>, "
        "and <b>automated EHR-compliant PDF reporting</b> into a single, cohesive clinical diagnostics platform.",
        body_style
    ))
    story.append(Spacer(1, 10))

    # ==========================================
    # 2. SYSTEM ARCHITECTURE & 6-STAGE PIPELINE
    # ==========================================
    story.append(Paragraph("2. System Architecture & Clinical Workflow", h1_style))
    story.append(HRFlowable(width="100%", thickness=1, color=CYAN, spaceAfter=8, spaceBefore=2))

    arch_data = [
        [Paragraph("Pipeline Stage", table_cell_header), Paragraph("Component", table_cell_header), Paragraph("Clinical & Technical Functionality", table_cell_header)],
        [Paragraph("<b>1. Ingestion</b>", table_cell_bold), Paragraph("<code>dataset.py</code>", table_cell), Paragraph("Accepts high-resolution JPG, JPEG, and PNG medical scans. Formatted for seamless DICOM metadata integration.", table_cell)],
        [Paragraph("<b>2. Normalization</b>", table_cell_bold), Paragraph("<code>preprocess.py</code>", table_cell), Paragraph("Auto-contrast dynamic range stretching (0.5% cutoff), 3-channel RGB standardization, Lanczos sinc resampling (224&times;224).", table_cell)],
        [Paragraph("<b>3. Deep Inference</b>", table_cell_bold), Paragraph("<code>models.py</code>", table_cell), Paragraph("Fine-tuned ResNet-18 / ResNet-50 backbones and lightweight Custom Medical CNN with skip connections and spatial dropout.", table_cell)],
        [Paragraph("<b>4. Confidence Analysis</b>", table_cell_bold), Paragraph("<code>app.py</code>", table_cell), Paragraph("Softmax probability distribution analysis against a configurable clinical review threshold (&tau; = 85.0%). Automatically triggers triage flags.", table_cell)],
        [Paragraph("<b>5. Explainable AI</b>", table_cell_bold), Paragraph("<code>gradcam.py</code>", table_cell), Paragraph("Convolutional gradient-weighted activation mapping. Visualizes localized parenchymal consolidation and sellar mass features.", table_cell)],
        [Paragraph("<b>6. Diagnostic Export</b>", table_cell_bold), Paragraph("<code>report_generator.py</code>", table_cell), Paragraph("Compiles side-by-side evidence images, pathology hallmarks, and test benchmarks into an EHR-ready diagnostic PDF.", table_cell)],
    ]
    arch_table = Table(arch_data, colWidths=[1.3 * inch, 1.4 * inch, 4.8 * inch])
    arch_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), PRIMARY),
        ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
        ('VALIGN', (0, 0), (-1, -1), 'TOP'),
        ('GRID', (0, 0), (-1, -1), 0.5, BORDER_COLOR),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, BG_CARD]),
        ('TOPPADDING', (0, 0), (-1, -1), 4),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
    ]))
    story.append(arch_table)
    story.append(Spacer(1, 10))

    # ==========================================
    # 3. MODALITIES & CLINICAL KNOWLEDGE BASE
    # ==========================================
    story.append(Paragraph("3. Supported Modalities & Clinical Pathology Knowledge Base", h1_style))
    story.append(HRFlowable(width="100%", thickness=1, color=CYAN, spaceAfter=8, spaceBefore=2))

    story.append(Paragraph(
        "Oncovision-XAI provides diagnostic support across 3 distinct radiologic imaging domains comprising 9 target pathology classes:",
        body_style
    ))

    path_data = [
        [Paragraph("Modality", table_cell_header), Paragraph("Target Pathology", table_cell_header), Paragraph("Classes", table_cell_header), Paragraph("Radiological Hallmarks & Pathophysiology", table_cell_header)],
        [
            Paragraph("<b>Brain MRI</b><br/><font color='#64748b' size=7>Intracranial Neoplasm</font>", table_cell),
            Paragraph("Brain Tumors & Neoplastic Staging", table_cell),
            Paragraph("4 Classes:<br/>&bull; <code>glioma</code><br/>&bull; <code>meningioma</code><br/>&bull; <code>pituitary</code><br/>&bull; <code>notumor</code>", table_cell),
            Paragraph("<b>Glioma:</b> Infiltrative borders, vasogenic edema, mass effect.<br/><b>Meningioma:</b> Extra-axial dural tail sign, uniform enhancement.<br/><b>Pituitary:</b> Sellar remodeling, suprasellar extension, optic compression.<br/><b>Normal:</b> Symmetric parenchyma, age-appropriate sulci.", table_cell),
        ],
        [
            Paragraph("<b>Chest CT</b><br/><font color='#64748b' size=7>Thoracic Cavity</font>", table_cell),
            Paragraph("Lung Carcinoma Screening", table_cell),
            Paragraph("3 Classes:<br/>&bull; <code>benign</code><br/>&bull; <code>malignant</code><br/>&bull; <code>normal</code>", table_cell),
            Paragraph("<b>Malignant:</b> Spiculated/lobulated borders, pleural indentation, GGO.<br/><b>Benign:</b> Circumscribed smooth margins, dense central calcification.<br/><b>Normal:</b> Clean lung fields with regular vascular branching tapering to pleura.", table_cell),
        ],
        [
            Paragraph("<b>Chest X-Ray</b><br/><font color='#64748b' size=7>Radiography</font>", table_cell),
            Paragraph("Acute Pneumonia Detection", table_cell),
            Paragraph("2 Classes:<br/>&bull; <code>NORMAL</code><br/>&bull; <code>PNEUMONIA</code>", table_cell),
            Paragraph("<b>Pneumonia:</b> Alveolar consolidation, air bronchograms, silhouette sign obscuring diaphragmatic or heart margins.<br/><b>Normal:</b> CTR &lt; 0.50, sharp costophrenic angles, clear parenchyma.", table_cell),
        ],
    ]
    path_table = Table(path_data, colWidths=[1.1 * inch, 1.4 * inch, 1.3 * inch, 3.7 * inch])
    path_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), PRIMARY),
        ('VALIGN', (0, 0), (-1, -1), 'TOP'),
        ('GRID', (0, 0), (-1, -1), 0.5, BORDER_COLOR),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, BG_CARD]),
        ('TOPPADDING', (0, 0), (-1, -1), 5),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 5),
    ]))
    story.append(path_table)
    story.append(Spacer(1, 10))

    # Page Break for Chapter 4
    story.append(PageBreak())

    # ==========================================
    # 4. DEEP LEARNING ARCHITECTURES & TRAINING
    # ==========================================
    story.append(Paragraph("4. Deep Learning Architectures & Cost-Sensitive Optimization", h1_style))
    story.append(HRFlowable(width="100%", thickness=1, color=CYAN, spaceAfter=8, spaceBefore=2))

    story.append(Paragraph("4.1. Neural Network Backbones", h2_style))
    story.append(Paragraph(
        "The model factory (<code>models.py</code>) supports multiple deep learning backbones tailored to different deployment environments:",
        body_style
    ))
    story.append(Paragraph("&bull; <b>ResNet-18 (Clinical Production Backbone):</b> 18 residual layers with identity shortcut connections. Provides superior feature representation while maintaining real-time inference latency (&lt; 20 ms on CPU).", bullet_style))
    story.append(Paragraph("&bull; <b>ResNet-50:</b> 50-layer deep architecture featuring bottleneck blocks (1&times;1, 3&times;3, 1&times;1 convolutions) for complex multi-scale feature hierarchies.", bullet_style))
    story.append(Paragraph("&bull; <b>MedicalCNN:</b> Custom 4-stage convolutional neural network with LeakyReLU activations (&alpha; = 0.1), 2D Batch Normalization, and Spatial Dropout (p = 0.3) for zero-dependency edge hardware deployment.", bullet_style))

    story.append(Paragraph("4.2. Class-Weighted Loss Formulation", h2_style))
    story.append(Paragraph(
        "Medical screening datasets frequently display high class imbalance. To eliminate majority-class bias, "
        "Oncovision-XAI computes inverse frequency class weights:",
        body_style
    ))
    
    # Formula box
    math_box1 = [
        [Paragraph(
            "<b>Inverse Class Frequency Weight:</b> &nbsp;&nbsp;&nbsp;&nbsp; "
            "<i>w<sub>c</sub> = N / (K &middot; N<sub>c</sub>)</i><br/>"
            "<b>Class-Weighted Cross-Entropy Loss:</b> &nbsp;&nbsp;&nbsp;&nbsp; "
            "<i>L<sub>CWCE</sub> = &minus; &sum;<sub>c=1</sub><sup>K</sup> w<sub>c</sub> &middot; y<sub>c</sub> &middot; log(p&#770;<sub>c</sub>)</i>",
            ParagraphStyle("MathBox", parent=code_style, fontSize=9, leading=14, textColor=PRIMARY)
        )]
    ]
    math_table1 = Table(math_box1, colWidths=[7.5 * inch])
    math_table1.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), CYAN_LIGHT),
        ('LEFTPADDING', (0, 0), (-1, -1), 14),
        ('RIGHTPADDING', (0, 0), (-1, -1), 14),
        ('TOPPADDING', (0, 0), (-1, -1), 8),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 8),
        ('BOX', (0, 0), (-1, -1), 1, CYAN),
    ]))
    story.append(math_table1)
    story.append(Spacer(1, 10))

    # ==========================================
    # 5. EXPLAINABLE AI (GRAD-CAM) MATHEMATICS
    # ==========================================
    story.append(Paragraph("5. Explainable AI: Grad-CAM Mathematical Formulation", h1_style))
    story.append(HRFlowable(width="100%", thickness=1, color=CYAN, spaceAfter=8, spaceBefore=2))

    story.append(Paragraph(
        "To provide interpretable visual evidence, Oncovision-XAI employs <b>Gradient-weighted Class Activation Mapping (Grad-CAM)</b> "
        "targeting the final convolutional feature extractor (<code>layer4[1].conv2</code> in ResNet-18):",
        body_style
    ))

    gradcam_box = [
        [Paragraph(
            "<b>1. Neuron Importance Weights (&alpha;<sub>k</sub><sup>c</sup>):</b><br/>"
            "&nbsp;&nbsp;&nbsp;&nbsp;<i>&alpha;<sub>k</sub><sup>c</sup> = (1 / Z) &sum;<sub>i</sub> &sum;<sub>j</sub> (&part; y<sup>c</sup> / &part; A<sub>i,j</sub><sup>k</sup>)</i><br/>"
            "where <i>Z = U &times; V</i> is the spatial area of feature map <i>A<sup>k</sup></i>, and <i>y<sup>c</sup></i> is the unnormalized logit for class <i>c</i>.<br/><br/>"
            "<b>2. Rectified Activation Localization Map (L<sub>Grad-CAM</sub><sup>c</sup>):</b><br/>"
            "&nbsp;&nbsp;&nbsp;&nbsp;<i>L<sub>Grad-CAM</sub><sup>c</sup> = ReLU( &sum;<sub>k</sub> &alpha;<sub>k</sub><sup>c</sup> &middot; A<sup>k</sup> )</i><br/>"
            "The <i>ReLU</i> operation isolates features that have a strictly positive influence on class <i>c</i>.<br/><br/>"
            "<b>3. Bilinear Normalization & Colormap Blending:</b><br/>"
            "&nbsp;&nbsp;&nbsp;&nbsp;<i>I<sub>overlay</sub> = &alpha; &middot; H<sub>color</sub> + (1 &minus; &alpha;) &middot; I<sub>scan</sub></i><br/>"
            "where &alpha; &isin; [0.2, 0.9] is the transparency coefficient, and <i>H<sub>color</sub></i> is the colormap tensor (JET, TURBO, VIRIDIS).",
            ParagraphStyle("GradCAMBox", parent=code_style, fontSize=8.5, leading=13, textColor=PRIMARY)
        )]
    ]
    gradcam_table = Table(gradcam_box, colWidths=[7.5 * inch])
    gradcam_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), BG_CARD),
        ('LEFTPADDING', (0, 0), (-1, -1), 14),
        ('RIGHTPADDING', (0, 0), (-1, -1), 14),
        ('TOPPADDING', (0, 0), (-1, -1), 8),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 8),
        ('BOX', (0, 0), (-1, -1), 1, BORDER_COLOR),
    ]))
    story.append(gradcam_table)
    story.append(Spacer(1, 10))

    # ==========================================
    # 6. CLINICAL SAFETY & THE VITAL F2-SCORE
    # ==========================================
    story.append(Paragraph("6. Clinical Safety Threshold & The Vital Role of the F2-Score", h1_style))
    story.append(HRFlowable(width="100%", thickness=1, color=CYAN, spaceAfter=8, spaceBefore=2))

    story.append(Paragraph(
        "In traditional machine learning, standard accuracy or standard F1-score gives equal balance to Precision and Recall. "
        "In clinical diagnostic screening, however, <b>missing a true positive case (False Negative) can be fatal</b>. "
        "The <b>F2-Score</b> weights recall twice as heavily as precision to strictly penalize missed abnormalities:",
        body_style
    ))

    f2_box = [
        [Paragraph(
            "<b>General F<sub>&beta;</sub>-Measure:</b> &nbsp;&nbsp;&nbsp;&nbsp; "
            "<i>F<sub>&beta;</sub> = (1 + &beta;<sup>2</sup>) &middot; (Precision &middot; Recall) / (&beta;<sup>2</sup> &middot; Precision + Recall)</i><br/>"
            "<b>Clinical F<sub>2</sub>-Score (&beta; = 2):</b> &nbsp;&nbsp;&nbsp;&nbsp; "
            "<b><i>F<sub>2</sub> = 5 &middot; (Precision &middot; Recall) / (4 &middot; Precision + Recall)</i></b>",
            ParagraphStyle("F2Box", parent=code_style, fontSize=9, leading=14, textColor=SUCCESS_COLOR)
        )]
    ]
    f2_table = Table(f2_box, colWidths=[7.5 * inch])
    f2_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor("#f0fdf4")),
        ('LEFTPADDING', (0, 0), (-1, -1), 14),
        ('RIGHTPADDING', (0, 0), (-1, -1), 14),
        ('TOPPADDING', (0, 0), (-1, -1), 8),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 8),
        ('BOX', (0, 0), (-1, -1), 1, SUCCESS_COLOR),
    ]))
    story.append(f2_table)
    story.append(Spacer(1, 10))

    # ==========================================
    # 7. QUANTITATIVE BENCHMARKS TABLE
    # ==========================================
    story.append(Paragraph("7. Quantitative Model Benchmarks on Held-Out Test Splits", h1_style))
    story.append(HRFlowable(width="100%", thickness=1, color=CYAN, spaceAfter=8, spaceBefore=2))

    benchmark_data = [
        [Paragraph("Modality", table_cell_header), Paragraph("Architecture", table_cell_header), Paragraph("Test Scans", table_cell_header), Paragraph("Test Acc", table_cell_header), Paragraph("Precision", table_cell_header), Paragraph("Sensitivity (Recall)", table_cell_header), Paragraph("Macro F1", table_cell_header), Paragraph("Macro F2", table_cell_header)],
        [Paragraph("<b>Brain MRI</b>", table_cell_bold), Paragraph("ResNet-18", table_cell), Paragraph("1,600", table_cell), Paragraph("<b>91.81%</b>", table_cell), Paragraph("92.45%", table_cell), Paragraph("91.81%", table_cell), Paragraph("<b>91.62%</b>", table_cell), Paragraph("<font color='#059669'><b>91.94%</b></font>", table_cell)],
        [Paragraph("<b>Chest CT</b>", table_cell_bold), Paragraph("ResNet-18", table_cell), Paragraph("164", table_cell), Paragraph("<b>93.90%</b>", table_cell), Paragraph("95.37%", table_cell), Paragraph("82.94%", table_cell), Paragraph("<b>86.20%</b>", table_cell), Paragraph("<font color='#059669'><b>85.16%</b></font>", table_cell)],
        [Paragraph("<b>Chest X-Ray</b>", table_cell_bold), Paragraph("ResNet-18", table_cell), Paragraph("624", table_cell), Paragraph("<b>89.58%</b>", table_cell), Paragraph("92.05%", table_cell), Paragraph("86.45%", table_cell), Paragraph("<b>88.21%</b>", table_cell), Paragraph("<font color='#059669'><b>87.52%</b></font>", table_cell)],
    ]
    benchmark_table = Table(benchmark_data, colWidths=[1.1 * inch, 0.9 * inch, 0.7 * inch, 0.8 * inch, 0.8 * inch, 1.2 * inch, 0.9 * inch, 1.1 * inch])
    benchmark_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), PRIMARY),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('GRID', (0, 0), (-1, -1), 0.5, BORDER_COLOR),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, BG_CARD]),
        ('TOPPADDING', (0, 0), (-1, -1), 5),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 5),
    ]))
    story.append(benchmark_table)
    story.append(Spacer(1, 10))

    # Page Break for Execution & Architecture
    story.append(PageBreak())

    # ==========================================
    # 8. INTERACTIVE STUDIO UI & PDF ENGINE
    # ==========================================
    story.append(Paragraph("8. Interactive Diagnostics Studio & PDF Reporting Engine", h1_style))
    story.append(HRFlowable(width="100%", thickness=1, color=CYAN, spaceAfter=8, spaceBefore=2))

    story.append(Paragraph(
        "The web-based dashboard (<code>app.py</code>) provides an interactive clinical workstation designed for radiologists and oncologists:",
        body_style
    ))
    story.append(Paragraph("&bull; <b>Obsidian & Medical Cyan Design System:</b> Calibrated dark console theme conforming to medical display standards.", bullet_style))
    story.append(Paragraph("&bull; <b>Active AI Diagnostic Engine HUD:</b> Displays model architecture, active target modality, class taxonomy, and hardware acceleration status (CUDA / CPU).", bullet_style))
    story.append(Paragraph("&bull; <b>4-Panel Synchronized Visualizer:</b> Original scan, isolated Grad-CAM heatmap, transparent overlay slider, and softmax probability distribution bars.", bullet_style))
    story.append(Paragraph("&bull; <b>Automated PDF Diagnostic Report Compiler:</b> 1-click export generating formal medical documentation with embedded visual evidence and test set performance matrices.", bullet_style))
    story.append(Spacer(1, 10))

    # ==========================================
    # 9. CLI EXECUTION & WORKFLOW GUIDE
    # ==========================================
    story.append(Paragraph("9. End-to-End CLI Execution & Operation Guide", h1_style))
    story.append(HRFlowable(width="100%", thickness=1, color=CYAN, spaceAfter=8, spaceBefore=2))

    story.append(Paragraph("All commands should be executed from the project directory:", body_style))
    story.append(Paragraph("<code>cd \"c:\\Users\\HP\\Downloads\\ML package\\ML package\"</code>", code_style))
    story.append(Spacer(1, 6))

    cli_data = [
        [Paragraph("Clinical Task", table_cell_header), Paragraph("Target Script", table_cell_header), Paragraph("Command Line Execution", table_cell_header)],
        [Paragraph("<b>Launch Studio UI</b>", table_cell_bold), Paragraph("<code>app.py</code>", table_cell), Paragraph("<code>streamlit run app.py</code> (Open http://localhost:8501)", code_style)],
        [Paragraph("<b>System Diagnostics</b>", table_cell_bold), Paragraph("<code>check_app.py</code>", table_cell), Paragraph("<code>python check_app.py</code>", code_style)],
        [Paragraph("<b>Data Preprocessing</b>", table_cell_bold), Paragraph("<code>preprocess.py</code>", table_cell), Paragraph("<code>python preprocess.py --dataset all</code>", code_style)],
        [Paragraph("<b>Model Training (MRI)</b>", table_cell_bold), Paragraph("<code>train.py</code>", table_cell), Paragraph("<code>python train.py --dataset mri --epochs 10 --batch_size 32</code>", code_style)],
        [Paragraph("<b>Model Training (CT)</b>", table_cell_bold), Paragraph("<code>train_ct.py</code>", table_cell), Paragraph("<code>python train_ct.py --epochs 10 --batch_size 32</code>", code_style)],
        [Paragraph("<b>Model Training (X-Ray)</b>", table_cell_bold), Paragraph("<code>train_xray.py</code>", table_cell), Paragraph("<code>python train_xray.py --epochs 10 --batch_size 32</code>", code_style)],
        [Paragraph("<b>Test Set Evaluation</b>", table_cell_bold), Paragraph("<code>evaluate.py</code>", table_cell), Paragraph("<code>python evaluate.py --checkpoint checkpoints/mri/best_model.pth --modality mri</code>", code_style)],
        [Paragraph("<b>Single Scan Inference</b>", table_cell_bold), Paragraph("<code>predict.py</code>", table_cell), Paragraph("<code>python predict.py --image \"dataset/PREPROCESSED/mri/test/pituitary/Te-pi_1.jpg\" --checkpoint \"checkpoints/mri/best_model.pth\"</code>", code_style)],
    ]
    cli_table = Table(cli_data, colWidths=[1.5 * inch, 1.2 * inch, 4.8 * inch])
    cli_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), PRIMARY),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('GRID', (0, 0), (-1, -1), 0.5, BORDER_COLOR),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, BG_CARD]),
        ('TOPPADDING', (0, 0), (-1, -1), 4),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
    ]))
    story.append(cli_table)
    story.append(Spacer(1, 14))

    # ==========================================
    # 10. ETHICAL & REGULATORY DISCLAIMER
    # ==========================================
    story.append(Paragraph("10. Regulatory, Privacy, and Ethical Disclaimers", h1_style))
    story.append(HRFlowable(width="100%", thickness=1, color=CYAN, spaceAfter=8, spaceBefore=2))

    warn_box = [
        [Paragraph(
            "<b>MANDATORY CLINICAL & REGULATORY NOTICE:</b><br/>"
            "This software is an academic and clinical research prototype developed exclusively for experimental evaluation "
            "of interpretability and deep learning algorithms in medical imaging diagnostics. It is <b>NOT</b> an FDA 510(k), "
            "CE-IVD, or PMDA cleared medical device and must <b>NOT</b> be utilized as an autonomous diagnostic authority.<br/><br/>"
            "&bull; <b>Physician Oversight:</b> All neural network predictions, Grad-CAM heatmaps, probability scores, and generated PDF reports "
            "must be independently reviewed and validated by a licensed physician or radiologist prior to clinical action.<br/>"
            "&bull; <b>Interpretability Limits:</b> Grad-CAM heatmaps reflect feature attribution and gradient concentration; they do not "
            "represent exact surgical resection margins or microscopic tumor boundaries.<br/>"
            "&bull; <b>Data Privacy:</b> All scans uploaded or processed must comply with HIPAA Safe Harbor and GDPR standards, with all "
            "Protected Health Information (PHI) fully de-identified.",
            ParagraphStyle("WarnBox", parent=body_style, fontSize=8, leading=12, textColor=TEXT_WARN)
        )]
    ]
    warn_table = Table(warn_box, colWidths=[7.5 * inch])
    warn_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), BG_WARN),
        ('LEFTPADDING', (0, 0), (-1, -1), 14),
        ('RIGHTPADDING', (0, 0), (-1, -1), 14),
        ('TOPPADDING', (0, 0), (-1, -1), 8),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 8),
        ('BOX', (0, 0), (-1, -1), 1.5, colors.HexColor("#ef4444")),
    ]))
    story.append(warn_table)

    # Build the document
    primary_target = Path(output_paths[0])
    primary_target.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(primary_target),
        pagesize=letter,
        leftMargin=36,
        rightMargin=36,
        topMargin=36,
        bottomMargin=42,
    )
    doc.build(story, canvasmaker=NumberedCanvas)
    print(f"Successfully generated: {primary_target} ({primary_target.stat().st_size} bytes)")

    import shutil
    for extra in output_paths[1:]:
        extra_path = Path(extra)
        extra_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(primary_target, extra_path)
        print(f"Copied to: {extra_path} ({extra_path.stat().st_size} bytes)")


if __name__ == "__main__":
    targets = [
        Path("c:/Users/HP/Downloads/Oncovision_XAI_Documentation.pdf"),
        Path("c:/Users/HP/Downloads/ML package/ML package/Oncovision_XAI_Documentation.pdf"),
    ]
    build_pdf(targets)
