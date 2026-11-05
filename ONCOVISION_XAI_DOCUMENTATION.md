# Oncovision-XAI: Clinical Medical Imaging Diagnostics Studio with Explainable AI

> **System Motto:** *“Transparency in Diagnostics: Making AI Decisions Easier to Understand and Evaluate.”*  
> **Domain Classification:** Deep Learning • Computer Vision • Explainable AI (XAI) • Clinical Decision Support Systems (CDSS) • Oncology & Pulmonology  
> **Target Scans:** Brain MRI (Tumor Staging) • Chest CT (Lung Carcinoma) • Chest X-Ray (Acute Pneumonia)

---

## 1. Executive Summary & Clinical Rationale

Medical image interpretation is among the most cognitively demanding tasks in clinical practice. While modern deep convolutional neural networks (CNNs) achieve state-of-the-art diagnostic accuracy, their clinical adoption has been heavily impeded by the **“Black-Box Problem”**: opaque networks provide diagnostic label probabilities without explaining the underlying anatomical evidence.

In oncology and pulmonary diagnostics, this lack of transparency introduces two existential clinical risks:
1. **The Cost Asymmetry of Errors:** A False Positive leads to secondary confirmatory testing, whereas a **False Negative** (missing a malignant lung nodule or an aggressive glioblastoma) can be fatal. Standard accuracy metrics fail to highlight these rare but critical oversights.
2. **Context-Blind Correlations:** Deep models can overfit to peripheral artifacts (e.g., scanner markers, contrast dye borders, or patient posture) rather than genuine pathology.

**Oncovision-XAI** resolves these challenges by bridging deep learning with **Explainable AI (Grad-CAM)**, **class-weighted cost-sensitive learning**, **F2-Score optimization**, **confidence-based automated triage alerts**, and **audit-ready clinical PDF report compilation**.

```text
[ Raw Medical Scan Ingestion (PNG, JPEG, JPG, DICOM) ]
                     │
                     ▼
[ 3-Stage Normalization (RGB standardize, 0.5% Autocontrast, 224x224 Lanczos) ]
                     │
                     ▼
[ Deep Learning Inference Backbone (ResNet-18 / ResNet-50 / Custom CNN) ]
        │                                           │
        ▼                                           ▼
[ Score & Confidence Analysis ]             [ Explainable AI (Grad-CAM Engine) ]
   - Softmax Distribution                      - Final Conv Layer Gradients
   - Review Threshold Checking                 - ReLU Positive Activation Map
   - Human Triage Safety Flag                  - Bilinear Scaling & Colormap Overlay
        │                                           │
        └─────────────────────┬─────────────────────┘
                              ▼
        [ 4-Panel Clinical Interactive Studio UI (Streamlit) ]
                              │
                              ▼
        [ Automated Clinical Diagnostic PDF Report (ReportLab) ]
```

---

## 2. Supported Imaging Modalities & Pathology Knowledge Base

Oncovision-XAI is calibrated across three distinct radiologic modalities, encompassing 9 clinical diagnostic classes:

| Modality | Target Condition | Target Classes | Normal Tissue Class | Input Resampling |
| :--- | :--- | :--- | :--- | :--- |
| **Brain MRI** | Intracranial Neoplasms | Glioma, Meningioma, Pituitary | `notumor` (Normal Brain) | 224x224x3 (RGB) |
| **Chest CT** | Bronchogenic Carcinoma | Malignant Carcinoma, Benign Nodule | `normal` (Healthy Parenchyma) | 224x224x3 (RGB) |
| **Chest X-Ray**| Pulmonary Consolidation | Acute Pneumonia | `NORMAL` (Clear Lung Fields) | 224x224x3 (RGB) |

### 2.1. Brain MRI (Intracranial Neoplasms)
* **Glioma:** Infiltrative intra-axial neuroepithelial malignancy originating from glial cells (astrocytomas, oligodendrogliomas, glioblastoma multiforme). Characterized by indistinct infiltrative borders, perifocal vasogenic edema, and mass effect.
* **Meningioma:** Extra-axial, typically benign, slow-growing tumors arising from arachnoid cap cells of the meninges. Radiologically presents with sharp extra-axial margins, prominent dural tail sign, and homogeneous enhancement.
* **Pituitary Adenoma:** Benign neoplasms originating from the anterior pituitary gland within the sella turcica. Causes sellar enlargement, suprasellar extension, and compression of the optic chiasm.
* **No Tumor / Normal:** Symmetric cerebral hemispheres with age-appropriate sulcal patterns, well-defined ventricles, and no abnormal focal contrast uptake.

### 2.2. Chest CT (Lung Cancer Screening)
* **Malignant Carcinoma:** Primary bronchogenic carcinomas (adenocarcinoma, squamous cell, small cell). Displays irregular, lobulated, or spiculated borders, pleural indentation, and solid or ground-glass opacities (GGO).
* **Benign Nodule:** Well-circumscribed granulomas, hamartomas, or post-infectious scars characterized by smooth, non-spiculated borders and central calcifications.
* **Normal CT:** Clear lung parenchyma with intact vascular branching tapering toward the pleura and no pulmonary nodules or lymphadenopathy.

### 2.3. Chest X-Ray Radiographs (Acute Pneumonia Detection)
* **Acute Pneumonia:** Microbial infection of pulmonary alveoli leading to exudative consolidation, air bronchograms, and silhouette signs obscuring diaphramatic or cardiac borders.
* **Normal Radiograph:** Crisp cardiothoracic ratio (< 0.50), clear costophrenic angles, and symmetric radiolucency throughout both hemithoraces.

---

## 3. Preprocessing & Normalization Pipeline

Raw medical imaging archives contain wide variations in dynamic range, bit depth, and aspect ratios. The ingestion module (`preprocess.py`) executes a three-stage standardization protocol:

1. **Channel Standardization:**
   Converts single-channel grayscale or 4-channel RGBA scans into standardized 3-channel RGB:
   `I_RGB = [I_gray, I_gray, I_gray]` if channels = 1.
2. **Dynamic Range Contrast Stretching:**
   Applies adaptive autocontrast with a 0.5% histogram cutoff to equalize low-contrast CT and X-ray exposures across different scanner manufacturers.
3. **High-Fidelity Resampling:**
   Resizes images to 224x224 pixels using Lanczos-windowed sinc interpolation (a = 3) to preserve subtle microcalcifications and parenchymal texture without aliasing artifacts.

---

## 4. Model Architectures & Training Optimization

### 4.1. Neural Network Backbones
The framework provides modular backbones via `models.py`:
* **ResNet-18 (Default Clinical Production):** 18-layer residual network with skip connections that eliminate vanishing gradients while maintaining low computational overhead (< 15 ms inference on CPU).
* **ResNet-50:** Deeper residual network featuring 3-layer bottleneck blocks for subtle high-resolution multi-scale feature extraction.
* **MedicalCNN:** Custom 4-stage convolutional neural network built from scratch with LeakyReLU activations (negative slope = 0.1), BatchNorm, and Spatial Dropout for edge devices with no external weight dependencies.

### 4.2. Class-Imbalance Handling via Cost-Sensitive Weighting
Medical datasets exhibit severe natural skew (e.g., fewer benign CT nodules than malignant cases). To prevent the model from biasing toward majority classes, Oncovision-XAI computes inverse-frequency loss weights:

$$w_c = \frac{N}{K \cdot N_c}$$

where $N$ is the total number of training samples, $K$ is the number of classes, and $N_c$ is the count of samples in class $c$. The model optimizes class-weighted cross-entropy loss:

$$\mathcal{L}_{\text{CWCE}} = - \sum_{c=1}^K w_c \cdot y_c \log(\hat{y}_c)$$

### 4.3. Optimization Schedule
* **Optimizer:** AdamW with decoupled weight decay ($\lambda = 10^{-3}$) to mitigate overfitting on small medical cohorts.
* **Learning Rate Schedule:** Cosine Annealing learning rate schedule without restarts ($\eta_{\max} = 10^{-4}$, $\eta_{\min} = 10^{-6}$, $T_{\max} = 10$).

---

## 5. Explainable AI: Grad-CAM Mathematical Formulation

Gradient-weighted Class Activation Mapping (Grad-CAM) computes visual explanations by utilizing the gradients flowing into the final convolutional layer of the network (`model.layer4` in ResNet-18).

### Step 1: Neuron Importance Weight Calculation
The importance weight $\alpha_k^c$ for each feature map $k$ with respect to class score $y^c$ is computed via global average pooling of spatial gradients:

$$\alpha_k^c = \frac{1}{Z} \sum_{i=1}^U \sum_{j=1}^V \frac{\partial y^c}{\partial A_{i,j}^k}$$

where $Z = U \times V$ represents the spatial dimensions of the feature map ($7 \times 7$ for ResNet-18 with $224 \times 224$ input), and $A_{i,j}^k$ is the activation at spatial position $(i, j)$ in channel $k$.

### Step 2: Rectified Linear Combination
The coarse 2D heat localization map $L_{\text{Grad-CAM}}^c$ is computed as the positive linear combination of forward activation maps:

$$L_{\text{Grad-CAM}}^c = \text{ReLU}\left(\sum_{k=1}^C \alpha_k^c A^k\right)$$

Applying the $\text{ReLU}$ function ensures the visualization captures features that **positively correlate** with class $c$, filtering out negative features that belong to other diagnostic categories.

### Step 3: Bilinear Upsampling & Colormap Blending
The coarse activation map is bilinearly upsampled to the original input resolution ($224 \times 224$), normalized to $[0, 1]$, and colorized using radiological colormaps (JET, TURBO, VIRIDIS, INFERNO):

$$\mathbf{I}_{\text{overlay}} = \alpha \cdot \mathbf{H}_{\text{color}} + (1 - \alpha) \cdot \mathbf{I}_{\text{proc}}$$

where $\alpha \in [0.2, 0.9]$ is the user-tunable alpha transparency parameter.

---

## 6. Clinical Safety Threshold & Why the F2-Score is Vital

### 6.1. The Critical Role of the F2-Score
Standard accuracy and standard $F_1$-score give equal weight to Precision and Recall. In clinical screening, missing an actual malignancy (**False Negative**) is catastrophic, whereas a false alarm (**False Positive**) is resolved by standard follow-up imaging.

To align model evaluation with medical ethics, Oncovision-XAI evaluates models using the **$F_2$-Score**, which places **twice the weight on recall** relative to precision:

$$F_2 = \frac{5 \cdot \text{Precision} \cdot \text{Recall}}{4 \cdot \text{Precision} + \text{Recall}}$$

A model with $98\%$ precision but only $80\%$ recall yields an $F_1$ of $88.1\%$, but an $F_2$ of only **$83.0\%$**, directly penalizing the omitted cases.

### 6.2. Confidence-Based Triage Review Flag
In the Studio dashboard, clinicians can set a **Clinical Review Threshold** ($\tau$, default: $85.0\%$). When the predicted class probability falls below $\tau$:

$$\max_{c} P(y=c \mid \mathbf{x}) < \tau$$

The system triggers an automated clinical triage warning:
> **⚠️ [HUMAN RADIOLOGICAL REVIEW REQUIRED]** Model confidence falls below the safety review threshold. Case prioritized for senior consultant review.

---

## 7. Model Benchmarks on Held-Out Test Splits

| Modality | Architecture | Test Set Size | Accuracy | Macro Precision | Macro Sensitivity (Recall) | Macro F1-Score | Macro F2-Score |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Brain MRI** | ResNet-18 | 1,600 scans | **91.81%** | 92.45% | 91.81% | **91.62%** | **91.94%** |
| **Chest CT** | ResNet-18 | 164 scans | **93.90%** | 95.37% | 82.94% | **86.20%** | **85.16%** |
| **Chest X-Ray**| ResNet-18 | 624 scans | **89.58%** | 92.05% | 86.45% | **88.21%** | **87.52%** |

*Clinical Highlights:*
* In **Chest CT**, Malignant Carcinoma Recall achieved **$98.8\%$** (83 of 84 malignant test scans correctly detected).
* In **Brain MRI**, Pituitary Adenoma classification achieved an $F_1$-score of **$97.5\%$**.
* In **Chest X-Ray**, Pneumonia Sensitivity reached **$99.0\%$** (only 4 false negatives out of 390 active pneumonia cases).

---

## 8. Interactive Studio UI Design System

The web dashboard (`app.py`) is styled using a custom Obsidian & Medical Cyan design system matching modern radiological diagnostic consoles:

* **Theme Architecture:** Base dark theme (`.streamlit/config.toml`) with deep obsidian backgrounds (`#0b1120`, `#0c1427`) and clinical cyan accents (`#0284c7`, `#38bdf8`).
* **Active AI Engine HUD:** Real-time glass card displaying model backbone, modality target, active class taxonomy, and hardware acceleration status (`CUDA` or `CPU`).
* **4-Panel Side-by-Side Visualizer:**
  1. *Panel 1:* Original normalized scan.
  2. *Panel 2:* Grad-CAM activation heatmap showing isolated gradient clusters.
  3. *Panel 3:* Blended heatmap overlay with dynamic transparency slider.
  4. *Panel 4:* Softmax class probability distribution bars with latency metrics.
* **Clinical Pathology Report Card:** Real-time radiological hallmarks, biological pathophysiology, severity tier badge, typical patient symptoms, and recommended next diagnostic steps.
* **1-Click Clinical PDF Export:** Generates an audit-ready, diagnostic report with side-by-side evidence images and benchmark data.

---

## 9. Automated PDF Diagnostic Report Generator

Implemented in `report_generator.py` using ReportLab, the PDF compiler outputs formal medical documents structured for electronic health record (EHR) archiving:
* **Unique Report Identifier** (e.g., `CLIN-MRI-849201`) and timestamp.
* **Patient & Inference Metadata:** Modality, architecture, confidence percentage, and inference latency.
* **Triage Assessment:** Color-coded clinical review banner.
* **Visual Evidence Grid:** High-resolution side-by-side embedded images of original scan, Grad-CAM heatmap, and overlay.
* **Pathology & Recommended Steps:** Full clinical characterization and next clinical actions.
* **Held-Out Test Benchmark Table:** Accuracy, Precision, Recall, F1, and F2 scores.
* **Regulatory Disclaimer:** Research prototype notice.

---

## 10. Repository File Structure

```text
Oncovision-XAI/
├── .streamlit/
│   └── config.toml             # Theme settings (dark base, medical cyan primary)
├── app.py                      # Interactive Streamlit Web Diagnostics Studio
├── clinical_knowledge.py       # Clinical pathology & radiology hallmark database
├── gradcam.py                  # PyTorch Grad-CAM explanation engine
├── report_generator.py         # Automated clinical PDF report compiler
├── preprocess.py               # 3-channel auto-contrast image preprocessing pipeline
├── dataset.py                  # PyTorch Dataset, DataLoaders, & class weighting
├── models.py                   # ResNet-18, ResNet-50, & Custom Medical CNN
├── train_utils.py              # Training loops, validation, evaluation, plotting
├── train.py                    # Unified training pipeline runner
├── train_ct.py                 # Standalone CT training script
├── train_mri.py                # Standalone MRI training script
├── train_xray.py               # Standalone X-Ray training script
├── evaluate.py                 # Test set evaluation & metric reporting script
├── predict.py                  # Single-scan command-line inference script
├── check_app.py                # System health check & checkpoint verifier
├── requirements.txt            # Python dependencies
│
├── dataset/
│   ├── RAW/                    # Original raw datasets (archive.zip source)
│   └── PREPROCESSED/           # Normalized 224x224 RGB datasets with splits
│       ├── ct/                 # train, val, test (benign, malignant, normal)
│       ├── mri/                # train, val, test (glioma, meningioma, notumor, pituitary)
│       └── xray/               # train, val, test (NORMAL, PNEUMONIA)
│
└── checkpoints/                # Model weights, learning curves, & metric logs
    ├── ct/                     # best_model.pth, metrics.json, curves.png, cm.png
    ├── mri/                    # best_model.pth, metrics.json, curves.png, cm.png
    └── xray/                   # best_model.pth, metrics.json, curves.png, cm.png
```

---

## 11. Step-by-Step Execution Guide

All commands must be executed from the project root:
```powershell
cd "c:\Users\HP\Downloads\ML package\ML package"
```

### 11.1. Launching the Interactive Web Studio
```powershell
streamlit run app.py
```
Open **`http://localhost:8501`** in your browser.

### 11.2. Checking System Status
```powershell
python check_app.py
```

### 11.3. Preprocessing Datasets
```powershell
python preprocess.py --dataset all
```

### 11.4. Training Models
```powershell
# Train Brain MRI (4 classes)
python train.py --dataset mri --epochs 10 --batch_size 32

# Train Chest CT (3 classes)
python train_ct.py --epochs 10 --batch_size 32

# Train Chest X-Ray (2 classes)
python train_xray.py --epochs 10 --batch_size 32
```

### 11.5. Model Evaluation
```powershell
python evaluate.py --checkpoint checkpoints/mri/best_model.pth --modality mri
```

### 11.6. CLI Single Image Prediction
```powershell
python predict.py --image "dataset/PREPROCESSED/mri/test/pituitary/Te-pi_1.jpg" --checkpoint "checkpoints/mri/best_model.pth"
```

---

## 12. Regulatory, Privacy, and Ethical Disclaimers

> **DISCLAIMER:** This software is an academic and research prototype developed for educational demonstration and experimental evaluation of interpretability algorithms in medical imaging. It is **not** an FDA or CE-cleared medical device and is **not** intended for autonomous clinical diagnosis or treatment planning. All AI outputs, Grad-CAM heatmaps, and probability scores must be independently reviewed and verified by a licensed medical practitioner.

