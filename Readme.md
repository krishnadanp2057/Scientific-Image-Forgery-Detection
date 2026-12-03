# Scientific Image Forgery Detection and Localization using DINOv2

**Project II – Scientific Image Forgery Detection**

A deep learning-based approach for detecting and localizing potentially manipulated regions in scientific images using a frozen **DINOv2 ViT-B/14 backbone** and an independently implemented **UPerNet-inspired segmentation decoder**.

The project focuses on pixel-level localization of potentially forged regions in scientific images using the RECOD.ai / LUC Scientific Image Forgery Detection dataset.

---

## 1. Project Overview

Scientific image manipulation is a serious concern in the research community. Image duplication, copy-move manipulation, and fabrication of image regions can compromise the reliability and reproducibility of scientific findings.

This project explores a deep learning approach to scientific image forgery detection and localization.

The proposed system uses pretrained visual representations from DINOv2 and a custom segmentation decoder to identify potentially manipulated regions at the pixel level.

### Objectives

- Detect potentially manipulated scientific images.
- Identify and localize suspicious regions at the pixel level.
- Generate probability maps highlighting potentially forged regions.
- Reduce false-positive predictions on authentic images.
- Explore the effectiveness of self-supervised visual representations for scientific image forgery localization.

### Proposed Approach

The system combines:

- **DINOv2 ViT-B/14:** Frozen pretrained feature extractor.
- **Intermediate feature extraction:** Features from multiple transformer blocks.
- **Pyramid Pooling Module (PPM):** Contextual information aggregation.
- **FPN-inspired feature fusion:** Combination of intermediate representations.
- **Custom segmentation decoder:** Pixel-level binary segmentation.
- **Task-specific loss function:** BCE, Dice loss, and false-positive penalty.

---

## 2. Dataset

This project uses the RECOD.ai / LUC Scientific Image Forgery Detection dataset.

**Dataset:** [RECOD.ai – LUC Scientific Image Forgery Detection](https://www.kaggle.com/competitions/recodai-luc-scientific-image-forgery-detection)

The dataset is associated with scientific images from retracted research papers and provides authentic images, forged images, and corresponding forgery masks.

### Dataset Structure

```text
Dataset/
│
├── train_images/
│   ├── authentic/
│   └── forged/
│
├── train_masks/
│
├── supplemental_images/
│
├── supplemental_masks/
│
├── test_images/
│
└── sample_submission.csv
```

### Dataset Statistics

| Category | Number of images |
|---|---:|
| Authentic training images | 2,377 |
| Forged training images | 2,751 |
| Supplemental images | 48 |
| Supplemental masks | 48 |
| Test images | 1 |

The training data includes authentic and forged scientific images.

Authentic images are assigned all-zero ground-truth masks, while forged images use their corresponding binary forgery masks.

### Mask Processing

The dataset contains masks with varying channel dimensions.

To obtain a single binary mask, multiple mask channels are combined using a logical OR operation:

```python
binary_mask = np.any(raw_mask > 0, axis=0)
```

This produces a single-channel mask representing the union of the annotated manipulated regions.

**Important:** Authentic and forged images are treated as separate dataset records. Mask associations are maintained carefully to avoid incorrect matching when image identifiers overlap.

---

## 3. Proposed Architecture

The proposed architecture uses DINOv2 as a frozen feature extractor and a custom UPerNet-inspired decoder for pixel-level segmentation.

### 3.1 Architecture Diagram

```text
                   Input Scientific Image
                            |
                            v
                    Image Preprocessing
                   Resize and Padding
                            |
                            v
                    ImageNet Normalization
                            |
                            v
                     DINOv2 ViT-B/14
                      Frozen Backbone
                            |
                            v
                 Intermediate Feature Extraction
                            |
             +--------------+--------------+
             |              |              |
             v              v              v
          Block 2         Block 5         Block 8        Block 11
             |              |              |              |
             +--------------+--------------+--------------+
                            |
                            v
                   Pyramid Pooling Module
                       (Deepest Feature)
                            |
                            v
                  Multi-Level Feature Fusion
                     (FPN-inspired)
                            |
                            v
                     Bottleneck Layer
                            |
                            v
                      Segmentation Head
                            |
                            v
                       Forgery Logits
                            |
                            v
                         Upsampling
                            |
                            v
                  Forgery Probability Map
                            |
                            v
                    Binary Segmentation
                            |
                            v
                 Localized Suspicious Regions
```

### 3.2 DINOv2 Feature Extractor

The project uses the pretrained DINOv2 ViT-B/14 model.

DINOv2 is a self-supervised Vision Transformer that learns general-purpose visual representations without requiring manually annotated labels during its original pretraining.

In this project, the pretrained backbone is frozen, and intermediate features are extracted from selected transformer blocks.

```python
features = dinov2.get_intermediate_layers(
    images,
    n=[2, 5, 8, 11],
    reshape=True,
    return_class_token=False,
    norm=True
)
```

Each extracted feature map has the following shape:

```text
[B, 768, 37, 37]
```

where `B` represents the batch size.

These intermediate representations are passed to the custom segmentation decoder.

### 3.3 Pyramid Pooling Module

A Pyramid Pooling Module is applied to the deepest transformer feature representation.

The pooling scales used are:

```python
pool_scales = [1, 2, 3, 6]
```

Each pooled representation is projected using a 1 × 1 convolution, followed by Group Normalization and GELU activation.

The pooled features are upsampled and concatenated with the original deepest feature representation.

This module is intended to capture contextual information at multiple pooling scales.

### 3.4 FPN-Inspired Feature Fusion

The intermediate DINOv2 feature maps are projected to a common channel dimension using lateral convolutional layers.

Top-down feature fusion is performed through feature addition and bilinear interpolation.

The resulting feature representations are combined through concatenation and a bottleneck convolution.

This allows the decoder to combine information from different transformer depths.

### 3.5 Segmentation Head

The fused representation is passed through a custom segmentation head consisting of:

- 3 × 3 convolution.
- Group Normalization.
- GELU activation.
- Dropout.
- 1 × 1 convolution for binary segmentation.

The final logits are upsampled to 518 × 518 pixels.

The output represents pixel-level forgery predictions.

### Architecture Note

This is a UPerNet-inspired adaptation, not a canonical multi-resolution UPerNet implementation.

The selected intermediate DINOv2 feature maps have the same spatial resolution of 37 × 37. Therefore, the feature pyramid is constructed through transformer-depth feature fusion rather than conventional multi-resolution encoder stages.

The decoder contains approximately **8.36 million trainable parameters**, while the DINOv2 backbone remains frozen.

---

## 4. Implementation and Modifications

### 4.1 Original Implementation

The DINOv2 + UPerNet-inspired architecture was independently implemented for this project using established concepts from Vision Transformers, Pyramid Pooling Modules, Feature Pyramid Networks, and semantic segmentation architectures.

The decoder was not directly copied from an existing DINOv2 + UPerNet GitHub implementation.

Instead, the architecture and training pipeline were designed and implemented by combining and adapting these established concepts for scientific image forgery localization.

### 4.2 Implementation-Specific Contributions

| Component | Implementation |
|---|---|
| Feature extractor | Pretrained DINOv2 ViT-B/14 |
| Backbone training | Frozen during decoder training |
| Feature extraction | Transformer blocks 2, 5, 8 and 11 |
| Context aggregation | Custom Pyramid Pooling Module |
| Feature fusion | FPN-inspired top-down feature fusion |
| Segmentation decoder | Independently implemented UPerNet-inspired decoder |
| Output layer | Custom binary segmentation head |
| Input resolution | 518 × 518 |
| Normalization | ImageNet normalization |
| Training objective | BCE + Dice + False Positive Penalty |
| Target application | Scientific image forgery localization |

### 4.3 Custom Decoder Development

The decoder was independently implemented to process intermediate representations extracted from DINOv2.

The implementation includes:

1. A Pyramid Pooling Module with pooling scales of 1, 2, 3 and 6.
2. Lateral convolutional projections for intermediate feature representations.
3. FPN-inspired top-down feature fusion.
4. Feature concatenation and bottleneck convolution.
5. A binary segmentation head for pixel-level predictions.

### 4.4 Training Pipeline Modifications

The training pipeline was adapted specifically for scientific image forgery detection.

The following decisions were implemented:

- Authentic images were assigned all-zero ground-truth masks.
- Multi-channel forgery masks were combined into a single binary mask.
- Images were resized while preserving their aspect ratio.
- Images were padded to 518 × 518.
- Masks were resized using nearest-neighbor interpolation.
- ImageNet normalization was applied consistently with the pretrained DINOv2 backbone.
- A false-positive penalty was incorporated into the training objective to discourage predictions on authentic images.

### 4.5 Difference from Existing Research

This project uses established architectural concepts rather than claiming to introduce an entirely new segmentation architecture.

The implementation-specific contribution is the integration and adaptation of frozen DINOv2 intermediate features, Pyramid Pooling, FPN-inspired feature fusion, and a task-specific training pipeline for scientific image forgery localization.

The effectiveness of individual design choices requires further evaluation through controlled comparisons and ablation experiments.

### 4.6 Acknowledgement of Existing Work

The project builds upon the following established research:

- DINOv2 for self-supervised visual representations.
- Pyramid Pooling concepts for contextual feature aggregation.
- Feature Pyramid Networks for feature fusion.
- UPerNet concepts for semantic segmentation.

The pretrained DINOv2 backbone is obtained through its official implementation. The decoder architecture and task-specific training pipeline described in this repository were independently implemented for this project.

No claim is made that the underlying DINOv2, PPM, FPN, or UPerNet concepts were originally introduced by this project.

---

## 5. Data Preprocessing

All images and masks are preprocessed before being passed to the model.

### 5.1 Image Preprocessing

The preprocessing pipeline includes:

1. Loading the original scientific image.
2. Converting the image to RGB.
3. Resizing while preserving the aspect ratio.
4. Padding to a fixed resolution of 518 × 518.
5. Converting the image into a PyTorch tensor.
6. Applying ImageNet normalization.

### 5.2 Mask Preprocessing

The ground-truth masks are processed separately:

1. Loading the corresponding mask.
2. Combining multiple mask channels into one binary mask.
3. Resizing using nearest-neighbor interpolation.
4. Applying the same padding strategy as the image.
5. Converting the result into a binary tensor.

Nearest-neighbor interpolation is used for masks to preserve discrete binary labels.

### 5.3 Image Normalization

The following ImageNet normalization values are used:

```python
mean = [0.485, 0.456, 0.406]
std  = [0.229, 0.224, 0.225]
```

### 5.4 Input Dimensions

| Input | Dimensions |
|---|---|
| RGB image | 3 × 518 × 518 |
| Binary mask | 1 × 518 × 518 |
| DINOv2 feature map | 768 × 37 × 37 |
| Number of extracted feature maps | 4 |

Original images may have different dimensions. They are resized with aspect-ratio preservation and padded to the required input resolution.

---

## 6. Training Methodology

The pretrained DINOv2 backbone is frozen during training. Only the custom segmentation decoder is optimized.

### 6.1 Training Configuration

| Parameter | Value |
|---|---|
| Backbone | DINOv2 ViT-B/14 |
| Decoder | UPerNet-inspired |
| Input resolution | 518 × 518 |
| Feature blocks | [2, 5, 8, 11] |
| Batch size | 2 |
| Number of epochs | 5 |
| Optimizer | AdamW |
| Learning rate | 0.0001 |
| Weight decay | 0.0001 |
| Hardware | NVIDIA T4 GPU |
| Trainable decoder parameters | Approximately 8.36 million |

### 6.2 Loss Function

The training objective combines three loss components.

**1. Binary Cross-Entropy Loss**

Measures pixel-wise classification error between predicted logits and ground-truth masks.

**2. Dice Loss**

Encourages better overlap between predicted and ground-truth manipulated regions.

**3. False Positive Penalty**

Penalizes predicted forgery probabilities on authentic images to reduce false detections.

The overall objective is:

```text
Total Loss = BCE Loss + Dice Loss + 2 × False Positive Penalty
```

The false-positive penalty is calculated using the mean predicted sigmoid probability for images with all-zero ground-truth masks.

---

## 7. Dataset Split

The dataset was divided into training and validation subsets using a group-based splitting strategy based on image case identifiers.

The split was designed to prevent the same case identifier from appearing in both training and validation sets.

### Normalized UPerNet Experiment

| Subset | Number of images |
|---|---:|
| Training | 4,097 |
| Validation | 1,031 |
| Total | 5,128 |

The validation subset contains:

| Category | Number of images |
|---|---:|
| Forged | 551 |
| Authentic | 480 |

The training and validation subsets have no overlapping case identifiers in the recorded experiment.

---

## 8. Experimental Results

The normalized DINOv2 + UPerNet-inspired model was evaluated on the validation dataset.

### 8.1 Training and Validation Loss

| Epoch | Training Loss | Validation Loss |
|---|---:|---:|
| 1 | 0.90666 | 0.82690 |
| 2 | 0.77360 | 0.57201 |
| 3 | 0.53322 | 0.47708 |
| 4 | 0.48848 | 0.45726 |
| 5 | 0.45544 | 0.43235 |

### 8.2 Validation Performance

| Metric | Result |
|---|---:|
| Global Dice Score | 0.6228 |
| Global IoU | 0.4522 |
| Pixel threshold | 0.35 |
| Authentic validation images | 480 |
| Authentic images with false positives | 25 |
| False-positive image rate | 5.21% |
| Mean predicted forged area on authentic images | 0.1510% |

### 8.3 Results Interpretation

The normalized UPerNet-inspired model achieved:

- A global Dice score of 0.6228.
- An IoU of 0.4522.
- A false-positive image rate of 5.21% on authentic validation images.

The results indicate that the model can learn pixel-level localization patterns from the training dataset.

However, further experimentation is required to assess generalization, localization quality, and robustness on unseen scientific image datasets.

These values represent validation performance under the current experimental configuration and should not be interpreted as guaranteed performance on other datasets.

---

## 9. Comparison with the Original CNN Decoder

An earlier experiment used the same type of frozen DINOv2 backbone with a simpler custom CNN decoder.

The following results were recorded:

| Metric | Original CNN | UPerNet-inspired |
|---|---:|---:|
| Global Dice Score | 0.7246 | 0.6228 |
| Global IoU | 0.5682 | 0.4522 |
| False-positive images | 197 | 25 |
| False-positive image rate | 41.04% | 5.21% |
| Mean false-positive area | 0.7053% | 0.1510% |

### Comparison Interpretation

The original CNN decoder achieved higher Dice and IoU scores in its reported experiment.

The normalized UPerNet-inspired decoder produced substantially fewer false positives on authentic validation images.

This suggests a difference in the observed trade-off between forged-region overlap and false-positive behavior.

**Experimental limitation:** The two experiments used similar but not fully verified identical validation splits. Consequently, these results are indicative rather than a controlled architectural comparison.

A fair comparison requires retraining and evaluating both architectures using exactly the same dataset split, preprocessing, threshold selection protocol, and evaluation metrics.

---

## 10. Installation

### 10.1 Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/YOUR_REPOSITORY.git

cd YOUR_REPOSITORY
```

### 10.2 Create a Virtual Environment

```bash
python -m venv .venv
```

Activate the environment.

**macOS / Linux**

```bash
source .venv/bin/activate
```

**Windows**

```bash
.venv\Scripts\activate
```

### 10.3 Install Dependencies

```bash
pip install torch torchvision
pip install streamlit numpy pillow opencv-python
pip install kagglehub
```

Install any additional dependencies required by the notebook and application.

---

## 11. Downloading the Dataset

The dataset can be downloaded using KaggleHub.

```python
import kagglehub
from pathlib import Path

DATA_DIR = Path(
    kagglehub.dataset_download(
        "llkh0a/recod-ailuc-scientific-image-forgery-detection"
    )
)

print("Dataset path:", DATA_DIR)
```

Ensure that you have the necessary Kaggle access and comply with the dataset's usage and licensing conditions.

---

## 12. Running the Project

### 12.1 Training

Open the training notebook:

```text
DINOv2_UPerNet_Forgery_Detection.ipynb
```

Run the notebook cells in sequence to:

1. Download and prepare the dataset.
2. Load the pretrained DINOv2 backbone.
3. Initialize the custom UPerNet-inspired decoder.
4. Prepare training and validation datasets.
5. Train the segmentation model.
6. Evaluate validation performance.
7. Save the best model checkpoint.

### 12.2 Running the Streamlit Application

If the repository contains the application and corresponding trained checkpoint, run:

```bash
streamlit run app.py
```

Open the application in your browser:

```text
http://localhost:8501
```

Upload a scientific image to generate:

- A predicted forgery probability map.
- A binary segmentation mask.
- A visualization of potentially manipulated regions.

**Note:** The application must load the checkpoint corresponding to the same architecture and preprocessing configuration used during training. CPU inference can be used where Apple MPS does not support the adaptive pooling operations used by the decoder.

---

## 13. Model Output and Prediction

The model generates a pixel-level probability map.

Each pixel represents the predicted probability of belonging to a potentially manipulated region.

A binary mask is generated by applying a selected threshold.

```python
binary_mask = probability_map > 0.35
```

The probability map and binary mask can be used to visualize potentially suspicious regions.

### Important Distinction

Pixel-level segmentation and image-level classification are related but different tasks.

This implementation's primary validated output is pixel-level localization.

An image-level decision requires a separately validated aggregation method and classification threshold. The threshold of 0.95 explored in the earlier CNN experiment has not been established as a validated image-level threshold for the normalized UPerNet-inspired model.

A high model score does not establish that an image is forged. All predictions require appropriate human inspection and, where possible, independent forensic verification.

---

## 14. Limitations

The current implementation has several limitations:

- Evaluation has primarily been performed on the RECOD.ai / LUC dataset.
- Generalization to other scientific image datasets has not yet been established.
- Some forged regions may be missed or inaccurately localized.
- False-positive predictions can still occur on authentic images.
- A complete cross-dataset evaluation has not yet been conducted.
- The comparison between the original CNN and UPerNet-inspired decoder is not a fully controlled benchmark.
- The image-level classification threshold requires independent validation.
- The architecture has not yet undergone a complete ablation study.
- The model's output is not definitive forensic evidence of manipulation.

---

## 15. Future Work

Potential future research directions include:

1. Fair benchmarking using identical training and validation splits.
2. Ablation studies of the Pyramid Pooling Module and feature fusion strategy.
3. Comparison with established segmentation architectures.
4. Cross-dataset evaluation.
5. Robustness testing under resizing, compression, noise, and other image transformations.
6. Improved localization of small manipulated regions.
7. Threshold sensitivity analysis.
8. Calibration and validation of image-level forgery detection.
9. Evaluation of generalization to different scientific image types.
10. Further investigation of scientific image forgery localization methods.

---

## 16. Repository Structure

The following is a suggested repository organization:

```text
Scientific-Image-Forgery-Detection/
│
├── notebooks/
│   └── DINOv2_UPerNet_Forgery_Detection.ipynb
│
├── app.py
│
├── checkpoints/
│   └── upernet_normalized/
│       └── best_upernet_normalized.pth
│
├── results/
│   ├── training_curves/
│   └── prediction_examples/
│
├── README.md
│
└── requirements.txt
```

This is a suggested structure. Modify it according to the actual files included in the repository.

### Model Checkpoints and Dataset Files

Large model checkpoints and datasets should generally not be committed directly to GitHub.

Consider Git LFS or an appropriate model-hosting platform for large checkpoints.

Do not upload dataset files without checking their licensing and distribution conditions.

---

## 17. References

1. Oquab, M. et al. (2023). **DINOv2: Learning Robust Visual Features without Supervision.**  
   https://arxiv.org/abs/2304.07193

2. Xiao, T. et al. (2018). **Unified Perceptual Parsing for Scene Understanding.** ECCV 2018.  
   https://arxiv.org/abs/1807.10221

3. Lin, T.-Y. et al. (2017). **Feature Pyramid Networks for Object Detection.** CVPR 2017.  
   https://arxiv.org/abs/1612.03144

4. RECOD.ai. **LUC Scientific Image Forgery Detection Competition and Dataset.**  
   https://www.kaggle.com/competitions/recodai-luc-scientific-image-forgery-detection

---

## 18. Academic Integrity and Disclaimer

This project is an experimental implementation developed for scientific image forgery detection and localization.

The architecture uses established research concepts, while the decoder and task-specific training pipeline were independently implemented for this project.

The reported metrics represent results from the current validation experiments. They do not guarantee performance on unseen datasets or establish the originality of the architecture.

Predicted regions indicate potentially suspicious areas and should not be considered definitive evidence of image manipulation.

---

## Author and Project Information

**Project:** Project II – Scientific Image Forgery Detection

**Task:** Pixel-level localization of manipulated scientific image regions.

**Backbone:** DINOv2 ViT-B/14

**Decoder:** Custom UPerNet-inspired segmentation decoder

**Dataset:** RECOD.ai / LUC Scientific Image Forgery Detection

**Framework:** PyTorch

**Application:** Streamlit

Developed as an academic research project exploring deep learning-based scientific image forgery detection and localization.

⭐ Contributions, suggestions, and improvements are welcome!# Scientific-Image-Forgery-Detection
