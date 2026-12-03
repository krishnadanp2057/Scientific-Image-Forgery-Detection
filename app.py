
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from PIL import Image
from pathlib import Path

# ==========================================
# 1. CONFIGURATION
# ==========================================

IMAGE_SIZE = 518

MODEL_PATH = Path(
    "checkpoints/upernet_normalized/best_upernet_normalized.pth"
)

PIXEL_THRESHOLD = 0.35

# Provisional image-level threshold.
# This has not yet been calibrated for UPerNet.
IMAGE_THRESHOLD = 0.95

st.set_page_config(
    page_title="Scientific Image Forgery Detection",
    page_icon="🔬",
    layout="wide"
)


# ==========================================
# 2. PYRAMID POOLING MODULE
# ==========================================

class PyramidPoolingModule(nn.Module):

    def __init__(self, in_channels, channels):
        super().__init__()

        self.pool_sizes = [1, 2, 3, 6]

        self.stages = nn.ModuleList([
            nn.Sequential(
                nn.AdaptiveAvgPool2d(size),
                nn.Conv2d(
                    in_channels,
                    channels,
                    1,
                    bias=False
                ),
                nn.GroupNorm(8, channels),
                nn.GELU()
            )
            for size in self.pool_sizes
        ])

    def forward(self, x):

        size = x.shape[2:]

        outputs = [x]

        for stage in self.stages:

            pooled = stage(x)

            pooled = F.interpolate(
                pooled,
                size=size,
                mode="bilinear",
                align_corners=False
            )

            outputs.append(pooled)

        return torch.cat(outputs, dim=1)


# ==========================================
# 3. UPERNET DECODER
# ==========================================

class UPerNetDecoder(nn.Module):

    def __init__(
        self,
        in_channels=768,
        channels=256
    ):
        super().__init__()

        self.ppm = PyramidPoolingModule(
            in_channels,
            channels // 4
        )

        self.ppm_bottleneck = nn.Sequential(
            nn.Conv2d(
                in_channels + channels,
                channels,
                3,
                padding=1,
                bias=False
            ),
            nn.GroupNorm(16, channels),
            nn.GELU()
        )

        self.lateral_convs = nn.ModuleList([
            nn.Conv2d(
                in_channels,
                channels,
                1
            )
            for _ in range(4)
        ])

        self.fpn_convs = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(
                    channels,
                    channels,
                    3,
                    padding=1,
                    bias=False
                ),
                nn.GroupNorm(16, channels),
                nn.GELU()
            )
            for _ in range(4)
        ])

        self.fpn_bottleneck = nn.Sequential(
            nn.Conv2d(
                channels * 4,
                channels,
                3,
                padding=1,
                bias=False
            ),
            nn.GroupNorm(16, channels),
            nn.GELU()
        )

        self.segmentation_head = nn.Sequential(
            nn.Conv2d(
                channels,
                128,
                3,
                padding=1,
                bias=False
            ),
            nn.GroupNorm(8, 128),
            nn.GELU(),
            nn.Dropout2d(0.1),
            nn.Conv2d(128, 1, 1)
        )

    def forward(self, features):

        ppm_output = self.ppm(features[-1])

        ppm_output = self.ppm_bottleneck(
            ppm_output
        )

        laterals = [
            conv(feature)
            for conv, feature in zip(
                self.lateral_convs,
                features
            )
        ]

        laterals[-1] = ppm_output

        for i in range(len(laterals) - 1, 0, -1):

            laterals[i - 1] = (
                laterals[i - 1] +
                F.interpolate(
                    laterals[i],
                    size=laterals[i - 1].shape[2:],
                    mode="bilinear",
                    align_corners=False
                )
            )

        fpn_outputs = [
            conv(feature)
            for conv, feature in zip(
                self.fpn_convs,
                laterals
            )
        ]

        output_size = fpn_outputs[0].shape[2:]

        fpn_outputs = [
            F.interpolate(
                feature,
                size=output_size,
                mode="bilinear",
                align_corners=False
            )
            for feature in fpn_outputs
        ]

        fused = torch.cat(
            fpn_outputs,
            dim=1
        )

        fused = self.fpn_bottleneck(fused)

        logits = self.segmentation_head(fused)

        logits = F.interpolate(
            logits,
            size=(IMAGE_SIZE, IMAGE_SIZE),
            mode="bilinear",
            align_corners=False
        )

        return logits


# ==========================================
# 4. COMPLETE NORMALIZED UPERNET MODEL
# ==========================================

class DINOv2UPerNetNormalized(nn.Module):

    def __init__(self, backbone):

        super().__init__()

        self.backbone = backbone

        self.decoder = UPerNetDecoder(
            in_channels=768,
            channels=256
        )

        self.register_buffer(
            "mean",
            torch.tensor(
                [0.485, 0.456, 0.406]
            ).view(1, 3, 1, 1)
        )

        self.register_buffer(
            "std",
            torch.tensor(
                [0.229, 0.224, 0.225]
            ).view(1, 3, 1, 1)
        )

        for param in self.backbone.parameters():
            param.requires_grad = False

    def forward(self, images):

        images = (
            images - self.mean
        ) / self.std

        with torch.no_grad():

            features = (
                self.backbone.get_intermediate_layers(
                    images,
                    n=[2, 5, 8, 11],
                    reshape=True,
                    return_class_token=False,
                    norm=True
                )
            )

        logits = self.decoder(
            list(features)
        )

        return logits


# ==========================================
# 5. LOAD TRAINED MODEL
# ==========================================

@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():

        raise FileNotFoundError(
            f"Checkpoint not found: {MODEL_PATH}"
        )

    # CPU workaround for Apple's MPS adaptive pooling issue
    device = torch.device("cpu")

    st.write("Loading DINOv2 backbone...")

    backbone = torch.hub.load(
        "facebookresearch/dinov2",
        "dinov2_vitb14"
    )

    model = DINOv2UPerNetNormalized(
        backbone
    )

    checkpoint = torch.load(
        MODEL_PATH,
        map_location="cpu",
        weights_only=False
    )

    if "decoder_state_dict" not in checkpoint:

        raise KeyError(
            "decoder_state_dict not found in checkpoint."
        )

    model.decoder.load_state_dict(
        checkpoint["decoder_state_dict"]
    )

    model = model.to(device)

    model.eval()

    return model, device


# ==========================================
# 6. IMAGE PREPROCESSING
# ==========================================

def preprocess_image(image):

    image = image.convert("RGB")

    original_width, original_height = image.size

    scale = IMAGE_SIZE / max(
        original_width,
        original_height
    )

    new_width = int(
        original_width * scale
    )

    new_height = int(
        original_height * scale
    )

    image = image.resize(
        (new_width, new_height),
        Image.Resampling.BILINEAR
    )

    # Center padding
    canvas = Image.new(
        "RGB",
        (IMAGE_SIZE, IMAGE_SIZE),
        (0, 0, 0)
    )

    left = (
        IMAGE_SIZE - new_width
    ) // 2

    top = (
        IMAGE_SIZE - new_height
    ) // 2

    canvas.paste(
        image,
        (left, top)
    )

    array = np.array(
        canvas
    ).astype(np.float32) / 255.0

    tensor = torch.from_numpy(
        array
    ).permute(2, 0, 1).unsqueeze(0)

    return tensor, (
        original_width,
        original_height
    )


# ==========================================
# 7. MODEL PREDICTION
# ==========================================

def predict(model, device, image):

    tensor, original_size = preprocess_image(
        image
    )

    tensor = tensor.to(device)

    with torch.inference_mode():

        logits = model(tensor)

        probabilities = torch.sigmoid(
            logits
        )

    probability_map = (
        probabilities[0, 0]
        .cpu()
        .numpy()
    )

    # Resize probability map to original dimensions
    probability_image = Image.fromarray(
        np.uint8(
            np.clip(
                probability_map,
                0,
                1
            ) * 255
        )
    )

    probability_image = probability_image.resize(
        original_size,
        Image.Resampling.BICUBIC
    )

    probability_map = (
        np.array(
            probability_image
        ).astype(np.float32) / 255.0
    )

    probability_map = np.clip(
        probability_map,
        0,
        1
    )

    return probability_map


# ==========================================
# 8. GENERATE FORGERY OVERLAY
# ==========================================

def create_overlay(
    image,
    probability_map
):

    original = np.array(
        image.convert("RGB")
    ).astype(np.float32)

    mask = (
        probability_map >= PIXEL_THRESHOLD
    )

    heatmap = np.zeros_like(
        original
    )

    # Red indicates suspected forged regions
    heatmap[:, :, 0] = 255

    overlay = original.copy()

    overlay[mask] = (
        0.55 * original[mask] +
        0.45 * heatmap[mask]
    )

    overlay = np.clip(
        overlay,
        0,
        255
    ).astype(np.uint8)

    return Image.fromarray(overlay), mask


# ==========================================
# 9. STREAMLIT INTERFACE
# ==========================================

st.title(
    "🔬 Scientific Image Forgery Detection"
)

st.subheader(
    "DINOv2 + Normalized UPerNet"
)

st.write(
    """
    Upload a scientific image to analyze possible
    manipulation and visualize suspicious regions.
    """
)

st.info(
    """
    This AI system is a research screening prototype.
    Its predictions are not proof of image manipulation.
    """
)

uploaded_file = st.file_uploader(
    "Upload a scientific image",
    type=["png", "jpg", "jpeg"]
)


# ==========================================
# 10. ANALYSIS
# ==========================================

if uploaded_file is not None:

    image = Image.open(
        uploaded_file
    ).convert("RGB")

    st.subheader("Uploaded Image")

    st.image(
        image,
        width="stretch"
    )

    if st.button(
        "🔍 Analyze Image",
        type="primary"
    ):

        try:

            with st.spinner(
                "Loading model and analyzing image..."
            ):

                model, device = load_model()

                probability_map = predict(
                    model,
                    device,
                    image
                )

                overlay, mask = create_overlay(
                    image,
                    probability_map
                )

            # ==================================
            # IMAGE-LEVEL HEURISTIC
            # ==================================

            q999 = float(
                np.quantile(
                    probability_map,
                    0.999
                )
            )

            forged_area = (
                np.sum(mask) / mask.size
            ) * 100

            st.success(
                "Analysis completed successfully!"
            )

            st.subheader(
                "Prediction Result"
            )

            if q999 >= IMAGE_THRESHOLD:

                st.error(
                    "SUSPICIOUS — Possible manipulated "
                    "regions detected"
                )

            else:

                st.success(
                    "NO STRONG SUSPICIOUS SIGNAL DETECTED"
                )

            st.caption(
                "The image-level threshold is provisional "
                "and requires UPerNet-specific calibration."
            )

            # ==================================
            # METRICS
            # ==================================

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "99.9th Percentile Score",
                f"{q999:.4f}"
            )

            col2.metric(
                "Suspected Forged Area",
                f"{forged_area:.2f}%"
            )

            col3.metric(
                "Pixel Threshold",
                f"{PIXEL_THRESHOLD:.2f}"
            )

            # ==================================
            # ORIGINAL VS OVERLAY
            # ==================================

            st.subheader(
                "Forgery Localization"
            )

            left, right = st.columns(2)

            with left:

                st.write(
                    "Original Image"
                )

                st.image(
                    image,
                    width="stretch"
                )

            with right:

                st.write(
                    "Detected Regions"
                )

                st.image(
                    overlay,
                    width="stretch"
                )

            # ==================================
            # PROBABILITY HEATMAP
            # ==================================

            st.subheader(
                "Forgery Probability Heatmap"
            )

            st.image(
                probability_map,
                caption=(
                    "Higher intensity indicates higher "
                    "predicted forgery probability."
                ),
                clamp=True,
                width="stretch"
            )

            st.caption(
                """
                Red overlay regions indicate pixels whose
                predicted score is at least 0.35.
                These are model predictions, not confirmed
                tampering.
                """
            )

        except Exception as e:

            st.error(
                f"An error occurred: {e}"
            )


# ==========================================
# 11. FOOTER
# ==========================================

st.divider()

st.caption(
    """
    Model: DINOv2 ViT-B/14 + UPerNet-inspired decoder
    | Normalized training checkpoint
    | Research screening prototype
    """
)
