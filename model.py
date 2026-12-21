"""SF-DentalNet as specified in manuscript Sections 2.3 and 2.4."""

import timm
import torch
from torch import nn


CLASSES = ("sound_surface", "shallow_caries", "deposits")
VARIANTS = ("sf_dentalnet", "spatial_fusion", "white_fourier", "spatial_control")
FEATURE_DIM = 512


def projection(in_features):
    return nn.Sequential(
        nn.LayerNorm(in_features),
        nn.Linear(in_features, FEATURE_DIM),
        nn.GELU(),
        nn.Dropout(0.10),
    )


class SpatialEncoder(nn.Module):
    def __init__(self, backbone_name, pretrained):
        super().__init__()
        # timm uses GAP then LN for ConvNeXt and LN then GAP for SwinV2.
        self.backbone = timm.create_model(
            backbone_name, pretrained=pretrained, num_classes=0, global_pool="avg"
        )
        self.projection = projection(768)

    def forward(self, image):
        return self.projection(self.backbone(image))


class WhiteChannelAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.mapping = projection(FEATURE_DIM)

    def forward(self, features):
        return features * self.mapping(features).sigmoid()


@torch.no_grad()
def fourier_log_magnitude(image):
    """Compute an orthonormal FFT and standardize each image and RGB channel."""
    eps = 1e-6
    # Float32 CPU FFT matches the local pipeline and also works with CUDA AMP.
    source = image.to(device="cpu", dtype=torch.float32)
    spectrum = torch.fft.fft2(source, dim=(-2, -1), norm="ortho")
    magnitude = torch.sqrt(spectrum.real.square() + spectrum.imag.square() + eps)
    shifted = torch.fft.fftshift(magnitude.log1p(), dim=(-2, -1))
    mean = shifted.mean(dim=(-2, -1), keepdim=True)
    std = shifted.std(dim=(-2, -1), keepdim=True).clamp_min(eps)
    return ((shifted - mean) / std).to(image.device)


def conv_block(in_channels, out_channels, pool):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.GELU(),
        pool,
    )


class AuxiliaryEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.cnn = nn.Sequential(
            conv_block(3, 32, nn.MaxPool2d(2)),
            conv_block(32, 64, nn.MaxPool2d(2)),
            conv_block(64, 128, nn.AdaptiveAvgPool2d(1)),
        )
        self.projection = projection(128)

    def forward(self, image):
        return self.projection(self.cnn(image).flatten(1))


class SFDentalNet(nn.Module):
    def __init__(self, pretrained=False, variant="sf_dentalnet"):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(f"Unknown model variant: {variant}")
        self.variant = variant
        self.white_encoder = SpatialEncoder("convnext_tiny", pretrained)
        self.fluo_encoder = SpatialEncoder("swinv2_tiny_window16_256", pretrained)
        self.white_attention = WhiteChannelAttention()
        self.auxiliary_encoder = None if variant == "spatial_fusion" else AuxiliaryEncoder()
        branches = ("white", "fluo")
        if self.auxiliary_encoder is not None:
            branches += ("auxiliary",)
        self.auxiliary_heads = nn.ModuleDict(
            {branch: nn.Linear(FEATURE_DIM, len(CLASSES)) for branch in branches}
        )
        fused_dim = len(branches) * FEATURE_DIM
        self.classifier = nn.Sequential(
            nn.LayerNorm(fused_dim),
            nn.Linear(fused_dim, 256),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(256, len(CLASSES)),
        )

    def forward(self, white, fluorescence, return_auxiliary=False):
        """Take matched channel-standardized Bx3x256x256 RGB tensors."""
        if white.ndim != 4 or white.shape[1:] != (3, 256, 256):
            raise ValueError("Expected white-light input of shape Bx3x256x256.")
        if fluorescence.shape != white.shape or fluorescence.device != white.device:
            raise ValueError("Paired inputs must have the same shape and device.")
        features = {
            "white": self.white_attention(self.white_encoder(white)),
            "fluo": self.fluo_encoder(fluorescence),
        }
        if self.auxiliary_encoder is not None:
            auxiliary_input = fluorescence
            if self.variant != "spatial_control":
                source = white if self.variant == "white_fourier" else fluorescence
                auxiliary_input = fourier_log_magnitude(source)
            features["auxiliary"] = self.auxiliary_encoder(auxiliary_input)
        fused = torch.cat(tuple(features.values()), dim=1)
        logits = self.classifier(fused)
        if return_auxiliary:
            branch_logits = tuple(self.auxiliary_heads[key](value) for key, value in features.items())
            return logits, branch_logits
        return logits
