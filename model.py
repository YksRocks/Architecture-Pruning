import logging
import torch
import torch.nn as nn
import torchvision.models as models
from torchvision.models import ResNet50_Weights

logger = logging.getLogger(__name__)


class DoubleConv(nn.Module):
    """Double convolution block: (Conv2d -> BatchNorm -> ReLU) * 2."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class DecoderBlock(nn.Module):
    """Decoder block that upsamples, concatenates skip connections, and applies double convolutions."""

    def __init__(self, in_channels: int, skip_channels: int, out_channels: int) -> None:
        super().__init__()
        # Use bilinear upsampling or transpose convolutions.
        # Bilinear is chosen here as it is highly robust and avoids checkerboard artifacts.
        self.upsample = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
        self.conv = DoubleConv(in_channels + skip_channels, out_channels)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x_up = self.upsample(x)

        # Handle potential padding issues gracefully if sizes differ by 1 due to odd divisions
        if x_up.shape[2:] != skip.shape[2:]:
            diff_h = skip.shape[2] - x_up.shape[2]
            diff_w = skip.shape[3] - x_up.shape[3]
            x_up = torch.nn.functional.pad(
                x_up, [diff_w // 2, diff_w - diff_w // 2, diff_h // 2, diff_h - diff_h // 2]
            )

        x_concat = torch.cat([x_up, skip], dim=1)
        return self.conv(x_concat)


class ResNet50UNet(nn.Module):
    """Production-grade ResNet-50 U-Net architecture for multi-class Semantic Segmentation."""

    def __init__(self, num_classes: int = 5, pretrained: bool = True) -> None:
        super().__init__()
        logger.info(f"Initializing ResNet-50 U-Net with pretrained={pretrained} and num_classes={num_classes}")

        # Load standard ResNet-50 backbone
        if pretrained:
            weights = ResNet50_Weights.DEFAULT
            self.backbone = models.resnet50(weights=weights)
        else:
            self.backbone = models.resnet50()

        # Extract encoder elements
        self.conv1 = self.backbone.conv1
        self.bn1 = self.backbone.bn1
        self.relu = self.backbone.relu
        self.maxpool = self.backbone.maxpool

        self.layer1 = self.backbone.layer1  # Output channels: 256
        self.layer2 = self.backbone.layer2  # Output channels: 512
        self.layer3 = self.backbone.layer3  # Output channels: 1024
        self.layer4 = self.backbone.layer4  # Output channels: 2048

        # Decoder Blocks
        # Decoder Block 4: takes layer4 output (2048) and skip connection layer3 (1024) -> reduces to 512
        self.dec4 = DecoderBlock(in_channels=2048, skip_channels=1024, out_channels=512)

        # Decoder Block 3: takes dec4 output (512) and skip connection layer2 (512) -> reduces to 256
        self.dec3 = DecoderBlock(in_channels=512, skip_channels=512, out_channels=256)

        # Decoder Block 2: takes dec3 output (256) and skip connection layer1 (256) -> reduces to 128
        self.dec2 = DecoderBlock(in_channels=256, skip_channels=256, out_channels=128)

        # Decoder Block 1: takes dec2 output (128) and skip connection after conv1/relu (64) -> reduces to 64
        self.dec1 = DecoderBlock(in_channels=128, skip_channels=64, out_channels=64)

        # Final Convolution Block to get back to original image dimensions with 5 channels
        self.final_upsample = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
        self.final_conv = nn.Sequential(
            nn.Conv2d(64, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, num_classes, kernel_size=1)  # 1x1 convolution mapping to classes
        )

    def freeze_backbone(self, freeze: bool = True) -> None:
        """Helper to freeze/unfreeze the entire ResNet-50 encoder layers.

        Args:
            freeze (bool): Whether to freeze gradients for the encoder weights.
        """
        encoder_modules = [self.conv1, self.bn1, self.layer1, self.layer2, self.layer3, self.layer4]
        for module in encoder_modules:
            for param in module.parameters():
                param.requires_grad = not freeze
        state = "Frozen" if freeze else "Unfrozen"
        logger.info(f"ResNet-50 Encoder has been {state}.")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Save input dimensions for any potential fine adjustment
        _, _, h, w = x.shape

        # Encoder forward pass
        x1_pre = self.relu(self.bn1(self.conv1(x)))  # 64 channels, H/2, W/2 (Skip connection 1)
        x1_pool = self.maxpool(x1_pre)               # 64 channels, H/4, W/4

        x2 = self.layer1(x1_pool)                    # 256 channels, H/4, W/4 (Skip connection 2)
        x3 = self.layer2(x2)                         # 512 channels, H/8, W/8 (Skip connection 3)
        x4 = self.layer3(x3)                         # 1024 channels, H/16, W/16 (Skip connection 4)
        x5 = self.layer4(x4)                         # 2048 channels, H/32, W/32 (Bottleneck)

        # Decoder forward pass with Skip Connections
        d4 = self.dec4(x5, x4)                       # 512 channels, H/16, W/16
        d3 = self.dec3(d4, x3)                       # 256 channels, H/8, W/8
        d2 = self.dec2(d3, x2)                       # 128 channels, H/4, W/4
        d1 = self.dec1(d2, x1_pre)                   # 64 channels, H/2, W/2

        # Final dense upsampling to original size
        out = self.final_upsample(d1)                # 64 channels, H, W
        out = self.final_conv(out)                   # num_classes channels, H, W

        return out


if __name__ == "__main__":
    # Test U-Net instantiation and forward pass
    model = ResNet50UNet(num_classes=5, pretrained=False)
    dummy_input = torch.randn(2, 3, 256, 256)
    dummy_output = model(dummy_input)
    print(f"Model successfully loaded. Input shape: {dummy_input.shape} -> Output shape: {dummy_output.shape}")
