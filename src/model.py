"""
1D ResNet Model for ECG Classification
======================================

This module implements a ResNet architecture adapted for 1D time-series (ECG) data.
The model processes 12-lead ECG signals and outputs a binary classification for
Left Ventricular Hypertrophy (LVH) detection.

Architecture Overview:
----------------------
ResNet (Residual Network) uses skip connections to enable training of deep networks.
The key insight is that it's easier to learn residual mappings F(x) = H(x) - x than
direct mappings H(x). This is implemented as: output = F(x) + x

For ECG signals, we use 1D convolutions along the time dimension:
- Input: (batch, 12, 5000) - 12 leads × 10 seconds @ 500Hz
- Convolutions operate along the time axis
- Global average pooling aggregates temporal features
- Final FC layer produces classification logit

Key Design Decisions:
---------------------
1. Large initial kernel (15) captures multi-scale temporal patterns
2. Kernel size of 7 (~14ms at 500Hz) in residual blocks matches ECG waveform durations
3. Batch normalization after each convolution for stable training
4. Dropout before classifier prevents overfitting
5. He initialization for ReLU networks

Usage:
------
    from model import create_model

    # Create medium-sized model (8.7M parameters)
    model = create_model(model_size='medium')

    # Forward pass
    signals = torch.randn(32, 12, 5000)  # Batch of 32 ECGs
    logits = model(signals)              # Shape: (32, 1)
    probs = torch.sigmoid(logits)        # Convert to probabilities

References:
-----------
- He et al., "Deep Residual Learning for Image Recognition" (2016)
- Hannun et al., "Cardiologist-level arrhythmia detection" (2019)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional


class ResidualBlock1D(nn.Module):
    """
    Basic residual block for 1D convolutions.

    Architecture:
    -------------
        Input (x)
            │
            ├─────────────────────────────────────┐
            │                                     │
            ▼                                     │
        Conv1D (kernel_size, stride)              │
            │                                     │
            ▼                                     │
        BatchNorm1D                               │
            │                                     │
            ▼                                     │
        ReLU                                      │
            │                                     │
            ▼                                     │
        Conv1D (kernel_size, stride=1)            │
            │                                     │
            ▼                                     │
        BatchNorm1D                               │
            │                                     │
            ▼                                     │
            +  ◄──────────────────────────────────┘ (skip connection)
            │     (with optional projection if dimensions change)
            ▼
        ReLU
            │
            ▼
        Output

    Why Skip Connections Work:
    --------------------------
    1. Gradient flow: Gradients can flow directly through skip connections
    2. Feature reuse: Lower-level features are preserved
    3. Implicit ensemble: ResNet behaves like an ensemble of shallow networks

    Attributes:
        conv1: First convolution (may change dimensions via stride)
        bn1: BatchNorm after first conv
        conv2: Second convolution (preserves dimensions)
        bn2: BatchNorm after second conv
        downsample: Optional projection for skip connection when dimensions change
        relu: ReLU activation (shared, stateless)
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 7,
        stride: int = 1,
        downsample: Optional[nn.Module] = None
    ):
        """
        Initialize residual block.

        Args:
            in_channels: Number of input channels
            out_channels: Number of output channels
            kernel_size: Size of convolutional kernels (default 7)
                        At 500Hz: 7 samples = 14ms, captures QRS complex (~100ms)
            stride: Stride for first convolution (1=no downsampling, 2=halve length)
            downsample: Projection layer for skip connection when dimensions change
        """
        super().__init__()

        # Padding to maintain temporal dimension (for stride=1)
        # For kernel k, need padding = k // 2 to keep length same
        padding = kernel_size // 2

        # ============================================================
        # First Convolution: May change channels and/or downsample
        # ============================================================
        self.conv1 = nn.Conv1d(
            in_channels, out_channels,
            kernel_size=kernel_size,
            stride=stride,          # stride > 1 reduces temporal dimension
            padding=padding,
            bias=False              # No bias needed before BatchNorm
        )
        self.bn1 = nn.BatchNorm1d(out_channels)

        # ============================================================
        # Second Convolution: Preserves dimensions
        # ============================================================
        self.conv2 = nn.Conv1d(
            out_channels, out_channels,
            kernel_size=kernel_size,
            stride=1,               # Always stride 1 for second conv
            padding=padding,
            bias=False
        )
        self.bn2 = nn.BatchNorm1d(out_channels)

        # Skip connection projection (if needed)
        self.downsample = downsample

        # Activation (stateless, can be shared)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through residual block.

        Args:
            x: Input tensor of shape (batch, in_channels, length)

        Returns:
            Output tensor of shape (batch, out_channels, length')
            where length' = length if stride=1, else length // stride
        """
        # Save input for skip connection
        identity = x

        # Main path: conv1 -> bn1 -> relu -> conv2 -> bn2
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        # Skip connection (with projection if dimensions changed)
        if self.downsample is not None:
            identity = self.downsample(x)

        # Add skip connection and final activation
        out += identity
        out = self.relu(out)

        return out


class ECGResNet(nn.Module):
    """
    1D ResNet for 12-lead ECG classification.

    This network processes 12-lead ECG signals through:
    1. Initial convolution block (stem)
    2. Four residual stages with increasing channels
    3. Global average pooling
    4. Classification head

    Architecture Details:
    --------------------
    Stem:
        Conv1d(12, 64, k=15, s=2) -> BN -> ReLU -> MaxPool(k=3, s=2)
        Input:  (batch, 12, 5000)
        Output: (batch, 64, 1250)

    Stage 1: 2× ResBlock(64, 64)
        Output: (batch, 64, 1250)

    Stage 2: 2× ResBlock(64, 128, stride=2 for first)
        Output: (batch, 128, 625)

    Stage 3: 2× ResBlock(128, 256, stride=2 for first)
        Output: (batch, 256, 313)

    Stage 4: 2× ResBlock(256, 512, stride=2 for first)
        Output: (batch, 512, 157)

    Head:
        AdaptiveAvgPool1d(1) -> Flatten -> Dropout(0.3) -> Linear(512, 1)
        Output: (batch, 1)

    Why This Architecture:
    ----------------------
    - Initial kernel=15: Captures ~30ms of signal, spans multiple heartbeat features
    - Block kernel=7: ~14ms at 500Hz, matches typical ECG waveform durations
    - Progressive downsampling: Reduces computation while increasing receptive field
    - Global pooling: Aggregates all temporal information, invariant to signal length
    - Dropout: Prevents overfitting on training set
    """

    def __init__(
        self,
        in_channels: int = 12,
        base_channels: int = 64,
        num_classes: int = 1,
        blocks_per_stage: List[int] = [2, 2, 2, 2],
        kernel_size: int = 7,
        dropout: float = 0.3
    ):
        """
        Initialize ECG ResNet.

        Args:
            in_channels: Number of input channels (12 for standard 12-lead ECG)
            base_channels: Initial number of channels after stem (doubled each stage)
            num_classes: Number of output classes (1 for binary classification)
            blocks_per_stage: Number of residual blocks in each of 4 stages
            kernel_size: Kernel size for residual block convolutions
            dropout: Dropout probability before final classifier
        """
        super().__init__()

        # Track current channel count for building stages
        self.in_channels = base_channels

        # ============================================================
        # Stem: Initial Feature Extraction
        # ============================================================
        # Large kernel (15) captures multi-scale temporal patterns
        # Stride 2 reduces temporal dimension from 5000 to 2500
        self.conv1 = nn.Conv1d(
            in_channels, base_channels,
            kernel_size=15,
            stride=2,
            padding=7,      # (15-1)/2 = 7 for 'same' with stride 1
            bias=False
        )
        self.bn1 = nn.BatchNorm1d(base_channels)
        self.relu = nn.ReLU(inplace=True)

        # Max pooling further reduces from 2500 to 1250
        self.maxpool = nn.MaxPool1d(kernel_size=3, stride=2, padding=1)

        # ============================================================
        # Residual Stages
        # ============================================================
        # Stage 1: Maintain 64 channels, no downsampling
        self.layer1 = self._make_layer(
            base_channels, blocks_per_stage[0], kernel_size, stride=1
        )

        # Stage 2: Expand to 128 channels, downsample 2×
        self.layer2 = self._make_layer(
            base_channels * 2, blocks_per_stage[1], kernel_size, stride=2
        )

        # Stage 3: Expand to 256 channels, downsample 2×
        self.layer3 = self._make_layer(
            base_channels * 4, blocks_per_stage[2], kernel_size, stride=2
        )

        # Stage 4: Expand to 512 channels, downsample 2×
        self.layer4 = self._make_layer(
            base_channels * 8, blocks_per_stage[3], kernel_size, stride=2
        )

        # ============================================================
        # Classification Head
        # ============================================================
        # Global average pooling: (batch, 512, T) -> (batch, 512, 1)
        self.avgpool = nn.AdaptiveAvgPool1d(1)

        # Dropout for regularization
        self.dropout = nn.Dropout(dropout)

        # Final classifier: 512 -> 1
        self.fc = nn.Linear(base_channels * 8, num_classes)

        # Initialize weights
        self._initialize_weights()

    def _make_layer(
        self,
        out_channels: int,
        num_blocks: int,
        kernel_size: int,
        stride: int = 1
    ) -> nn.Sequential:
        """
        Create a residual stage with multiple blocks.

        The first block may downsample (stride > 1) and change channels.
        Subsequent blocks maintain dimensions.

        Args:
            out_channels: Number of output channels for this stage
            num_blocks: Number of residual blocks
            kernel_size: Kernel size for convolutions
            stride: Stride for first block (1=no change, 2=halve temporal dim)

        Returns:
            nn.Sequential containing all blocks in this stage
        """
        downsample = None

        # If dimensions change, need projection for skip connection
        if stride != 1 or self.in_channels != out_channels:
            downsample = nn.Sequential(
                nn.Conv1d(
                    self.in_channels, out_channels,
                    kernel_size=1,      # 1×1 convolution for channel change
                    stride=stride,      # Same stride as main path
                    bias=False
                ),
                nn.BatchNorm1d(out_channels)
            )

        layers = []

        # First block: may change dimensions
        layers.append(ResidualBlock1D(
            self.in_channels, out_channels,
            kernel_size, stride, downsample
        ))

        # Update channel count for subsequent blocks
        self.in_channels = out_channels

        # Remaining blocks: maintain dimensions
        for _ in range(1, num_blocks):
            layers.append(ResidualBlock1D(
                out_channels, out_channels, kernel_size
            ))

        return nn.Sequential(*layers)

    def _initialize_weights(self):
        """
        Initialize model weights using He (Kaiming) initialization.

        He initialization is designed for ReLU networks:
        - Conv layers: N(0, sqrt(2/fan_out)) - accounts for ReLU zeroing half the values
        - BatchNorm: weight=1, bias=0 (identity initially)
        - Linear: N(0, 0.01), bias=0

        This initialization helps with:
        - Preventing vanishing/exploding gradients
        - Faster convergence
        - Better final performance
        """
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                # He initialization for ReLU
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm1d):
                # Initialize as identity transform
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                # Small random weights
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the network.

        Args:
            x: Input ECG signals of shape (batch, 12, seq_len)
               Typically seq_len=5000 for 10 seconds @ 500Hz

        Returns:
            Logits of shape (batch, 1) for binary classification
            Apply sigmoid to get probabilities: probs = torch.sigmoid(logits)
        """
        # ============================================================
        # Stem: Initial feature extraction
        # ============================================================
        # (batch, 12, 5000) -> (batch, 64, 2500)
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)

        # (batch, 64, 2500) -> (batch, 64, 1250)
        x = self.maxpool(x)

        # ============================================================
        # Residual Stages
        # ============================================================
        x = self.layer1(x)  # (batch, 64, 1250)
        x = self.layer2(x)  # (batch, 128, 625)
        x = self.layer3(x)  # (batch, 256, 313)
        x = self.layer4(x)  # (batch, 512, 157)

        # ============================================================
        # Classification Head
        # ============================================================
        # Global average pooling: (batch, 512, 157) -> (batch, 512, 1)
        x = self.avgpool(x)

        # Flatten: (batch, 512, 1) -> (batch, 512)
        x = x.view(x.size(0), -1)

        # Dropout for regularization
        x = self.dropout(x)

        # Final classification: (batch, 512) -> (batch, 1)
        x = self.fc(x)

        return x

    def count_parameters(self) -> int:
        """
        Count total number of trainable parameters.

        Returns:
            Integer count of parameters with requires_grad=True
        """
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def create_model(
    model_size: str = 'medium',
    num_classes: int = 1,
    dropout: float = 0.3
) -> ECGResNet:
    """
    Factory function to create ECG ResNet models of different sizes.

    Model Sizes:
    -----------
    - small:  ~1M params  - Fast training, lower capacity
    - medium: ~8.7M params - Good balance (recommended)
    - large:  ~11M params - Higher capacity, may need more data

    Usage:
        model = create_model('medium')
        model = create_model('small', dropout=0.5)  # More regularization

    Args:
        model_size: One of 'small', 'medium', 'large'
        num_classes: Number of output classes (1 for binary)
        dropout: Dropout rate before classifier

    Returns:
        Configured ECGResNet model

    Raises:
        ValueError: If model_size is not recognized
    """
    # Configuration for each model size
    configs = {
        'small': {
            'base_channels': 32,
            'blocks_per_stage': [1, 1, 1, 1]
        },
        'medium': {
            'base_channels': 64,
            'blocks_per_stage': [2, 2, 2, 2]
        },
        'large': {
            'base_channels': 64,
            'blocks_per_stage': [3, 4, 6, 3]  # Similar to ResNet-34
        }
    }

    if model_size not in configs:
        raise ValueError(f"Unknown model size: {model_size}. Choose from {list(configs.keys())}")

    config = configs[model_size]

    return ECGResNet(
        in_channels=12,
        base_channels=config['base_channels'],
        num_classes=num_classes,
        blocks_per_stage=config['blocks_per_stage'],
        dropout=dropout
    )


# ============================================================
# Quick Test / Demo
# ============================================================
if __name__ == "__main__":
    """
    Test the model architecture.

    Run this file directly to verify the model works:
        python model.py
    """
    # Create model
    model = create_model('medium')

    print("=" * 50)
    print("ECG ResNet Model Summary")
    print("=" * 50)
    print(f"\nTotal parameters: {model.count_parameters():,}")

    # Test forward pass with random data
    batch_size = 4
    seq_len = 5000  # 10 seconds at 500 Hz
    x = torch.randn(batch_size, 12, seq_len)

    print(f"\nInput shape: {x.shape}")

    # Forward pass (no gradients needed for testing)
    model.eval()
    with torch.no_grad():
        output = model(x)

    print(f"Output shape: {output.shape}")
    print(f"Output values (logits): {output.squeeze().tolist()}")

    # Convert to probabilities
    probs = torch.sigmoid(output)
    print(f"Output values (probs): {probs.squeeze().tolist()}")

    # Test with MPS (Apple Silicon) if available
    if torch.backends.mps.is_available():
        print("\n--- Testing on MPS (Apple Silicon GPU) ---")
        device = torch.device("mps")
        model_mps = model.to(device)
        x_mps = x.to(device)

        with torch.no_grad():
            output_mps = model_mps(x_mps)

        print(f"MPS output shape: {output_mps.shape}")
        print("MPS test passed!")
    else:
        print("\nMPS not available, skipping GPU test")

    # Print model architecture
    print("\n" + "=" * 50)
    print("Model Architecture")
    print("=" * 50)
    print(model)
