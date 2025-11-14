"""
Multimodal Deep Learning Models
================================

This module provides various neural network architectures for:
- Image-only classification/regression
- Multimodal learning (image + tabular data)
- Image + text models
- Transfer learning models

Includes implementations of:
- CNNs (ResNet, EfficientNet, DenseNet)
- Vision Transformers
- Multimodal fusion networks
- Custom architectures for medical imaging
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
from typing import Tuple, List, Optional, Dict
import logging

logger = logging.getLogger(__name__)


# ============================================================================
# BASE MODELS FOR IMAGE CLASSIFICATION
# ============================================================================

class ResNetClassifier(nn.Module):
    """
    ResNet-based classifier with customizable architecture
    Supports ResNet18, ResNet34, ResNet50, ResNet101, ResNet152
    """
    
    def __init__(self,
                 num_classes: int,
                 resnet_version: str = 'resnet34',
                 pretrained: bool = True,
                 in_channels: int = 1,
                 dropout_rate: float = 0.5):
        """
        Initialize ResNet classifier
        
        Args:
            num_classes: Number of output classes
            resnet_version: Which ResNet variant to use
            pretrained: Whether to use ImageNet pretrained weights
            in_channels: Number of input channels (1 for grayscale, 3 for RGB)
            dropout_rate: Dropout probability
        """
        super(ResNetClassifier, self).__init__()
        
        # Load appropriate ResNet model
        resnet_models = {
            'resnet18': models.resnet18,
            'resnet34': models.resnet34,
            'resnet50': models.resnet50,
            'resnet101': models.resnet101,
            'resnet152': models.resnet152
        }
        
        if resnet_version not in resnet_models:
            raise ValueError(f"Invalid ResNet version: {resnet_version}")
        
        self.backbone = resnet_models[resnet_version](pretrained=pretrained)
        
        # Modify first conv layer for different input channels
        if in_channels != 3:
            self.backbone.conv1 = nn.Conv2d(
                in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False
            )
        
        # Get number of features from the backbone
        num_features = self.backbone.fc.in_features
        
        # Replace final fully connected layer
        self.backbone.fc = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(num_features, 512),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(512, num_classes)
        )
        
        logger.info(f"Initialized {resnet_version} with {num_classes} classes")
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass
        
        Args:
            x: Input tensor (batch_size, channels, height, width)
            
        Returns:
            Output tensor (batch_size, num_classes)
        """
        return self.backbone(x)
    
    def get_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extract features before final classification layer
        Useful for feature extraction or transfer learning
        
        Args:
            x: Input tensor
            
        Returns:
            Feature tensor
        """
        # Forward through all layers except fc
        x = self.backbone.conv1(x)
        x = self.backbone.bn1(x)
        x = self.backbone.relu(x)
        x = self.backbone.maxpool(x)
        
        x = self.backbone.layer1(x)
        x = self.backbone.layer2(x)
        x = self.backbone.layer3(x)
        x = self.backbone.layer4(x)
        
        x = self.backbone.avgpool(x)
        x = torch.flatten(x, 1)
        
        return x


class EfficientNetClassifier(nn.Module):
    """
    EfficientNet-based classifier
    More efficient than ResNet with better accuracy/parameter tradeoff
    """
    
    def __init__(self,
                 num_classes: int,
                 efficientnet_version: str = 'b0',
                 pretrained: bool = True,
                 in_channels: int = 1,
                 dropout_rate: float = 0.5):
        """
        Initialize EfficientNet classifier
        
        Args:
            num_classes: Number of output classes
            efficientnet_version: EfficientNet variant (b0-b7)
            pretrained: Use ImageNet pretrained weights
            in_channels: Number of input channels
            dropout_rate: Dropout probability
        """
        super(EfficientNetClassifier, self).__init__()
        
        # Load EfficientNet model
        model_name = f'efficientnet_{efficientnet_version}'
        self.backbone = getattr(models, model_name)(pretrained=pretrained)
        
        # Modify first conv layer for different input channels
        if in_channels != 3:
            self.backbone.features[0][0] = nn.Conv2d(
                in_channels, 32, kernel_size=3, stride=2, padding=1, bias=False
            )
        
        # Get number of features
        num_features = self.backbone.classifier[1].in_features
        
        # Replace classifier
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(num_features, 512),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(512, num_classes)
        )
        
        logger.info(f"Initialized EfficientNet-{efficientnet_version} with {num_classes} classes")
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


class CustomCNN(nn.Module):
    """
    Custom CNN architecture optimized for medical imaging
    Lighter weight than ResNet, designed for smaller datasets
    """
    
    def __init__(self,
                 num_classes: int,
                 in_channels: int = 1,
                 base_filters: int = 32,
                 dropout_rate: float = 0.5):
        """
        Initialize custom CNN
        
        Args:
            num_classes: Number of output classes
            in_channels: Number of input channels
            base_filters: Number of filters in first conv layer
            dropout_rate: Dropout probability
        """
        super(CustomCNN, self).__init__()
        
        # Convolutional blocks with batch normalization
        self.conv1 = self._make_conv_block(in_channels, base_filters)
        self.conv2 = self._make_conv_block(base_filters, base_filters * 2)
        self.conv3 = self._make_conv_block(base_filters * 2, base_filters * 4)
        self.conv4 = self._make_conv_block(base_filters * 4, base_filters * 8)
        self.conv5 = self._make_conv_block(base_filters * 8, base_filters * 16)
        
        # Global average pooling
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        
        # Fully connected layers
        self.fc = nn.Sequential(
            nn.Linear(base_filters * 16, 512),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(256, num_classes)
        )
        
        logger.info(f"Initialized Custom CNN with {num_classes} classes")
    
    def _make_conv_block(self, in_channels: int, out_channels: int) -> nn.Module:
        """Create a convolutional block with conv + bn + relu + maxpool"""
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass
        
        Args:
            x: Input tensor (batch_size, channels, height, width)
            
        Returns:
            Output tensor (batch_size, num_classes)
        """
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv4(x)
        x = self.conv5(x)
        
        x = self.global_pool(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        
        return x


# ============================================================================
# REGRESSION MODELS (for continuous outputs like age prediction)
# ============================================================================

class ResNetRegressor(nn.Module):
    """
    ResNet-based regressor for continuous value prediction
    """
    
    def __init__(self,
                 resnet_version: str = 'resnet34',
                 pretrained: bool = True,
                 in_channels: int = 1,
                 dropout_rate: float = 0.5):
        """
        Initialize ResNet regressor
        
        Args:
            resnet_version: Which ResNet variant to use
            pretrained: Whether to use ImageNet pretrained weights
            in_channels: Number of input channels
            dropout_rate: Dropout probability
        """
        super(ResNetRegressor, self).__init__()
        
        # Load ResNet backbone
        resnet_models = {
            'resnet18': models.resnet18,
            'resnet34': models.resnet34,
            'resnet50': models.resnet50,
        }
        
        self.backbone = resnet_models[resnet_version](pretrained=pretrained)
        
        # Modify first conv layer for different input channels
        if in_channels != 3:
            self.backbone.conv1 = nn.Conv2d(
                in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False
            )
        
        # Get number of features
        num_features = self.backbone.fc.in_features
        
        # Replace final layer with regression head
        self.backbone.fc = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(num_features, 256),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(128, 1)  # Single output for regression
        )
        
        logger.info(f"Initialized {resnet_version} regressor")
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass
        
        Args:
            x: Input tensor (batch_size, channels, height, width)
            
        Returns:
            Output tensor (batch_size, 1)
        """
        return self.backbone(x)


# ============================================================================
# MULTIMODAL MODELS (Image + Tabular Data)
# ============================================================================

class MultimodalFusionNetwork(nn.Module):
    """
    Multimodal network that combines image features with tabular/clinical data
    Uses late fusion strategy
    """
    
    def __init__(self,
                 num_classes: int,
                 num_clinical_features: int,
                 image_encoder: str = 'resnet34',
                 pretrained: bool = True,
                 in_channels: int = 1,
                 dropout_rate: float = 0.5,
                 fusion_method: str = 'concat'):
        """
        Initialize multimodal network
        
        Args:
            num_classes: Number of output classes
            num_clinical_features: Number of tabular features
            image_encoder: Backbone for image encoding
            pretrained: Use pretrained weights
            in_channels: Number of image channels
            dropout_rate: Dropout probability
            fusion_method: How to combine features ('concat', 'add', 'multiply')
        """
        super(MultimodalFusionNetwork, self).__init__()
        
        self.fusion_method = fusion_method
        
        # Image encoder (ResNet backbone)
        resnet_models = {
            'resnet18': models.resnet18,
            'resnet34': models.resnet34,
            'resnet50': models.resnet50,
        }
        
        backbone = resnet_models[image_encoder](pretrained=pretrained)
        
        # Modify first conv layer for different input channels
        if in_channels != 3:
            backbone.conv1 = nn.Conv2d(
                in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False
            )
        
        # Remove final FC layer to get features
        self.image_encoder = nn.Sequential(*list(backbone.children())[:-1])
        
        # Get feature dimension
        with torch.no_grad():
            dummy_input = torch.randn(1, in_channels, 224, 224)
            image_features_dim = self.image_encoder(dummy_input).view(1, -1).shape[1]
        
        # Clinical/tabular data encoder
        self.clinical_encoder = nn.Sequential(
            nn.Linear(num_clinical_features, 128),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.Dropout(dropout_rate)
        )
        
        # Determine fusion layer input size
        if fusion_method == 'concat':
            fusion_dim = image_features_dim + 256  # Image features + clinical features
        else:
            # For 'add' or 'multiply', we need same dimensions
            # Add projection layer for clinical features
            self.clinical_projection = nn.Linear(256, image_features_dim)
            fusion_dim = image_features_dim
        
        # Fusion and classification layers
        self.fusion_layer = nn.Sequential(
            nn.Linear(fusion_dim, 512),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(256, num_classes)
        )
        
        logger.info(f"Initialized multimodal network with {fusion_method} fusion")
    
    def forward(self, 
                image: torch.Tensor, 
                clinical: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through multimodal network
        
        Args:
            image: Image tensor (batch_size, channels, height, width)
            clinical: Clinical features tensor (batch_size, num_features)
            
        Returns:
            Output tensor (batch_size, num_classes)
        """
        # Extract image features
        image_features = self.image_encoder(image)
        image_features = image_features.view(image_features.size(0), -1)
        
        # Extract clinical features
        clinical_features = self.clinical_encoder(clinical)
        
        # Fusion
        if self.fusion_method == 'concat':
            # Concatenate features
            fused = torch.cat([image_features, clinical_features], dim=1)
        elif self.fusion_method == 'add':
            # Project clinical features and add
            clinical_projected = self.clinical_projection(clinical_features)
            fused = image_features + clinical_projected
        elif self.fusion_method == 'multiply':
            # Project clinical features and multiply (gating)
            clinical_projected = self.clinical_projection(clinical_features)
            fused = image_features * torch.sigmoid(clinical_projected)
        else:
            raise ValueError(f"Invalid fusion method: {self.fusion_method}")
        
        # Final classification
        output = self.fusion_layer(fused)
        
        return output


class MultimodalAttentionNetwork(nn.Module):
    """
    Advanced multimodal network with attention mechanism
    Allows the model to learn which modality is more important for each sample
    """
    
    def __init__(self,
                 num_classes: int,
                 num_clinical_features: int,
                 image_encoder: str = 'resnet34',
                 pretrained: bool = True,
                 in_channels: int = 1,
                 dropout_rate: float = 0.5):
        """
        Initialize multimodal attention network
        
        Args:
            num_classes: Number of output classes
            num_clinical_features: Number of tabular features
            image_encoder: Backbone for image encoding
            pretrained: Use pretrained weights
            in_channels: Number of image channels
            dropout_rate: Dropout probability
        """
        super(MultimodalAttentionNetwork, self).__init__()
        
        # Image encoder
        resnet_models = {
            'resnet34': models.resnet34,
            'resnet50': models.resnet50,
        }
        
        backbone = resnet_models[image_encoder](pretrained=pretrained)
        
        if in_channels != 3:
            backbone.conv1 = nn.Conv2d(
                in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False
            )
        
        self.image_encoder = nn.Sequential(*list(backbone.children())[:-1])
        
        # Get feature dimensions
        with torch.no_grad():
            dummy_input = torch.randn(1, in_channels, 224, 224)
            image_dim = self.image_encoder(dummy_input).view(1, -1).shape[1]
        
        # Clinical encoder
        clinical_dim = 256
        self.clinical_encoder = nn.Sequential(
            nn.Linear(num_clinical_features, 128),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(128, clinical_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate)
        )
        
        # Project both to same dimension for attention
        hidden_dim = 256
        self.image_projection = nn.Linear(image_dim, hidden_dim)
        self.clinical_projection = nn.Linear(clinical_dim, hidden_dim)
        
        # Attention mechanism
        self.attention = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 2),  # 2 attention weights (image vs clinical)
            nn.Softmax(dim=1)
        )
        
        # Final classifier
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, 256),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(256, num_classes)
        )
        
        logger.info("Initialized multimodal attention network")
    
    def forward(self,
                image: torch.Tensor,
                clinical: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass with attention weights
        
        Args:
            image: Image tensor
            clinical: Clinical features tensor
            
        Returns:
            output: Classification output
            attention_weights: Attention weights for interpretability
        """
        # Extract features
        image_features = self.image_encoder(image)
        image_features = image_features.view(image_features.size(0), -1)
        image_features = self.image_projection(image_features)
        
        clinical_features = self.clinical_encoder(clinical)
        clinical_features = self.clinical_projection(clinical_features)
        
        # Compute attention weights
        combined = torch.cat([image_features, clinical_features], dim=1)
        attention_weights = self.attention(combined)
        
        # Apply attention
        weighted_image = image_features * attention_weights[:, 0:1]
        weighted_clinical = clinical_features * attention_weights[:, 1:2]
        
        # Combine and classify
        fused = weighted_image + weighted_clinical
        output = self.classifier(fused)
        
        return output, attention_weights


# ============================================================================
# VISION TRANSFORMER (ViT) for Medical Imaging
# ============================================================================

class VisionTransformerClassifier(nn.Module):
    """
    Vision Transformer for image classification
    Particularly effective for larger images and when sufficient data is available
    """
    
    def __init__(self,
                 num_classes: int,
                 image_size: int = 224,
                 patch_size: int = 16,
                 in_channels: int = 1,
                 embed_dim: int = 768,
                 num_heads: int = 12,
                 num_layers: int = 12,
                 mlp_ratio: int = 4,
                 dropout_rate: float = 0.1):
        """
        Initialize Vision Transformer
        
        Args:
            num_classes: Number of output classes
            image_size: Size of input image (assumes square)
            patch_size: Size of each patch
            in_channels: Number of input channels
            embed_dim: Embedding dimension
            num_heads: Number of attention heads
            num_layers: Number of transformer layers
            mlp_ratio: MLP hidden dim ratio
            dropout_rate: Dropout probability
        """
        super(VisionTransformerClassifier, self).__init__()
        
        self.num_patches = (image_size // patch_size) ** 2
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        
        # Patch embedding
        self.patch_embed = nn.Conv2d(
            in_channels, embed_dim,
            kernel_size=patch_size, stride=patch_size
        )
        
        # Position embeddings
        self.pos_embed = nn.Parameter(
            torch.randn(1, self.num_patches + 1, embed_dim)
        )
        
        # Class token
        self.cls_token = nn.Parameter(torch.randn(1, 1, embed_dim))
        
        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * mlp_ratio,
            dropout=dropout_rate,
            batch_first=True
        )
        
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers
        )
        
        # Classification head
        self.head = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, num_classes)
        )
        
        logger.info(f"Initialized Vision Transformer with {num_layers} layers")
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass
        
        Args:
            x: Input tensor (batch_size, channels, height, width)
            
        Returns:
            Output tensor (batch_size, num_classes)
        """
        batch_size = x.shape[0]
        
        # Patch embedding
        x = self.patch_embed(x)  # (B, embed_dim, H/P, W/P)
        x = x.flatten(2).transpose(1, 2)  # (B, num_patches, embed_dim)
        
        # Add class token
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)
        x = torch.cat([cls_tokens, x], dim=1)
        
        # Add position embeddings
        x = x + self.pos_embed
        
        # Transformer encoding
        x = self.transformer(x)
        
        # Classification from class token
        cls_output = x[:, 0]
        output = self.head(cls_output)
        
        return output


# ============================================================================
# MODEL FACTORY
# ============================================================================

def create_model(model_type: str,
                num_classes: int,
                **kwargs) -> nn.Module:
    """
    Factory function to create models
    
    Args:
        model_type: Type of model to create
        num_classes: Number of output classes
        **kwargs: Additional arguments for specific models
        
    Returns:
        Initialized model
    """
    models_dict = {
        'resnet_classifier': ResNetClassifier,
        'resnet_regressor': ResNetRegressor,
        'efficientnet': EfficientNetClassifier,
        'custom_cnn': CustomCNN,
        'multimodal_fusion': MultimodalFusionNetwork,
        'multimodal_attention': MultimodalAttentionNetwork,
        'vision_transformer': VisionTransformerClassifier,
    }
    
    if model_type not in models_dict:
        raise ValueError(f"Unknown model type: {model_type}")
    
    model_class = models_dict[model_type]
    
    return model_class(num_classes=num_classes, **kwargs)


if __name__ == "__main__":
    logger.info("Multimodal Models Module Ready")
