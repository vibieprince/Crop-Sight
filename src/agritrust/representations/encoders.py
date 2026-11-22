"""
Encoder definitions for Phase A Foundation Representation Benchmark.
Supports frozen feature extraction for DINOv2-small and ConvNeXt-Tiny.
"""

import os
from typing import Tuple, Dict, Any, Union
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms
import torchvision.models as models

# Enforce offline mode to prevent unwanted network calls in sandboxed execution
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

try:
    from transformers import AutoImageProcessor, AutoModel
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False


class BaseFeatureEncoder(nn.Module):
    """Abstract base class for frozen feature encoders."""
    
    def __init__(self, embedding_dim: int, device: str = "cpu"):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.device = torch.device(device)
    
    def extract_features(self, images: list) -> torch.Tensor:
        """Extract embeddings for a list of PIL Images."""
        raise NotImplementedError


class DINOv2Encoder(BaseFeatureEncoder):
    """
    Frozen DINOv2 feature extractor.
    Model ID: facebook/dinov2-small (ViT-S/14, 22.06M params, embedding_dim=384).
    """
    
    def __init__(self, model_id: str = "facebook/dinov2-small", device: str = "cpu"):
        super().__init__(embedding_dim=384, device=device)
        if not TRANSFORMERS_AVAILABLE:
            raise ImportError("The 'transformers' library is required to load DINOv2.")
        
        self.processor = AutoImageProcessor.from_pretrained(model_id, local_files_only=True)
        self.model = AutoModel.from_pretrained(model_id, local_files_only=True)
        self.model.to(self.device)
        self.model.eval()
        
        # Freeze all parameters
        for p in self.model.parameters():
            p.requires_grad = False
            
    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """Forward pass extracting [CLS] token representation."""
        outputs = self.model(pixel_values=pixel_values)
        # In DINOv2, the first token is the CLS representation
        cls_token = outputs.last_hidden_state[:, 0, :]
        return cls_token

    def extract_features(self, images: list, transform=None) -> torch.Tensor:
        """Process list of PIL Images and extract frozen embeddings."""
        if transform is not None:
            batch = torch.stack([transform(img) for img in images]).to(self.device)
        else:
            inputs = self.processor(images=images, return_tensors="pt")
            batch = inputs["pixel_values"].to(self.device)
        with torch.inference_mode():
            feats = self.forward(batch)
        return feats.cpu()


class ConvNeXtEncoder(BaseFeatureEncoder):
    """
    Frozen ConvNeXt-Tiny feature extractor.
    Model ID: torchvision.models.convnext_tiny (28.59M params, embedding_dim=768).
    Pretrained on ImageNet-1K (ConvNeXt_Tiny_Weights.DEFAULT).
    """
    
    def __init__(self, device: str = "cpu"):
        super().__init__(embedding_dim=768, device=device)
        weights = models.ConvNeXt_Tiny_Weights.DEFAULT
        self.transforms = weights.transforms()
        self.model = models.convnext_tiny(weights=weights)
        
        # Replace classifier with Identity to output global pooled feature vector
        self.model.classifier = nn.Identity()
        self.model.to(self.device)
        self.model.eval()
        
        # Freeze all parameters
        for p in self.model.parameters():
            p.requires_grad = False
            
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass extracting flattened pooled features."""
        feats = self.model(x)
        if feats.ndim == 4:
            feats = feats.flatten(1)
        return feats

    def extract_features(self, images: list, transform=None) -> torch.Tensor:
        """Process list of PIL Images and extract frozen embeddings."""
        t = transform if transform is not None else self.transforms
        batch = torch.stack([t(img) for img in images]).to(self.device)
        with torch.inference_mode():
            feats = self.forward(batch)
        return feats.cpu()


class EfficientNetB0Encoder(BaseFeatureEncoder):
    """
    Frozen EfficientNet-B0 feature extractor.
    Model ID: torchvision.models.efficientnet_b0 (5.29M params, embedding_dim=1280).
    Pretrained on ImageNet-1K (EfficientNet_B0_Weights.DEFAULT).
    """
    
    def __init__(self, device: str = "cpu"):
        super().__init__(embedding_dim=1280, device=device)
        weights = models.EfficientNet_B0_Weights.DEFAULT
        self.transforms = weights.transforms()
        self.model = models.efficientnet_b0(weights=weights)
        self.model.classifier = nn.Identity()
        self.model.to(self.device)
        self.model.eval()
        
        for p in self.model.parameters():
            p.requires_grad = False
            
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.model(x)
        if feats.ndim == 4:
            feats = feats.flatten(1)
        return feats

    def extract_features(self, images: list, transform=None) -> torch.Tensor:
        t = transform if transform is not None else self.transforms
        batch = torch.stack([t(img) for img in images]).to(self.device)
        with torch.inference_mode():
            feats = self.forward(batch)
        return feats.cpu()


class ResNet50Encoder(BaseFeatureEncoder):
    """
    Frozen ResNet-50 feature extractor.
    Model ID: torchvision.models.resnet50 (25.56M params, embedding_dim=2048).
    Pretrained on ImageNet-1K (ResNet50_Weights.DEFAULT).
    """
    
    def __init__(self, device: str = "cpu"):
        super().__init__(embedding_dim=2048, device=device)
        weights = models.ResNet50_Weights.DEFAULT
        self.transforms = weights.transforms()
        self.model = models.resnet50(weights=weights)
        self.model.fc = nn.Identity()
        self.model.to(self.device)
        self.model.eval()
        
        for p in self.model.parameters():
            p.requires_grad = False
            
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.model(x)
        if feats.ndim == 4:
            feats = feats.flatten(1)
        return feats

    def extract_features(self, images: list, transform=None) -> torch.Tensor:
        t = transform if transform is not None else self.transforms
        batch = torch.stack([t(img) for img in images]).to(self.device)
        with torch.inference_mode():
            feats = self.forward(batch)
        return feats.cpu()


def get_encoder(model_type: str, device: str = "cpu") -> BaseFeatureEncoder:
    """Factory function for instantiating frozen encoders."""
    model_type = model_type.lower()
    if model_type in ["dinov2", "dinov2_small", "dinov2-small"]:
        return DINOv2Encoder(device=device)
    elif model_type in ["convnext", "convnext_tiny", "convnext-tiny"]:
        return ConvNeXtEncoder(device=device)
    elif model_type in ["efficientnet", "efficientnet_b0", "efficientnet-b0"]:
        return EfficientNetB0Encoder(device=device)
    elif model_type in ["resnet", "resnet50", "resnet-50"]:
        return ResNet50Encoder(device=device)
    else:
        raise ValueError(f"Unknown encoder type '{model_type}'. Supported: 'dinov2', 'convnext', 'efficientnet_b0', 'resnet50'.")
