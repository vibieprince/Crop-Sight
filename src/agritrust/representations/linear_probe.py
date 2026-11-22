"""
Linear probe training module using PyTorch L-BFGS.
Implements exact, deterministic L2-regularized multinomial logistic regression
with balanced class weighting and standardized feature normalization.
"""

from typing import Dict, Any, Tuple, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class LinearProbe(nn.Module):
    """Linear classification head operating on frozen visual embeddings."""
    
    def __init__(self, in_features: int, num_classes: int):
        super().__init__()
        self.in_features = in_features
        self.num_classes = num_classes
        self.linear = nn.Linear(in_features, num_classes, bias=True)
        # Initialize weights deterministically
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


class LinearProbeTrainer:
    """Trains a linear probe with L2 regularization using L-BFGS."""
    
    def __init__(
        self,
        num_classes: int = 12,
        l2_reg: float = 1.0,
        max_iter: int = 500,
        normalize_embeddings: bool = True,
        class_weight: str = "balanced"
    ):
        self.num_classes = num_classes
        self.l2_reg = l2_reg
        self.max_iter = max_iter
        self.normalize_embeddings = normalize_embeddings
        self.class_weight = class_weight
        self.mean_ = None
        self.std_ = None
        self.probe = None

    def _compute_class_weights(self, y: torch.Tensor) -> torch.Tensor:
        """Compute balanced class weights inversely proportional to class frequencies."""
        counts = torch.bincount(y, minlength=self.num_classes).float()
        total = len(y)
        weights = torch.zeros(self.num_classes)
        for c in range(self.num_classes):
            if counts[c] > 0:
                weights[c] = total / (self.num_classes * counts[c])
            else:
                weights[c] = 0.0
        return weights

    def fit(self, X_train: torch.Tensor, y_train: torch.Tensor) -> "LinearProbeTrainer":
        """
        Fits the linear probe using L-BFGS.
        X_train: (N, D) tensor
        y_train: (N,) tensor
        """
        N, D = X_train.shape
        X = X_train.float().clone()
        y = y_train.long().clone()
        
        # 1. Feature normalization
        if self.normalize_embeddings:
            self.mean_ = X.mean(dim=0, keepdim=True)
            self.std_ = X.std(dim=0, keepdim=True)
            self.std_[self.std_ < 1e-6] = 1.0
            X = (X - self.mean_) / self.std_
            
        # 2. Setup model and loss
        self.probe = LinearProbe(in_features=D, num_classes=self.num_classes)
        
        if self.class_weight == "balanced":
            class_weights = self._compute_class_weights(y)
            criterion = nn.CrossEntropyLoss(weight=class_weights)
        else:
            criterion = nn.CrossEntropyLoss()
            
        optimizer = torch.optim.LBFGS(
            self.probe.parameters(),
            lr=1.0,
            max_iter=self.max_iter,
            tolerance_grad=1e-5,
            tolerance_change=1e-9,
            history_size=10,
            line_search_fn="strong_wolfe"
        )
        
        def closure():
            optimizer.zero_grad()
            logits = self.probe(X)
            ce_loss = criterion(logits, y)
            
            # L2 weight regularization: 0.5 * l2_reg * ||W||_F^2
            l2_loss = 0.5 * self.l2_reg * torch.sum(self.probe.linear.weight ** 2)
            total_loss = ce_loss + l2_loss
            total_loss.backward()
            return total_loss
            
        optimizer.step(closure)
        return self

    def predict_logits(self, X: torch.Tensor) -> torch.Tensor:
        """Computes unnormalized logits for input features."""
        if self.probe is None:
            raise RuntimeError("Linear probe is not fitted yet.")
        X = X.float().clone()
        if self.normalize_embeddings and self.mean_ is not None and self.std_ is not None:
            X = (X - self.mean_) / self.std_
        with torch.no_grad():
            logits = self.probe(X)
        return logits

    def predict_proba(self, X: torch.Tensor) -> torch.Tensor:
        """Computes softmax probabilities."""
        logits = self.predict_logits(X)
        return F.softmax(logits, dim=-1)

    def predict(self, X: torch.Tensor) -> torch.Tensor:
        """Predicts argmax class indices."""
        proba = self.predict_proba(X)
        return torch.argmax(proba, dim=-1)
