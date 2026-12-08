"""Compact edge student & high-capacity teacher model factory for WeedDetect-AI Track B."""
from __future__ import annotations

from collections import OrderedDict
from typing import Any, Dict, Tuple

import numpy as np
import timm
from timm.utils.model import reparameterize_model
import torch
import torch.nn as nn

# Empirically benchmarked <= 10 MB Static INT8 champion (8.31 MB QOperator / 17.1 ms CPU, native 256x256)
DEFAULT_STUDENT_BACKBONE = "mobilenetv4_conv_medium.e500_r256_in1k"
DEFAULT_TEACHER_BACKBONE = "convnext_small.fb_in22k_ft_in1k"


def build_model(
    backbone: str = DEFAULT_STUDENT_BACKBONE,
    num_classes: int = 9,
    pretrained: bool = True,
    drop_rate: float = 0.15,
    drop_path_rate: float = 0.0,
) -> nn.Module:
    """Build a timm classification backbone with custom head."""
    kwargs: Dict[str, Any] = {
        "pretrained": pretrained,
        "num_classes": num_classes,
        "drop_rate": drop_rate,
    }
    if drop_path_rate > 0.0:
        kwargs["drop_path_rate"] = drop_path_rate
    return timm.create_model(backbone, **kwargs)


def forward_with_features(net: nn.Module, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return (logits, penultimate_embedding) cleanly across timm CNN/ViT/Hybrid backbones."""
    feats = net.forward_features(x)
    pre_logits = net.forward_head(feats, pre_logits=True)
    logits = net.forward_head(feats, pre_logits=False)
    if pre_logits.ndim == 4:
        pre_logits = pre_logits.flatten(1)
    elif pre_logits.ndim == 3:
        pre_logits = pre_logits.mean(dim=1)
    return logits, pre_logits


def get_embedding_dim(net: nn.Module, img_size: int = 256) -> int:
    """Infer penultimate embedding dimension via a lightweight CPU forward pass."""
    was_training = net.training
    device = next(net.parameters()).device
    net.eval()
    with torch.no_grad():
        dummy = torch.zeros(1, 3, img_size, img_size, device=device)
        _, emb = forward_with_features(net, dummy)
    if was_training:
        net.train()
    return int(emb.shape[-1])


def reparameterize_if_supported(net: nn.Module) -> nn.Module:
    """Fuse multi-branch blocks (MobileOne / RepViT / FastViT) for fast CPU inference & clean INT8."""
    try:
        return reparameterize_model(net).eval()
    except Exception:
        return net.eval()


def fuse_logit_bias(net: nn.Module, bias_delta: np.ndarray | torch.Tensor) -> nn.Module:
    """Fuse a 9-class Macro-F1 logit bias directly into the final Linear classifier (zero inference cost)."""
    clf = net.get_classifier()
    linear: nn.Linear | None = None
    if isinstance(clf, nn.Linear):
        linear = clf
    elif isinstance(clf, nn.Sequential):
        for mod in reversed(list(clf.modules())):
            if isinstance(mod, nn.Linear):
                linear = mod
                break
    else:
        for mod in reversed(list(clf.modules())):
            if isinstance(mod, nn.Linear):
                linear = mod
                break

    if linear is None:
        raise RuntimeError(f"Could not locate final nn.Linear classifier in {type(clf).__name__}")

    delta = torch.as_tensor(bias_delta, dtype=linear.weight.dtype, device=linear.weight.device)
    if linear.bias is None:
        linear.bias = nn.Parameter(delta.clone())
    else:
        with torch.no_grad():
            linear.bias.add_(delta)
    return net


def load_checkpoint(
    path: str,
    device: torch.device | str = "cpu",
    num_classes: int = 9,
    backbone: str | None = None,
) -> Tuple[nn.Module, Dict[str, Any]]:
    """Load checkpoint metadata and weights into eval-mode model."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    meta: Dict[str, Any] = {}
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        state = ckpt["model_state_dict"]
        meta = {k: v for k, v in ckpt.items() if k != "model_state_dict"}
        resolved_backbone = backbone or ckpt.get("backbone", DEFAULT_STUDENT_BACKBONE)
    else:
        state = ckpt
        resolved_backbone = backbone or DEFAULT_STUDENT_BACKBONE

    model = build_model(
        backbone=resolved_backbone,
        num_classes=num_classes,
        pretrained=False,
        drop_rate=0.0,
    )
    cleaned = OrderedDict((k.replace("module.", "", 1), v) for k, v in state.items())
    model.load_state_dict(cleaned, strict=True)
    meta["backbone"] = resolved_backbone
    return model.to(device).eval(), meta


def count_parameters(model: nn.Module) -> int:
    """Count total trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
