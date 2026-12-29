"""Single shared ConvNeXt-B, compatible with the released SinGeo state dict."""

import os

import numpy as np
import timm
import torch
import torch.nn as nn

BACKBONE = "convnext_base.fb_in22k_ft_in1k_384"


class TimmModel_SinGeo(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        weights = os.environ.get("SIN_GEO_CONVNEXT")
        overlay = {"file": weights} if pretrained and weights else None
        self.model = timm.create_model(
            BACKBONE, pretrained=pretrained, pretrained_cfg_overlay=overlay, num_classes=0
        )
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))

    def get_config(self):
        return timm.data.resolve_model_data_config(self.model)

    def set_grad_checkpointing(self, enable=True):
        self.model.set_grad_checkpointing(enable)

    def forward(self, query, augmented=None, reference=None, rotated=None):
        if augmented is None:
            return self.model(query)
        return tuple(self.model(x) for x in (query, augmented, reference, rotated))
