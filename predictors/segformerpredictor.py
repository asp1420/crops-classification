#==============================================================================
# Instituto de Información Estadística y Geografíca de Jalisco (2026)
# Authors: Abraham Sánchez, Ulises Moya, Alejandro Zarate, Héctor Moreno
# Description:
#   In this project, we present a comprehensive approach that integrates
#   various parcel segmentation techniques with time-series models to analyze
#   and classify the temporal patterns of diverse agricultural crops in
#   Jalisco, Mexico. Our focus encompasses seven key crop classes: Avocado,
#   Agave, Corn grain, Citrus fruits, Banana, Sugarcane, and Mango. By
#   leveraging advanced segmentation methods, we aim to accurately delineate
#   agricultural parcels, which will serve as the foundation for applying
#   time-series models.
#
# License: MIT
#==============================================================================

import torch
import numpy as np
import torch.nn.functional as F

from dataclasses import dataclass
from scipy.ndimage import binary_closing
from predictors.basepredictor import BasePredictor, ModelType
from modules.segformermodule import SegModule
from numpy import ndarray
from torch import Tensor


@dataclass
class SegFormerPredictor(BasePredictor):
    """Semantic segmentation predictor using SegFormer architecture.

    Performs parcel boundary segmentation using a fine-tuned SegFormer model.
    Applies post-processing including sigmoid thresholding and binary morphological
    closing to produce clean segmentation masks.
    """
    score_threshold: float

    def load_model(self, model_name: str) -> SegModule:
        """Load SegFormer model from checkpoint.

        Args:
            model_name (str): Path to model checkpoint file.

        Returns:
            SegModule: Loaded model in evaluation mode.
        """
        model = SegModule.load_from_checkpoint(checkpoint_path=model_name)
        model.to(self.device)
        model.eval()
        return model

    def forward(
        self,
        tensor: Tensor,
        model: ModelType
    ) -> ndarray:
        """Perform semantic segmentation inference on a tile.

        Passes tensor through model, upsamples logits, applies sigmoid thresholding,
        and post-processes with morphological closing to produce clean mask.

        Args:
            tensor (Tensor): Input batch tensor of shape (batch, channels, height, width).
            model (ModelType): SegFormer model instance.

        Returns:
            ndarray: Binary segmentation mask of shape (height, width, 1).
        """
        _, outputs = model(tensor)
        unsampled = F.interpolate(outputs, size=(256, 256), mode='bilinear', align_corners=False)
        unsqueeze = torch.squeeze(unsampled, dim=0).squeeze(dim=0)
        sig = F.sigmoid(unsqueeze)
        mask_sig = sig.detach().cpu().numpy()
        mask = np.where(mask_sig >= 0.8, 1, 0).astype(np.uint8)
        mask = binary_closing(input=mask).astype(np.uint8)
        return np.expand_dims(mask, axis=-1)
