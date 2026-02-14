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

import numpy as np

from dataclasses import dataclass
from predictors.basepredictor import BasePredictor, ModelType
from modules.mrcnnmodule import MRCNNModule
from numpy import ndarray
from torch import Tensor


@dataclass
class MRCNNPredictor(BasePredictor):
    """Instance segmentation predictor using Mask R-CNN architecture.

    Performs parcel boundary segmentation using a fine-tuned Mask R-CNN model.
    Applies instance score filtering and mask thresholding to produce clean
    segmentation masks.
    """
    score_threshold: float

    def load_model(self, model_name: str) -> MRCNNModule:
        """Load Mask R-CNN model from checkpoint.

        Args:
            model_name (str): Path to model checkpoint file.

        Returns:
            MRCNNModule: Loaded model in evaluation mode.
        """
        model = MRCNNModule.load_from_checkpoint(checkpoint_path=model_name)
        model.to(self.device)
        model.eval()
        return model

    def forward(
        self,
        tensor: Tensor,
        model: ModelType) -> ndarray:
        """Perform instance segmentation inference on a tile.

        Passes tensor through model, filters instances by score threshold,
        aggregates masks, and applies confidence thresholding.

        Args:
            tensor (Tensor): Input batch tensor of shape (batch, channels, height, width).
            model (ModelType): Mask R-CNN model instance.

        Returns:
            ndarray: Aggregated binary segmentation mask of shape (height, width, 1).
        """
        outputs = model(tensor)
        for output in outputs:
            buffer = np.zeros(tensor.shape[2:]+(1,), dtype=np.uint8)
            scores = output['scores'].detach().cpu().numpy().tolist()
            masks = output['masks'].detach().cpu().numpy()
            for score, mask in zip(scores, masks):
                if score < self.score_threshold:
                    continue
                mask = np.transpose(mask, (1, 2, 0))
                mask = np.where(mask > 0.9, 1, 0)
                mask = mask.astype(np.uint8)
                buffer += mask
            buffer = np.where(buffer >= 1, 1, 0).astype(np.uint8)
        return buffer
