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


def format_tensors_for_metrics(outputs, targets, device='cpu'):
    """Convert Mask R-CNN outputs and targets to comparable metric tensors.

    Extracts instance masks from model predictions, applies confidence thresholding,
    aggregates masks by summing, and returns formatted tensors for Jaccard Index
    computation.

    Args:
        outputs (list): List of prediction dictionaries from Mask R-CNN containing
            'scores' and 'masks' keys.
        targets (list): List of target dictionaries containing ground truth 'masks'.
        device (str, optional): Device for output tensors ('cpu' or 'cuda'). Default is 'cpu'.

    Returns:
        tuple: (preds_tensor, labels_tensor) where both are torch tensors of shape
            (batch_size, height, width) with values 0-1 for metric computation.
    """
    outputs = [{k: v.to('cpu') for k, v in t.items()} for t in outputs]
    targets = [{k: v.to('cpu') for k, v in t.items()} for t in targets]
    preds, labels = list(), list()
    for output, target in zip(outputs, targets):
        # outputs extraction
        scores = output['scores'].detach().numpy()
        output_masks = output['masks'].detach().numpy()
        threshold_chosen = len(np.where(scores >= 0.5)[-1].tolist())
        if output_masks.ndim == 4:
                output_masks = np.squeeze(output_masks, axis=1)
        output_masks = output_masks[:threshold_chosen+1]
        output_masks = np.sum(output_masks, axis=0)
        output_masks = np.where(output_masks > 1.0, 1.0, output_masks)
        preds.append(output_masks)
        # Targets extraction
        label = target['masks'].detach().numpy().astype(np.float32)
        label = np.sum(label, axis=0)
        labels.append(label)
    preds = torch.tensor(np.array(preds), device=device).float()
    labels = torch.tensor(np.array(labels), device=device).float()
    return preds, labels