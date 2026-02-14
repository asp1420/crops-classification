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
import pandas as pd

from datasets.cropbasedataset import CropBaseDataset
from sklearn.utils.class_weight import compute_class_weight
from torch import Tensor
from numpy import ndarray
from typing import Tuple, List


class CropTrainDataset(CropBaseDataset):
    """Dataset for crop classification training with balanced class weights.

    Loads temporal statistics data for crops, provides access to spectral time-series
    sequences, and computes balanced class weights to handle data imbalance.
    """

    def __init__(self, filename: str, channels: List[str]) -> None:
        """Initialize training dataset and compute class weights.

        Args:
            filename (str): CSV file path containing temporal statistics.
            channels (List[str]): List of spectral channel names to extract.
        """
        super().__init__(filename, channels)
        self.class_weight = compute_class_weight(
            class_weight='balanced',
            classes=pd.unique(self.data.encoded_crop),
            y=self.data.encoded_crop
        )

    def __getitem__(self, idx: int) -> Tuple[Tensor, Tensor]:
        """Get a training sample with spectral time-series and crop label.

        Args:
            idx (int): Index of the sample to retrieve.

        Returns:
            tuple: (tensor, target) where tensor is spectral time-series of shape
                (num_channels, sequence_length) and target is the crop class label.
        """
        data = self.data[self.data.idx == self.ids[idx]]
        label = np.unique(data.encoded_crop.values).item()
        channels_map = {k: None for k in self.channels}
        for channel, _ in channels_map.items():
            serie = self.get_channel_values(data=data, channel=channel)
            channels_map.update({channel: serie})
        values = list(channels_map.values())
        values = np.array(values)
        tensor = torch.from_numpy(values).float() # [feature_size, seq_len]
        target = torch.tensor(data=label).long()
        return tensor, target


    def get_class_weight(self) -> ndarray:
        """Get balanced class weights for loss computation.

        Returns:
            ndarray: Computed class weights for all crop classes.
        """
        return self.class_weight
