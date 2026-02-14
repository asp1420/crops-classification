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

from datasets.cropbasedataset import CropBaseDataset
from torch import Tensor
from typing import Tuple, List


class CropPredictDataset(CropBaseDataset):
    """Dataset for crop classification inference without labels.

    Loads temporal statistics data for crops and provides access to spectral
    time-series sequences. Designed for prediction phase where labels are not available.
    """

    def __init__(self, filename: str, channels: List[str], device: str) -> None:
        """Initialize prediction dataset.

        Args:
            filename (str): CSV file path containing temporal statistics.
            channels (List[str]): List of spectral channel names to extract.
            device (str): PyTorch device for tensor placement ('cuda' or 'cpu').
        """
        super().__init__(filename, channels)
        self.device = device

    def __getitem__(self, idx: int) -> Tuple[Tensor, Tensor]:
        """Get a prediction sample with spectral time-series and parcel ID.

        Args:
            idx (int): Index of the sample to retrieve.

        Returns:
            tuple: (tensor, fid) where tensor is spectral time-series of shape
                (num_channels, sequence_length) and fid is the parcel feature ID.
        """
        data = self.data[self.data.idx == self.ids[idx]]
        fid = np.unique(data.fid.values).item()
        channels_map = {k: None for k in self.channels}
        for channel, _ in channels_map.items():
            serie = self.get_channel_values(data=data, channel=channel)
            channels_map.update({channel: serie})
        values = list(channels_map.values())
        values = np.array(values)
        tensor = torch.tensor(values, device=self.device).float() # [feature_size, seq_len]
        fid = torch.tensor(fid).long()
        return tensor, fid
