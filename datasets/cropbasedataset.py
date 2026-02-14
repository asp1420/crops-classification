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
import pandas as pd

from torch.utils.data import Dataset

from pandas import DataFrame
from numpy import ndarray
from typing import List


class CropBaseDataset(Dataset):
    """Base dataset class for crop temporal statistics.

    Loads temporal spectral data from CSV files, organizes samples by unique parcel IDs,
    and provides methods to extract interpolated spectral time-series for specific channels.
    """

    def __init__(self, data_file_name: str, channels: List[str]) -> None:
        """Initialize dataset with temporal statistics CSV and channel selection.

        Args:
            data_file_name (str): CSV file path containing temporal statistics with
                columns: idx (parcel ID), date, fid (feature ID), and spectral channels.
            channels (List[str]): List of spectral channel names to extract (e.g., ['vv_mean', 'B4']).
        """
        data = pd.read_csv(data_file_name)
        data.date = pd.to_datetime(data.date)
        self.data = data
        self.channels = channels
        self.ids = self.data.idx.to_list()

    def __len__(self) -> int:
        """Return the total number of unique parcels in the dataset.

        Returns:
            int: Number of unique parcel IDs.
        """
        return len(self.ids)

    def get_channel_values(self, data: DataFrame, channel: str) -> ndarray:
        """Extract and interpolate time-series values for a specific spectral channel.

        Sorts temporal data by date, performs barycentric interpolation to fill missing values,
        and returns a complete time-series array.

        Args:
            data (DataFrame): Subset of data for a single parcel containing temporal records.
            channel (str): Name of the spectral channel to extract.

        Returns:
            ndarray: Interpolated spectral values of dtype float32, sorted by date.
        """
        values = data.loc[:, [channel, 'date']]
        values = values.sort_values(by=['date'])[channel]
        serie = pd.Series(data=values, dtype=np.float32)
        serie = serie.interpolate('barycentric', limit_direction='both')
        serie = serie.to_numpy().astype(np.float32)
        return serie
