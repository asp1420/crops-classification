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

import os
import rasterio
import numpy as np

from tqdm import tqdm
from utils.rasters import read_raster
from utils.logger import Logger
from dataclasses import dataclass
from jsonargparse import CLI
from numpy import ndarray
from typing import ClassVar, Any


@dataclass
class StackRasterChannels:
    """
    Concatenates multiple single-band raster files into a single multi-band raster.

    This class reads raster files in a specified order, merges them channel-wise,
    and saves the result as a single multichannel GeoTIFF. It preserves metadata 
    from the first raster and applies it to the output file.
    """
    buffer: ClassVar[ndarray] = None
    profile: ClassVar[dict[str, Any]] = None

    def __merge_rasters(self, path: str, order: list[str]) -> None:
        """
        Read and concatenate rasters from the given path following the specified order.

        Args:
            path: Directory containing raster files.
            order: List of raster filenames specifying the concatenation order.
        """
        for file_name in tqdm(order, ascii=True, ncols=75, desc='🔗 Joining ...'):
            raster, profile = read_raster(
                path=os.path.join(path, file_name)
            )
            self.__concat(data=raster, profile=profile)

    def __concat(self, data: ndarray, profile: dict[str, Any]) -> None:
        """
        Concatenate the given raster data to the internal buffer.

        Args:
            data: Raster data as a NumPy array.
            profile: Raster profile (metadata) dictionary.
        """
        if self.buffer is None:
            self.buffer = data
            self.profile = profile
        else:
            self.buffer = np.concatenate([self.buffer, data], axis=-1)

    def __save_raster(self, output: str) -> None:
        """
        Save the concatenated raster buffer to a single multichannel GeoTIFF file.

        Args:
            output: Output directory to save the merged raster.
        """
        channels = self.buffer.shape[-1]
        self.buffer = np.transpose(self.buffer, (2, 0, 1))
        self.profile.update(count=channels, nodata=0, compress='deflate', BIGTIFF="YES")
        os.makedirs(output, exist_ok=True)
        with rasterio.open(os.path.join(output, 'merge.tif'), 'w', **self.profile) as dst:
            dst.write(self.buffer)
            Logger.info(f'💾 Saved file into {output}')

    def stack(self, path: str, order: list[str], output: str) -> None:
        """
        Merge multiple single-channel rasters into one multi-channel raster.

        Args:
            path: Path to the directory containing raster files.
            order: List of filenames indicating the order of channels in the output.
            output: Path to the output directory where the result will be saved.
        """
        Logger.info('🚀 Merging into multi-channel raster ...')
        self.__merge_rasters(path=path, order=order)
        self.__save_raster(output=output)


if __name__ == "__main__":
    CLI(StackRasterChannels)
