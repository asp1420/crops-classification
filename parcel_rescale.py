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
import warnings

from tqdm import tqdm
from jsonargparse import CLI
from dataclasses import dataclass
from utils.rasters import read_raster_profile
from numpy import ndarray
from utils.logger import Logger
warnings.filterwarnings('ignore')


@dataclass
class RasterRescale:
    """
    Rescales raster data values for Sentinel-1 or Sentinel-2 imagery.
    """

    def __cast_sentinel1(self, raster: ndarray):
        """
        Rescale Sentinel-1 raster by multiplying values by 1000 and casting to Int16.

        Args:
            raster: Input raster data as a NumPy array.

        Returns:
            Rescaled raster as Int16 NumPy array.
        """
        result = np.floor(raster * 1000)
        result = result.astype(np.int16)
        return result

    def __cast_sentinel2(self, raster: ndarray):
        """
        Cast Sentinel-2 raster directly to Int16.

        Args:
            raster: Input raster data as a NumPy array.

        Returns:
            Raster cast to Int16 NumPy array.
        """
        result = raster.astype(np.int16)
        return result

    def rescale(
            self,
            is_sentinel1: bool,
            rastersdir: str,
            output: str
        ):
        """
        Rescale all raster files in a directory and save them with updated compression settings.

        Args:
            is_sentinel1: Whether the rasters are from Sentinel-1 (True) or Sentinel-2 (False).
            rastersdir: Directory containing the input raster files.
            output: Directory where the rescaled rasters will be saved (created if it doesn't exist).
        """
        Logger.info('🚀 Running rasters rescale ...')
        rasters_list = [os.path.join(rastersdir, f) for f in os.listdir(rastersdir) if os.path.isfile(os.path.join(rastersdir, f))]
        for rastername in tqdm(rasters_list, ncols=100, ascii=True):
            raster, profile = read_raster_profile(path=rastername)
            if is_sentinel1:
                raster = self.__cast_sentinel1(raster=raster)
            else:
                raster = self.__cast_sentinel2(raster=raster)
            profile.update(type='Int16', compress='lzw', zlevel='9', predictor='2', tiled='YES', BIGTIFF='YES')
            name = rastername.split(os.sep)[-1]
            name, ext = os.path.splitext(name)
            os.makedirs(output, exist_ok=True)
            new_name = name + '_rescaled' + ext
            with rasterio.open(
                os.path.join(output, new_name), 'w', **profile
            ) as ptr:
                ptr.write(raster)
        Logger.info(f'💾 Rasters saved in {output}')


if __name__ == '__main__':
    CLI(RasterRescale)

