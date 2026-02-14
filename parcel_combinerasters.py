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

from dataclasses import dataclass
from utils.rasters import read_raster
from jsonargparse import CLI
from numpy import ndarray
from typing import Any


@dataclass
class RasterPostPreprocess:

    def _process_rasters(
            self,
            raster1_name: str,
            raster2_name: str
        ) -> dict[str, Any]:
        raster1, resprofile = read_raster(path=raster1_name)
        raster2, _ = read_raster(path=raster2_name)
        assert raster1.shape == raster2.shape, 'Mismatch raster shape.'
        result = raster1 * raster2
        result = np.where(result >= 1, 1, 0)
        result = result.astype(np.uint8)
        result = np.transpose(result, (2, 0, 1))
        return result, resprofile

    def _save(
            self,
            raster: ndarray,
            output: str,
            output_filename: str,
            profile: dict[str, Any],
        ) -> None:
        os.makedirs(output, exist_ok=True)
        profile.update(compress='lzw')
        with rasterio.open(
            os.path.join(output, output_filename), 'w', **profile
        ) as ptr:
            ptr.write(raster)

    def combine(
            self,
            raster1_name: str,
            raster2_name: str,
            output: str,
            output_filename: str='postprocessed.tif'
        ) -> None:
        """
        Args:
            raster1_name: Full file name of raster # 1 (.tif).
            raster2_name: Full file name of raster # 2 (.tif).
            output: Output directory.
            output_filename: Output file name (add .tif as extension).
        """
        mask, profile = self._process_rasters(
            raster1_name=raster1_name,
            raster2_name=raster2_name
        )
        self._save(
            raster=mask,
            profile=profile,
            output=output,
            output_filename=output_filename
        )


if __name__ == '__main__':
    CLI(RasterPostPreprocess)
