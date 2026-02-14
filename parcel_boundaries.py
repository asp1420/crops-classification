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
import cv2
import numpy as np
import rasterio

from jsonargparse import CLI
from dataclasses import dataclass
from utils.rasters import read_raster
from utils.logger import Logger
from numpy import ndarray
from typing import Any


@dataclass
class ExtractBoundarieCrops:
    """
    Tool for extracting parcel boundaries from segmentation raster files.
    
    This class processes raster images where parcels are segmented, and extracts their
    boundaries using morphological operations. The output is a new raster highlighting 
    only the parcel edges.
    """

    def _clean_crops(self, raster: ndarray) -> ndarray:
        """
        Extract parcel boundaries using a morphological dilation operation.

        The difference between a dilated raster and the original highlights edges,
        effectively isolating parcel boundaries.

        Args:
            raster (ndarray): Input 2D raster array containing parcel segmentation.

        Returns:
            ndarray: A single-channel raster array highlighting parcel boundaries.
        """
        kernel = np.ones((3, 3), np.uint8)
        dilation = cv2.dilate(raster, kernel, iterations=1)
        raster = dilation - raster
        raster = np.expand_dims(raster, 0)
        return raster

    def _save_raster(self,
        raster: ndarray,
        profile: dict[str, Any],
        output: str
    ) -> None:
        """
        Save the boundary raster as a GeoTIFF file.

        Args:
            raster (ndarray): The boundary-highlighted raster to save.
            profile (dict): Metadata profile for the raster (e.g., CRS, transform).
            output (str): Output directory path to save the 'processed.tif' file.
        """
        filename = os.path.join(output, 'processed.tif')
        with rasterio.open(filename, 'w', **profile) as dst:
            dst.write(raster)
            Logger.info(f'💾 Saved raster into {filename}')

    def process(self, rastername: str) -> None:
        """
        Run the parcel boundary extraction process.

        This method reads the input raster, extracts parcel boundaries, and writes
        the result to a file in the same directory as the input.

        Args:
            rastername (str): Full path to the raster file to be processed.
        """
        Logger.info('🚀 Processing parcel boundary extraction ...')
        raster, profile = read_raster(path=rastername)
        raster = np.squeeze(raster)
        raster = self._clean_crops(raster=raster)
        outputpath = rastername.split(os.sep)[:-1]
        outputpath = os.sep.join(outputpath)
        self._save_raster(raster=raster, profile=profile, output=outputpath)


if __name__ == '__main__':
    CLI(ExtractBoundarieCrops)
