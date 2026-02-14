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

import rasterio
import numpy as np

from numpy import ndarray
from rasterio import Affine
from typing import Any


def read_raster(path: str) -> tuple[ndarray, dict[str, Any]]:
    """Read a raster file and return data with metadata profile.

    Args:
        path (str): Path to raster file (e.g., GeoTIFF).

    Returns:
        tuple: (raster_array, profile) where raster_array has shape (height, width, channels)
            with dtype uint8, and profile contains rasterio metadata.
    """
    with rasterio.open(path) as src:
        raster = src.read()
        profile = src.profile
    raster = np.transpose(raster, (1, 2, 0))
    raster = raster.astype(np.uint8)
    return raster, profile

def read_raster_affine(path: str) -> tuple[ndarray, Affine]:
    """Read a raster file and return data with affine transformation.

    Args:
        path (str): Path to raster file (e.g., GeoTIFF).

    Returns:
        tuple: (raster_array, affine_transform) where raster_array has shape
            (channels, height, width) and affine_transform is the geospatial transform.
    """
    with rasterio.open(path) as src:
        raster = src.read()
        transform = src.transform
    return raster, transform


def read_raster_profile(path: str) -> tuple[ndarray, dict[str, Any]]:
    """Read a raster file and return data with metadata profile.

    Args:
        path (str): Path to raster file (e.g., GeoTIFF).

    Returns:
        tuple: (raster_array, profile) where raster_array has shape (channels, height, width)
            and profile contains rasterio metadata.
    """
    with rasterio.open(path) as src:
        raster = src.read()
        profile = src.profile
    return raster, profile
