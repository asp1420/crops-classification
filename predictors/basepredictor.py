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
import gc
import torch
import rasterio
import numpy as np

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum, auto
from tqdm import tqdm
from os import walk
from os.path import join
from os.path import splitext
from rasterio.merge import merge
from modules.mrcnnmodule import MRCNNModule
from modules.segformermodule import SegModule
from utils.logger import Logger
from torch import Tensor
from numpy import ndarray
from typing import Any


ALLOWED_EXTENSIONS: list[str] = ['.tif', '.tiff']
type ModelType = MRCNNModule | SegModule


class SegModelType(Enum):
    MRCNN = auto()
    SEGFORMER = auto()


@dataclass
class BasePredictor(ABC):
    """Abstract base class for parcel boundary segmentation prediction.

    Provides common functionality for instance segmentation and semantic segmentation
    models to detect and segment agricultural parcel boundaries in satellite imagery.
    Handles raster I/O, tile-based inference, and result merging.
    """
    tiles_path: str
    image_height: int
    image_width: int
    model_name: str
    output_path: str

    def __post_init__(self):
        """Initialize device for model inference (GPU or CPU)."""
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    @abstractmethod
    def forward(
        self,
        tensor: list[Tensor],
        model: ModelType,
        chunks: dict[tuple[int, int], ndarray],
        positions: list[tuple[int, int]]) -> None:
        """Forward pass through segmentation model (to be implemented by subclasses).

        Args:
            tensor (list[Tensor]): Input tensor batch.
            model (ModelType): Segmentation model instance.
            chunks (dict): Dictionary mapping positions to image chunks.
            positions (list): List of chunk positions in the full raster.
        """
        ...

    @classmethod
    def read_raster(cls, path: str) -> tuple[ndarray, dict[str, Any]]:
        """Read a raster file and return data with metadata.

        Args:
            path (str): Path to raster file (GeoTIFF, etc).

        Returns:
            tuple: (raster_array, rasterio_profile) where raster_array has shape
                (height, width, channels) and profile contains raster metadata.
        """
        with rasterio.open(path) as src:
            raster = src.read()
            profile = src.profile
        raster = np.transpose(raster, (1, 2, 0))
        return raster, profile

    def get_file_names(self, path: str) -> dict[str, str]:
        """Recursively find all raster files in directory.

        Args:
            path (str): Root directory to search.

        Returns:
            dict: Mapping of file names to their containing directories.
        """
        files_path = dict()
        for root, _, files in walk(path):
            for file_name in files:
                _, ext = splitext(file_name)
                if ext.lower() in ALLOWED_EXTENSIONS:
                    files_path.update({file_name: root})
        return files_path

    def get_result_match_file_names(
        self,
        raster_path: str,
        mask_path: str) -> tuple[dict[str, str], dict[str, str]]:
        """Find matching raster and mask files from two directories.

        Args:
            raster_path (str): Directory containing input raster files.
            mask_path (str): Directory containing mask/prediction files.

        Returns:
            tuple: (raster_files_dict, mask_files_dict) mapping file names to directories.
        """
        raster_files_path = dict()
        result_files_path = dict()
        for root, _, files in walk(raster_path):
            for file_name in files:
                _, ext = splitext(file_name)
                if ext.lower() in ALLOWED_EXTENSIONS:
                    raster_files_path.update({file_name: root})
        for root, _, files in walk(mask_path):
            for file_name in files:
                _, ext = splitext(file_name)
                if ext.lower() in ALLOWED_EXTENSIONS:
                    result_files_path.update({file_name: root})
        return raster_files_path, result_files_path

    def predict_tiles(self) -> None:
        """Batch predict parcel boundaries for all rasters in tiles directory.

        Iterates through all raster files in tiles_path and performs segmentation
        on each, saving predictions to output_path.
        """
        Logger.info('🪄  Parcels Detection Started.')
        rasters = self.get_file_names(self.tiles_path)
        assert len(rasters) > 0, '🔴  No rasters found'
        for key in tqdm(rasters, ascii=True, ncols=75, desc='⚡  Processing'):
            try:
                raster_path = rasters[key]
                full_path_raster = join(raster_path, key)
                self.predict(
                    raster_file_name=full_path_raster
                )
            except KeyError:
                Logger.info(f'🔴  File {key} does not found in rasters path')
        Logger.info('🟢  Parcel Detection Done!')

    @abstractmethod
    def load_model(self, model_name: str) -> ModelType:
        """Load segmentation model from checkpoint (to be implemented by subclasses).

        Args:
            model_name (str): Path to model checkpoint file.

        Returns:
            ModelType: Loaded model instance ready for inference.
        """
        ...

    def predict(self, raster_file_name: str) -> None:
        """Perform segmentation on a single raster file.

        Loads a raster, applies model inference with tile-based sliding window,
        and saves the segmentation mask to output directory.

        Args:
            raster_file_name (str): Path to raster file to process.
        """
        try:
            raster, profile = self.read_raster(path=raster_file_name)
        except Exception:
            print('🔴  Can not read "{}" file.'.format(raster_file_name))
            return
        model = self.load_model(model_name=self.model_name)
        raster_name = raster_file_name.split(os.sep)[-1]
        height, width, _ = raster.shape
        mask = np.zeros((1, height, width), dtype=np.uint8)
        mask = self.detect_agave_crops(
            raster=raster, mask=mask, model=model
        )
        self.save(mask=mask, profile=profile, filename=raster_name)
        del model
        gc.collect()
        torch.cuda.empty_cache()

    def merge_predictions(self) -> None:
        """Merge multiple tile predictions into a single raster.

        Mosaics all segmentation mask tiles from output_path into one continuous
        raster using rasterio merge functionality.
        """
        predictions = list()
        meta = None
        for root, _, files in os.walk(self.output_path):
            for file_name in sorted(files):
                _, ext = os.path.splitext(file_name)
                if ext.lower() not in ALLOWED_EXTENSIONS:
                    continue
                raster = rasterio.open(join(root, file_name))
                # Read metadata from one of the files
                if not meta:
                    with rasterio.open(join(root, file_name)) as src:
                        meta = src.meta.copy()
                predictions.append(raster)

        if len(predictions) > 1:
            dest, output_transform = merge(
                datasets=predictions,
                nodata=0.0,
                dtype=np.uint8
            )
            meta.update({"driver": "GTiff",
                        "height": dest.shape[1],
                        "width": dest.shape[2],
                        "transform": output_transform,
                        "compress": 'lzw'
            })
            merged_file_name = self.output_path.split(os.sep)[-1] + '.tif'
            with rasterio.open(join(self.output_path, merged_file_name), "w", **meta) as merged:
                merged.write(dest)

    @classmethod
    def fill_raster(
        cls,
        chunk: ndarray,
        height: int,
        widht: int,
        chann: int=3
    ) -> ndarray:
        """Pad a chunk to specified dimensions with zeros.

        Args:
            chunk (ndarray): Image chunk to pad.
            height (int): Target height.
            widht (int): Target width.
            chann (int, optional): Number of channels. Default is 3.

        Returns:
            ndarray: Padded array of shape (height, widht, chann).
        """
        ch, cw, cc = chunk.shape
        padded = np.zeros((height, widht, chann), np.uint8)
        padded[:ch, :cw, :cc] = chunk
        return padded

    def detect_agave_crops(
        self, raster: ndarray,
        mask: ndarray,
        model: ModelType
    ) -> ndarray:
        """Perform sliding-window segmentation on a raster.

        Divides raster into overlapping tiles, applies model inference to each,
        and combines predictions into a full segmentation mask. Skips empty tiles.

        Args:
            raster (ndarray): Input raster array of shape (height, width, channels).
            mask (ndarray): Pre-allocated mask array to fill with predictions.
            model (ModelType): Segmentation model instance.

        Returns:
            ndarray: Combined segmentation mask of shape (1, height, width).
        """
        width_list = np.arange(0, raster.shape[0], self.image_width//2)
        height_list = np.arange(0, raster.shape[1], self.image_height//2)
        progress = tqdm(
            desc='🌱  Segmenting',
            total=len(width_list) * len(height_list),
            ascii=True, ncols=75
        )
        for i in height_list:
            progress.update(1)
            for j in width_list:
                progress.update(1)
                chunk = raster[j:j+self.image_height, i:i+self.image_width, :].copy()
                _, _, cc = chunk.shape
                # Avoid processing chunks with only zeros
                if chunk[:, :, :].max() == 0:
                    continue
                chunk = self.fill_raster(
                    chunk=chunk, height=self.image_height,
                    widht=self.image_width, chann=cc
                )
                prediction = self.inference(chunk=chunk, model=model)
                mask = self.populate(prediction=prediction, mask=mask, pos=(i, j))
        progress.close()
        mask = np.where(mask >= 1, 1, 0)
        mask = mask.astype(np.uint8)
        return mask

    def totensor(self, chunk: ndarray) -> Tensor:
        """Convert image chunk to normalized PyTorch tensor.

        Args:
            chunk (ndarray): Image array of shape (height, width, channels) with values 0-255.

        Returns:
            Tensor: Normalized tensor of shape (1, channels, height, width) with values 0-1.
        """
        chunk = np.transpose(a=chunk, axes=(2, 0, 1))
        chunk = np.expand_dims(a=chunk, axis=0)
        tensor = torch.tensor(
            data=chunk,
            device=self.device,
            dtype=torch.float
        ).div(255)
        return tensor

    def inference(self, chunk: dict[tuple[int, int], ndarray],
                  model: ModelType) -> ndarray:
        """Run model inference on a single image chunk.

        Args:
            chunk (ndarray): Image chunk array.
            model (ModelType): Segmentation model instance.

        Returns:
            ndarray: Prediction mask from the model.
        """
        tensor = self.totensor(chunk=chunk)
        prediction = self.forward(tensor=tensor, model=model)
        return prediction

    def populate(self,
                 prediction: ndarray,
                 mask: ndarray,
                 pos: list[tuple[int, int]]) -> ndarray:
        """Place prediction tile into the full segmentation mask.

        Args:
            prediction (ndarray): Prediction from a single tile.
            mask (ndarray): Full mask array being accumulated.
            pos (list): Tile position (i, j) in the full raster.

        Returns:
            ndarray: Updated mask with prediction incorporated.
        """
        i, j = pos
        chunk = self.fill_raster(chunk=prediction,
                                height=self.image_height,
                                widht=self.image_width,
                                chann=1)
        chunk = np.transpose(chunk, (2, 0, 1))
        try:
            _, mch, mcw = mask[:, j:j+self.image_height, i:i+self.image_width].shape
            chunk = chunk[:, :mch, :mcw]
            chunk_mask = mask[:, j:j+self.image_height, i:i+self.image_width]
            chunk_mask += chunk
        except ValueError:
            pass
        return mask

    def save(
        self,
        mask: ndarray,
        profile: dict[str, Any],
        filename: str) -> None:
        """Save segmentation mask to GeoTIFF file.

        Args:
            mask (ndarray): Segmentation mask array.
            profile (dict): Rasterio profile with geospatial metadata.
            filename (str): Output file name.
        """
        profile.update(count=1, nodata=0, compress='lzw')
        os.makedirs(self.output_path, exist_ok=True)
        full_output_path = os.path.join(self.output_path, filename)
        with rasterio.open(full_output_path, 'w', **profile) as dst:
            dst.write(mask)
