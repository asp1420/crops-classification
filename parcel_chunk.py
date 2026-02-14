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
import math
import random
import rasterio
import numpy as np

from jsonargparse import CLI
from dataclasses import dataclass
from scipy.ndimage import label
from tqdm import tqdm
from numpy import ndarray
from utils.logger import Logger


ALLOWED_EXTENSIONS: list[str] = ['.tif', '.tiff', '.TIF', '.TIFF']

@dataclass
class RasterChunk:

    def _make_dirs(self, output_path: str) -> None:
        splits = ['train', 'validation', 'test']
        for split in splits:
            if not os.path.exists(os.path.join(output_path, split, 'masks')):
                os.makedirs(os.path.join(output_path, split, 'masks'))
            if not os.path.exists(os.path.join(output_path, split, 'images')):
                os.makedirs(os.path.join(output_path, split, 'images'))

    def _read_raster(self, path: str, num_channels: int) -> ndarray:
        with rasterio.open(path) as src:
            raster = src.read()
        raster = np.transpose(raster, (1, 2, 0))
        assert num_channels >= 3, "Channels cannot be less than 3"
        raster = raster[:, :, :num_channels]
        return raster

    def read_mask(self, path: str) -> ndarray:
        with rasterio.open(path) as src:
            raster = src.read()
        raster = np.transpose(raster, (1, 2, 0))
        raster = np.squeeze(raster)
        raster = np.where(raster == 255, 0, raster)
        return raster

    def generate(
        self,
        tiles_path: str,
        labels_path: str,
        output_path: str,
        height: int,
        width: int,
        num_channels: int=3,
        max_limit: int = 1,
        full_crop: bool = False,
        train_ratio: float = 0.75,
    ) -> None:
        """
        Generates a set of paris {image, label} crops from raster of height x width shape.
        The crops are saved to the given output path.

        Args:
            tiles_path (str): Path to the directory containing raster image tiles.
            labels_path (str): Path to the directory containing corresponding label files.
            output_path (str): Path to the directory where cropped images/labels will be saved.
            height (int): Height of each crop.
            width (int): Width of each crop.
            num_channels (int, optional): Number of channels in the image. Defaults to 3 (e.g., RGB).
            max_limit (int, optional): _description_. Defaults to 1.
            train_ratio (float, optional): Ratio of training samples out of the total. The rest goes to validation/test. Defaults to 0.75.
        """
        Logger.info('⚙️  Running raster cropping ...')
        rasters = self._get_file_names(tiles_path)
        assert len(rasters) > 0, Logger.error('🔴 No rasters found!')
        labels = self._get_file_names(labels_path)
        assert len(labels) > 0, Logger.error('🔴 No rasters found!')
        keys = list(labels.keys())
        idx = 0
        for key in tqdm(keys, desc='✂️  Cropping', ascii=True, ncols=75):
            try:
                raster_path = rasters[key]
                label_path = labels[key]
                idx, buffer_crops = self._crop(
                    raster_file_name=os.path.join(raster_path, key),
                    label_file_name=os.path.join(label_path, key),
                    height=height, width=width,
                    num_channels=num_channels,
                    max_limit=max_limit, full_crop=full_crop,
                    idx=idx
                )
                self._split(
                    rasters_masks=buffer_crops,
                    train_ratio=train_ratio,
                    output_path=output_path
                )
            except KeyError:
                Logger.error('🔴 No rasters found!')
                Logger.error(f'🔴 File "{key}" does not found in rasters path!')
        Logger.info('🟢 Cropping done.')

    def _get_file_names(self, path: str) -> dict[str, str]:
        files_path = dict()
        for root, _, files in os.walk(path):
            for file_name in files:
                _, ext = os.path.splitext(file_name)
                if ext in ALLOWED_EXTENSIONS:
                    files_path.update({file_name: root})
        return files_path

    def _crop(
            self,
            raster_file_name: str,
            label_file_name: str,
            height: int,
            width: int,
            num_channels: int,
            max_limit: int,
            full_crop: bool=False,
            idx: int=0
        ) -> int:
        raster = self._read_raster(path=raster_file_name, num_channels=num_channels)
        mask = self.read_mask(path=label_file_name)

        ih, iw, _ = raster.shape
        mh, mw = mask.shape
        assert (ih, iw) == (mh, mw), Logger.error(f'🔴 Image "{raster_file_name}" and mask must have the same shape: {(ih, iw)} - {(mh, mw)}')
        buffer_crops = dict()
        name = raster_file_name.split(os.sep)[-1]
        progress = tqdm(total=ih * iw, desc=f'{name}', ascii=True, ncols=75)
        for i in np.arange(0, iw, width):
            for j in np.arange(0, ih, height):
                try:
                    progress.update(width * height)
                    crop_image = raster[j:j + height, i:i + width, :]
                    crop_mask = mask[j:j + height, i:i + width]
                    mch, mcw = crop_mask.shape
                    if crop_mask.max() == 0 or mch != height or mcw != width:
                        continue
                    mask_class = np.where((crop_mask > max_limit), 0, crop_mask)
                    mask_labels, invalids = self._get_invalids(mask=mask_class)
                    if invalids:
                        mask_class = self._remove_invalids(mask_labels=mask_labels, invalids=invalids)
                    if full_crop:
                        buffer_crops[idx] = (crop_image, mask_class)
                        idx += 1
                    elif not full_crop and self._is_valid_crop(mask=mask_class):
                        buffer_crops[idx] = (crop_image, mask_class)
                        idx += 1
                except Exception:
                    pass
        progress.close()
        return idx, buffer_crops

    def _split(
        self,
        rasters_masks: dict[int, tuple[ndarray, ndarray]],
        train_ratio: float,
        output_path: str
    ) -> None:
        self._make_dirs(output_path=output_path)
        # Training
        all_indices = list(rasters_masks.keys())
        train_size = math.ceil(len(all_indices) * train_ratio)
        train_index = set(random.sample(all_indices, k=train_size))
        # Validation and Testing
        remaining_index = list(set(all_indices) - train_index)
        validation_size = math.ceil(len(remaining_index) * 0.5)
        validation_index = set(random.sample(remaining_index, k=validation_size))
        test_index = set(remaining_index) - validation_index

        def _save_data(indices: set[int], subset: str) -> None:
            for idx in indices:
                raster, mask = rasters_masks[idx]
                np.save(os.path.join(output_path, subset, 'images', str(idx)), raster)
                np.save(os.path.join(output_path, subset, 'masks', str(idx)), mask)

        _save_data(train_index, 'train')
        _save_data(validation_index, 'validation')
        _save_data(test_index, 'test')

    def _get_invalids(self, mask: ndarray) -> tuple[ndarray, list[int]]:
        boxes = list()
        invalids = list()
        mask_labels, _ = label(mask)
        obj_ids = np.unique(mask_labels)
        obj_ids = obj_ids[1:]
        masks_id = mask_labels == obj_ids[:, None, None]
        num_objs = len(obj_ids)
        for i in range(num_objs):
            pos = np.where(masks_id[i])
            x_min = np.min(pos[1])
            x_max = np.max(pos[1])
            y_min = np.min(pos[0])
            y_max = np.max(pos[0])
            boxes.append([x_min, y_min, x_max, y_max])
        boxes = np.array(boxes)
        area = (boxes[:, 3] - boxes[:, 1]) * (boxes[:, 2] - boxes[:, 0])
        invalids = (np.where(area == 0)[0] + 1).tolist() # since 0 is backgound so, we increate to 1
        return mask_labels, invalids

    def _remove_invalids(self, mask_labels: ndarray, invalids: list[int]) -> ndarray:
        for invalid in invalids:
            mask_labels = np.where(mask_labels == invalid, 0, mask_labels)
        mask = np.where(mask_labels != 0, 1, 0)
        return mask

    def _is_valid_crop(self, mask: ndarray) -> bool:
        try:
            _, invalids = self._get_invalids(mask=mask)
            invalids = np.where(invalids == 0, True, False).tolist()
            if isinstance(invalids, bool):
                return not invalids
            elif isinstance(invalids, list):
                if any(invalids):
                    return False
        except Exception:
            return False
        return True


if __name__ == '__main__':
    CLI(RasterChunk)
