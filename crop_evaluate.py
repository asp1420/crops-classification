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

from tqdm import tqdm
from dataclasses import dataclass
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix
from datasets.cropdatasettrain import CropTrainDataset
from modules.cropmodule import CropModule
from utils.logger import Logger
from jsonargparse import CLI
from torch.nn import Sequential
from numpy import ndarray


@dataclass
class CropsEvaluator:

    def _execute(self, model: dict[str, Sequential], loader: DataLoader) -> None:
        Logger.info('📊 EVALUATION:')
        prediction, labels = self._get_prediction(model=model, loader=loader)
        self._get_confusion_matrix(prediction=prediction, labels=labels)
        self._get_classification_report(prediction=prediction, labels=labels)

    def _get_prediction(
            self,
            model: dict[str, Sequential],
            loader: DataLoader
        ) -> tuple[ndarray, ndarray]:
        predictions = list()
        labels = list()
        with torch.no_grad():
            for batch in tqdm(loader, ncols=75, ascii=True):
                images, target = batch
                images = images.cuda()
                outputs = model(images)
                for output, label in zip(outputs, target):
                    predictions.append(output.cpu().numpy().tolist())
                    labels.append(label.cpu().numpy().tolist())
            return np.array(predictions), np.array(labels)

    @classmethod
    def _get_confusion_matrix(
            cls,
            prediction: ndarray,
            labels: ndarray
        ) -> None:
        max_prediction = np.argmax(prediction, axis=1)
        cm = confusion_matrix(labels, max_prediction)
        Logger.info('📈 CONFUSION MATRIX:\n')
        Logger.info(f'\n{cm}')

    @classmethod
    def _get_classification_report(
            cls,
            prediction: ndarray,
            labels: ndarray
        ) -> None:
        target_names = list(map(str, set(labels)))
        max_prediction = np.argmax(prediction, axis=1)
        report = classification_report(labels, max_prediction, target_names=target_names)
        Logger.info('📋 REPORT:\n')
        Logger.info(f'\n{report}')

    def evaluate(
            self,
            ckptname: str,
            datafilename: str,
            channels: list[str],
            num_workers: int=1,
            batch_size: int=1,
        ) -> None:
        """
        Args:
            ckptname: Name of checkpoint model file (.ckpt).
            mtype: Model type.
            datafilename: The data file name (.csv).
            channels: Channels to consider (make sure are the same which the model was trained).
            num_workers: The number of workers.
            batch_size: The batch size.
        """
        model = CropModule.load_from_checkpoint(checkpoint_path=ckptname).eval().cuda()
        dataset = CropTrainDataset(filename=datafilename, channels=channels)
        loader = DataLoader(dataset=dataset, batch_size=batch_size, num_workers=num_workers)
        self._execute(model=model, loader=loader)


if __name__ == '__main__':
    CLI(CropsEvaluator)
