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
import torch
import pandas as pd
import pickle

from tqdm import tqdm
from jsonargparse import CLI
from dataclasses import dataclass
from torch.utils.data import DataLoader
from modules.cropmodule import CropModule
from datasets.cropdatasetpredict import CropPredictDataset
from utils.logger import Logger
from pandas import DataFrame
from sklearn.preprocessing import LabelEncoder
from typing import Optional


DEVICE: str = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


@dataclass
class CropPredictor:
    """Performs inference on crop time-series data using trained crop classification models.

    Loads a pre-trained CropModule model checkpoint, processes temporal statistics data
    through the model, and generates crop predictions with confidence scores for each
    agricultural parcel. Supports batch processing with GPU acceleration.
    """

    def __get_prediction(
            self,
            model: CropModule,
            loader: DataLoader,
            labels: LabelEncoder
        ) -> DataFrame:
        """
        Generate predictions from a trained model and input data.

        Args:
            model: Trained CropModule model.
            loader: DataLoader for inference data.
            labels: LabelEncoder used to map class indices to label names.

        Returns:
            DataFrame with predictions, probabilities, and associated IDs.
        """
        probs = list()
        polyfids = list()
        max_probs = list()
        preds = list()
        if labels is not None:
            classes = labels.classes_
            transforms = labels.transform(classes)
            map_classes = dict(zip(transforms, classes))
            Logger.info(f'🔆 Crop labels: {map_classes}')
        with torch.no_grad():
            for batch in tqdm(loader, ncols=100, ascii=True):
                series, fids = batch
                outputs = model(series)
                maxpobs, maxargs = torch.max(outputs, 1)
                for output, fid, maxarg, maxprob in zip(outputs, fids, maxargs, maxpobs):
                    pred = maxarg.cpu().numpy().item()
                    if pred is not None:
                        pred = labels.inverse_transform([pred]).item()
                    preds.append(pred)
                    max_probs.append(torch.exp(maxprob).cpu().numpy().item())
                    probs.append(torch.exp(output).cpu().numpy().tolist())
                    polyfids.append(fid.cpu().numpy().item())
            df = pd.DataFrame({
                'fid': polyfids,
                'preds': preds,
                'max_prob': max_probs,
                'probs': probs
            })
            return df

    def __load_label_encoder(self, filename: str) -> LabelEncoder | None:
        """
        Load a LabelEncoder object from a pickle file.

        Args:
            filename: Path to the pickle file.

        Returns:
            Loaded LabelEncoder, or None if loading fails.
        """
        Logger.info('📀 Loading label enconder ...')
        le = None
        try:
            with open(filename, 'rb') as src:
                le = pickle.load(src)
        except Exception:
            pass
        return le

    def __save_dataframe(self, dataframe: DataFrame, output: str, name: str) -> None:
        """
        Save a DataFrame to a CSV file.

        Args:
            dataframe: DataFrame to save.
            output: Directory path to save the file.
            name: Base name of the output file (without .csv extension).
        """
        os.makedirs(output, exist_ok=True)
        name = os.path.join(output, name+'.csv')
        dataframe.to_csv(name, index=False)
        Logger.info(f'💾 File saved in {os.path.join(output, name)}')

    def predict(
            self,
            ckptname: str,
            datafilename: str,
            channels: list[str],
            croplabelsfilename: Optional[str],
            batch_size: int,
            num_workers: int,
            output: str,
        ) -> None:
        """Perform inference on crop time-series data using a trained model.

        Loads the trained model checkpoint, prepares data for inference, and generates
        crop predictions with associated confidence scores for each parcel. Results
        include predicted crop labels and probability distributions.

        Args:
            ckptname (str): Path to the model checkpoint file (.ckpt).
            datafilename (str): CSV file containing temporal statistics for prediction.
            channels (list[str]): List of channel names used during training
                (e.g., ['vv_mean', 'vh_mean', 'B4', 'B5']).
            croplabelsfilename (str, optional): Pickle file path containing LabelEncoder
                to decode predicted class indices back to crop names. If None, returns indices.
            batch_size (int): Number of samples per batch during inference.
            num_workers (int): Number of subprocesses for parallel data loading.
            output (str): Directory to store prediction results CSV file.
        """
        Logger.info('🚀 Processing prediction ...')
        torch.multiprocessing.set_start_method('spawn')
        model = CropModule.load_from_checkpoint(checkpoint_path=ckptname).eval()
        model.to(DEVICE)
        dataset = CropPredictDataset(
            filename=datafilename,
            channels=channels,
            device=DEVICE
        )
        loader = DataLoader(
            dataset=dataset,
            batch_size=batch_size,
            num_workers=num_workers
        )
        labels = self.__load_label_encoder(
            filename=croplabelsfilename
        )
        prediction = self.__get_prediction(
            model=model,
            loader=loader,
            labels=labels
        )
        self.__save_dataframe(
            dataframe=prediction,
            output=output,
            name='prediction'
        )


if __name__ == '__main__':
    CLI(CropPredictor)
