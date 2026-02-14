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
import pickle
import numpy as np
import pandas as pd
import geopandas as gpd
import seaborn as sns
import matplotlib.pyplot as plt
import warnings

from dataclasses import dataclass
from jsonargparse import CLI
from tqdm import tqdm
from datetime import datetime
from rasterstats import zonal_stats
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.manifold import TSNE
from itertools import combinations
from utils.rasters import read_raster_affine
from utils.logger import Logger
from pandas import DataFrame, Series
from typing import Optional, Any
warnings.simplefilter("ignore", UserWarning)


@dataclass
class RasterStats:
    """Processes and analyzes raster statistics for agricultural crop classification.

    This class extracts zonal statistics from satellite raster imagery (Sentinel-1 and
    Sentinel-2) based on polygon boundaries (agricultural parcels), and prepares data
    for time-series analysis and crop classification. Handles data normalization,
    outlier removal, crop filtering, and train-validation-test data splitting.
    """

    def __get_stats(
            self,
            name: str,
            polygons: str,
            columns: list[str]
        ) -> DataFrame:
        buffer: DataFrame = None
        raster, affine = read_raster_affine(path=name)
        n_channels = range(raster.shape[0])
        for channel, column in zip(n_channels, columns):
            curr_raster = raster[channel, ...]
            try:
                raster_stats = zonal_stats(
                    vectors=polygons,
                    raster=curr_raster,
                    affine=affine,
                    geojson_out=True,
                    stats='mean',
                    nodata=0
                )
                df_stats = self.__stats2dataframe(
                    raster_stats=raster_stats,
                    colname=column
                )
                buffer = self.__stack_dataframe(dfl=buffer, dfr=df_stats)
            except ValueError:
                pass
        return buffer

    def __get_polygons(self, name: str) -> DataFrame:
        Logger.info('🔍 Reading polygons ...')
        df = gpd.read_file(name)
        df = pd.DataFrame(df)
        df = df.loc[:, 'CULTIVO']
        Logger.info('Done.')
        return df

    def __stats2dataframe(self, raster_stats: dict[str, Any],colname: str, ) -> DataFrame:
        stats = list()
        for stat in raster_stats:
            polygon_id = stat['id']
            polygon_mean = stat['properties']['mean']
            stats.append([polygon_id, polygon_mean])
        df_stats = pd.DataFrame(stats)
        df_stats.columns = ['fid', colname]
        df_stats.set_index('fid')
        return df_stats

    def __stack_dataframe(self, dfl: DataFrame, dfr: DataFrame) -> DataFrame:
        if dfl is not None:
            df = pd.merge(left=dfl, right=dfr, on='fid')
        else:
            df = dfr
        return df

    def __append_label(self, dataframe: DataFrame, polygons: DataFrame) -> DataFrame:
        df = pd.merge(
            left=dataframe, right=polygons, left_index=True, right_index=True
        )
        return df

    def __concat_dataframe(self, path: str) -> DataFrame:
        buffer = None
        for root, _, files in os.walk(path):
            for file_name in tqdm(files, ncols=100, ascii=True):
                _, ext = os.path.splitext(file_name)
                if ext != '.csv':
                    continue
                df = pd.read_csv(os.path.join(root, file_name))
                if buffer is None:
                    buffer = df
                else:
                    buffer = pd.concat([buffer, df], axis=0)
        return buffer

    def __save_dataframe(self, dataframe: DataFrame, output: str, name: str) -> None:
        os.makedirs(output, exist_ok=True)
        name = os.path.join(output, name+'.csv')
        dataframe.to_csv(name, index=False)
        Logger.info(f'💾 Stats done! saved in {os.path.join(output, name)}')

    def __save_dict(self, norm_dict: dict[str, dict[str, float]], output: str, name: str) -> None:
        os.makedirs(output, exist_ok=True)
        name = os.path.join(output, name+'.pkl')
        Logger.info(f'🗂️ Dictionary: {norm_dict}')
        with open(name, 'wb') as ptr:
            pickle.dump(norm_dict, ptr)
            Logger.info(f'💾 Savied dictionary {os.path.join(output, name)}.')

    def __load_dict(self, filename: str) -> dict[str, dict[str, float]]:
        norm_dict = dict()
        if filename is not None:
            with open(filename, 'rb') as ptr:
                norm_dict = pickle.load(ptr)
        return norm_dict

    def __save_label_encoder(self, le: LabelEncoder, output: str, filename: str) -> None:
        name = filename + '.pkl'
        Logger.info(f'💾 Saving label encoder {name}...')
        os.makedirs(output, exist_ok=True)
        with open(os.path.join(output, name), 'wb') as src:
            pickle.dump(le, src)

    def __load_label_encoder(self, filename: str) -> LabelEncoder:
        Logger.info('⛓️ Loading label enconder ...')
        le = None
        with open(filename, 'rb') as src:
            le = pickle.load(src)
        return le

    def __norm(self,
               data: Series,
               mean: Optional[float]=None,
               std: Optional[float]=None
        ) -> Series:
        data = data.replace(-9999.0, np.nan)
        values = np.ma.masked_invalid(data.values)
        if mean is None or std is None:
            mean = values.mean()
            std = values.std()
        normalized = (values - mean) / std
        series = pd.Series(normalized)
        return series, mean, std

    def __fix_outliers(
            self,
            data: DataFrame,
            cols: list[str]
        ) -> DataFrame:
        Logger.info(f'📎 Before shape {data.shape}')
        for col in tqdm(cols, ncols=100, ascii=True, desc='🔍 Looking for outliers ...'):
            q1 = data[col].quantile(0.01).item()
            q3 = data[col].quantile(0.99).item()
            iqr = q3 - q1
            threshold = 1.5
            outliers = data[
                (data[col] < q1 - threshold * iqr) | (data[col] > q3 + threshold * iqr)
            ]
            data.loc[outliers.index, col] = data[col].mean().item()
        Logger.info(f'🖇️ After shape {data.shape}')
        return data

    def __norm_stats(self, filename: str, conf: dict[str, dict[str, float]]=dict()) -> DataFrame:
        df = pd.read_csv(filename)
        to_normalize = self.__get_attribute_names(dataframe=df)
        df = self.__fix_outliers(data=df, cols=to_normalize)
        for colname in tqdm(to_normalize, ncols=100, ascii=True):
            dic_value = conf.get(colname)
            if dic_value is not None:
                mean = dic_value.get('mean')
                std = dic_value.get('std')
                series, _, _ = self.__norm(df.loc[:, colname], mean=mean, std=std)
            else:
                series, mean, std = self.__norm(df.loc[:, colname])
                col_conf = {
                    'mean': mean,
                    'std': std,
                }
                conf.update({colname: col_conf})
            df[colname] = series
        return df

    def __filter_crops(self, dataframe: DataFrame) -> DataFrame:
        crops = np.unique(dataframe['CULTIVO'].to_list())
        crops = [crop for crop in crops if ' y ' not in crop]
        dataframe = dataframe[dataframe['CULTIVO'].isin(crops)]
        return dataframe

    def __plot_timeseries(self, dataframe: DataFrame, output: str) -> None:
        attributes = self.__get_attribute_names(dataframe=dataframe)
        for attribute in attributes:
            plt.clf()
            plot = sns.lineplot(
                data=dataframe, x='date', y=attribute,
                hue='CULTIVO', markers=True, dashes=False
            )
            plot.set_xticklabels(plot.get_xticklabels(), rotation=45)
            os.makedirs(output, exist_ok=True)
            plt.title(f'Time series {attribute}')
            plt.savefig(os.path.join(output, attribute + '_serie.png'), dpi=300)
            plt.close()

    def __plot_histogram(self, dataframe: DataFrame, output: str) -> None:
        attributes = self.__get_attribute_names(dataframe=dataframe)
        attributes.append('CULTIVO')
        for attribute in attributes:
            plt.clf()
            plot = sns.histplot(data=dataframe, x=attribute, hue='CULTIVO', kde=True)
            plot.set_xticklabels(plot.get_xticklabels(), rotation=45)
            plt.title(f'Histogram {attribute}')
            plt.savefig(os.path.join(output, attribute + '_hist.png'), dpi=300)
            plt.close()

    def __plot_tsne(self, dataframe: DataFrame, output: str) -> None:
        columns = self.__get_attribute_names(dataframe=dataframe)
        combs = list(combinations(columns, 2))
        dataframe = dataframe[dataframe['CULTIVO'] != 'Otros']
        Logger.info('🚀 Processing t-SNE ...')
        Logger.info(f'📏 Data shape: {dataframe.shape}')
        for comb in tqdm(combs, ncols=70, ascii=True, desc='t-SNE'):
            x = dataframe.loc[:, list(comb)]
            y = dataframe['CULTIVO']
            tsne = TSNE()
            res = tsne.fit_transform(x)
            df = pd.DataFrame({'tSNE1': res[:, 0], 'tSNE2': res[:, 1], 'Crop': y})
            plt.clf()
            name = f'{comb[0]}_{comb[1]}'
            plt.title(f't-SNE {name}')
            sns.scatterplot(data=df, x='tSNE1', y='tSNE2', hue='Crop')
            plt.savefig(os.path.join(output, name + '_tnse.png'), dpi=300)
            plt.close()

    def __plot_box(self, dataframe: DataFrame, output: str) -> None:
        columns = self.__get_attribute_names(dataframe=dataframe)
        dataframe = dataframe[dataframe['date'] != '2021-06-01']
        for column in columns:
            plt.clf()
            plt.title(f'Box plot {column}')
            plot = sns.boxplot(data=dataframe, x='date', y=column, hue='CULTIVO')
            plot.set_xticklabels(plot.get_xticklabels(), rotation=45)
            plt.savefig(os.path.join(output, column + '_box.png'), bbox_inches='tight', dpi=300)
            plt.close()

    def __get_attribute_names(self, dataframe: DataFrame) -> list[str]:
        to_normalize = dataframe.columns.to_list()
        to_avoid = ['fid', 'CULTIVO', 'date', 'encoded_crop', 'idx']
        for avoid in to_avoid:
            try:
                to_normalize.remove(avoid)
            except Exception:
                pass
        return to_normalize

    def __combine_crops(
            self,
            stats: DataFrame,
            crops: list[str],
            combinations: list[dict[str, list[str]]]
        ) -> tuple[DataFrame, list[str]]:
        for comb in combinations:
            for k, combcrops in comb.items():
                for crop in combcrops:
                    stats.loc[stats['CULTIVO']==crop, 'CULTIVO'] = k
                    crops = list(map(lambda x: x.replace(crop, k), crops))
        crops = list(set(crops))
        return stats, crops

    def __process_stats(
            self,
            filename: str,
            crops: list[str],
            combinations: list[dict[str, list[str]]]=None,
        ) -> tuple[DataFrame, DataFrame]:
        Logger.info(f'📀 Loading file {filename}')
        stats = pd.read_csv(filename)
        if combinations is not None:
            stats, crops = self.__combine_crops(
                stats=stats, crops=crops, combinations=combinations
            )
        empty = stats[stats['CULTIVO'].isnull()]
        targets = stats[stats['CULTIVO'].isin(crops)]
        others = stats[~stats['CULTIVO'].isin(crops)]
        others = self.__filter_crops(dataframe=others)
        others['CULTIVO'] = 'Otros'
        stats = pd.concat([targets, others], axis=0)
        stats = stats.sort_values(by=['date'])
        empty = empty.sort_values(by=['date'])
        Logger.info(f'📏 Stats shape: {stats.shape} - Empty crop shape: {empty.shape}')
        return stats, empty

    def __identify_full_nan(self, data: DataFrame) -> list[int]:
        fids = np.unique(data.fid.values).tolist()
        nans = list()
        for fid in tqdm(fids, ncols=100, ascii=True, desc='🔍 Seeking full nan'):
            values = data[data.fid == fid].vv_mean
            if values.isna().all():
                nans.append(fid)
        Logger.info(f'🪄 Found {len(nans)} full time serie nan. Removing these fids.')
        return nans

    def __process_modelstats(
            self,
            df_s1: DataFrame,
            df_s2: DataFrame,
            output: str
        ) -> DataFrame:
        df = pd.merge(left=df_s1, right=df_s2)
        nans = self.__identify_full_nan(data=df)
        df = df[~df.fid.isin(nans)]
        le_crops = LabelEncoder()
        le_fid = LabelEncoder()
        le_crops.fit_transform(df['CULTIVO'])
        le_fid.fit_transform(df['fid'])
        Logger.info(le_crops.classes_)
        df['encoded_crop'] = le_crops.transform(df['CULTIVO'])
        df['idx'] = le_fid.transform(df['fid'])
        self.__save_label_encoder(le=le_crops, output=output, filename='labelencoder')
        Logger.info(f'📏 Model stats shape: {df.shape}')
        return df

    def __split_stats(
            self,
            dataframe: DataFrame,
            balance: bool
        ) -> tuple[DataFrame, DataFrame]:
        df_remain = None
        if balance:
            bdf = dataframe.drop_duplicates(subset=['idx'])
            g = bdf.groupby('CULTIVO')
            balanced = pd.DataFrame(
                g.apply(
                    lambda x: x.sample(g.size().min()).reset_index(drop=True)
                )
            )
            bdf_ids = np.unique(balanced.idx.values).tolist()
            balanced = dataframe[dataframe.idx.isin(bdf_ids)]
            df_remain = dataframe[~dataframe.idx.isin(bdf_ids)]
            dataframe = balanced
        df_ids = dataframe.drop_duplicates(subset=['idx'])
        x = df_ids.loc[:, 'fid']
        y = df_ids.loc[:, 'encoded_crop']
        x_train, x_val, _, y_val = train_test_split(x, y, train_size=0.7, stratify=y)
        x_val, x_test, _, _ = train_test_split(x_val, y_val, train_size=0.6, stratify=y_val)
        df_train = dataframe[dataframe['fid'].isin(x_train.values.tolist())]
        df_val = dataframe[dataframe['fid'].isin(x_val.values.tolist())]
        df_test = dataframe[dataframe['fid'].isin(x_test.values.tolist())]
        return df_train, df_val, df_test, df_remain

    def stats(self,
              path: str,
              files: list[str],
              dates: list[str],
              columns: list[str],
              polygons: str,
              output: str
        ) -> None:
        """Extract zonal statistics from multi-temporal raster imagery.

        Computes mean statistics for each raster band within polygon boundaries,
        appends crop labels, and saves results to CSV files organized by date.

        Args:
            path (str): Directory path containing raster files.
            files (list[str]): List of raster file names to process (e.g., ['file1.tif', 'file2.tif']).
            dates (list[str]): List of dates corresponding to rasters in format 'YYYY-MM'.
            columns (list[str]): List of column names for raster bands (e.g., ['vv_mean', 'vh_mean']).
            polygons (str): Path to GeoPackage file with polygon boundaries and crop labels.
            output (str): Output directory for saving CSV files.

        Raises:
            AssertionError: If files and dates lists have different lengths.
        """
        Logger.info('🚀 Processing stats ...')
        assert len(files) == len(dates), '🔴 Files and dates args must be same size.'
        df_polygons = self.__get_polygons(name=polygons)
        for file_name, date in tqdm(list(zip(files, dates)), ncols=100, ascii=True):
            raster_stats = self.__get_stats(
                name=os.path.join(path, file_name),
                polygons=polygons,
                columns=columns
            )
            raster_stats = self.__append_label(
                dataframe=raster_stats, polygons=df_polygons
            )
            name, _ = os.path.splitext(file_name)
            raster_stats['date'] = datetime.strptime(date, '%Y-%m')
            self.__save_dataframe(dataframe=raster_stats, output=output, name=name)
        Logger.info('🟢 Done!')

    def concat(self, path: str, output: str) -> None:
        """Concatenate multiple statistics CSV files into a single dataset.

        Recursively searches the directory for CSV files and merges them
        vertically to create a unified statistics file for downstream analysis.

        Args:
            path (str): Directory path containing CSV statistics files.
            output (str): Output directory for saving concatenated results.
        """
        Logger.info('🚀 Processing concat stats ...')
        raster_stats = self.__concat_dataframe(path=path)
        self.__save_dataframe(dataframe=raster_stats, output=output, name='concat')
        Logger.info('🟢 Done!')

    def normalize(self, filename: str, normfilename: Optional[str], output: str) -> None:
        """Normalize statistics using z-score normalization with outlier handling.

        Applies z-score normalization to numeric features after removing outliers
        using the IQR method. Can use pre-computed normalization parameters or
        compute new ones from the data.

        Args:
            filename (str): CSV file containing statistics to normalize.
            normfilename (str, optional): Path to pickle file with pre-computed normalization
                parameters (mean and std per feature). If None, computes from data.
            output (str): Output directory for saving normalized statistics and
                normalization parameters.
        """
        Logger.info('🚀 Processing stats normalization ...')
        norm_dict = self.__load_dict(filename=normfilename)
        dataframe = self.__norm_stats(filename=filename, conf=norm_dict)
        self.__save_dataframe(dataframe=dataframe, output=output, name='norm')
        if normfilename is None:
            self.__save_dict(norm_dict=norm_dict, output=output, name='norm')
        Logger.info('🟢 Done!')

    def analize(self, filename: str, allowedcrops: list[str], output: str) -> None:
        """Generate exploratory data analysis visualizations for temporal statistics.

        Creates multiple visualization plots including time series, histograms, and
        box plots to understand temporal patterns and distributions of crop spectral
        signatures across different agricultural classes.

        Args:
            filename (str): CSV file containing normalized statistics.
            allowedcrops (list[str]): List of target crop names to include in analysis.
            output (str): Output directory for saving visualization PNG files.
        """
        Logger.info('🚀 Processing data analysis ...')
        df, _ = self.__process_stats(filename=filename, crops=allowedcrops)
        Logger.info(f'📏 Shape crops:\n{df.CULTIVO.value_counts()}')
        self.__plot_timeseries(dataframe=df, output=output)
        self.__plot_histogram(dataframe=df, output=output)
        # self.__plot_tsne(dataframe=df, output=output)
        self.__plot_box(dataframe=df, output=output)
        Logger.info('🟢 Done!')

    def statsmodel(
            self,
            filenames1: str,
            filenames2: str,
            allowedcrops: list[str],
            output: str,
            onyly_val: bool=False,
            combinations: list[dict[str, list[str]]]=None,
        ) -> None:
        """Prepare merged Sentinel-1 and Sentinel-2 statistics for model training/inference.

        Merges Sentinel-1 and Sentinel-2 statistics, applies crop label encoding,
        removes records with missing values, and optionally combines crop categories.
        Saves separate files for training, inference, and validation datasets.

        Args:
            filenames1 (str): CSV file path containing Sentinel-1 statistics.
            filenames2 (str): CSV file path containing Sentinel-2 statistics.
            allowedcrops (list[str]): List of target crop names to include.
            output (str): Output directory for saving training and inference datasets.
            onyly_val (bool, optional): If True, creates inference file by combining
                training and validation data. Default is False.
            combinations (list[dict[str, list[str]]], optional): List of dictionaries
                mapping original crop names to replacement names for label merging.
                Example: [{'Citrus': ['Citrus fruits']}, {'Avocado': ['Aguacate']}]
        """
        Logger.info('🚀 Processing stat models ...')
        df_s1, empty_s1 = self.__process_stats(
            filename=filenames1, crops=allowedcrops, combinations=combinations
        )
        df_s2, empty_s2 = self.__process_stats(
            filename=filenames2, crops=allowedcrops, combinations=combinations
        )
        dataframe = self.__process_modelstats(df_s1=df_s1, df_s2=df_s2, output=output)
        empty = pd.merge(left=empty_s1, right=empty_s2)
        le_fid = LabelEncoder()
        if onyly_val:
            del dataframe['idx']
            del dataframe['encoded_crop']
            dataframe = pd.concat([dataframe, empty], axis=0)
            le_fid.fit_transform(dataframe['fid'])
            dataframe['idx'] = le_fid.transform(dataframe['fid'])
            Logger.info(f'📏 For inference shape: {dataframe.shape}')
            self.__save_dataframe(dataframe=dataframe, output=output, name='forinference_stats')
        else:
            le_fid.fit_transform(empty['fid'])
            empty['idx'] = le_fid.transform(empty['fid'])
            Logger.info(f'📏 For train shape: {dataframe.shape}')
            self.__save_dataframe(dataframe=dataframe, output=output, name='fortrain_stats')
            Logger.info(f'📏 For inference shape: {empty.shape}')
            self.__save_dataframe(dataframe=empty, output=output, name='forinference_stats')
        Logger.info('🟢 Done!')

    def split(self, filename: str, output: str, balance: bool=False) -> None:
        """Split statistics dataset into training, validation, and test subsets.

        Partitions data into 70% training, 15% validation, and 15% test sets using
        stratified sampling based on crop labels. Optionally applies class balancing
        by undersampling to the minority class size.

        Args:
            filename (str): CSV file containing model statistics with encoded crops.
            output (str): Output directory for saving train/validation/test split files.
            balance (bool, optional): If True, applies class balancing by undersampling.
                Default is False.
        """
        Logger.info('🚀 Processing stats split ...')
        df = pd.read_csv(filename)
        df_train, df_val, df_test, df_remain = self.__split_stats(dataframe=df, balance=balance)
        Logger.info(f'📏 Train shape crops:\n{df_train.CULTIVO.value_counts()}')
        Logger.info(f'📏 Validation shape crops:\n{df_val.CULTIVO.value_counts()}')
        Logger.info(f'📏 Test shape crops:\n{df_test.CULTIVO.value_counts()}')
        Logger.info(f'📏 Train shape: {df_train.shape} - Val shape: {df_val.shape} - Test shape: {df_test.shape}')
        Logger.info('⚙️ Saving train, validation and test stats ...')
        self.__save_dataframe(dataframe=df_train, output=output, name='train')
        self.__save_dataframe(dataframe=df_val, output=output, name='validation')
        self.__save_dataframe(dataframe=df_test, output=output, name='test')
        if df_remain is not None:
            Logger.info(f'🪣 Remaining shape crops:\n{df_remain.CULTIVO.value_counts()}')
            self.__save_dataframe(dataframe=df_remain, output=output, name='remain')
        Logger.info('🟢 Done!')


if __name__ == '__main__':
    CLI(RasterStats)
