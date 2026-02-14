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
import geopandas as gp

from jsonargparse import CLI
from dataclasses import dataclass
from geopandas import GeoDataFrame
from utils.logger import Logger


@dataclass
class MergeParcelsClass:
    """
    Merge parcel geometries with labeled point data.
    """

    def __read_vector(self, filename: str) -> GeoDataFrame:
        """
        Reads a vector file into a GeoDataFrame.
        """
        Logger.info(f'Reading vectors: {filename}')
        gp_points = gp.read_file(filename=filename)
        return gp_points

    def __preprocess_points(self, dataframe: GeoDataFrame) -> GeoDataFrame:
        """
        Preprocesses points by ensuring the 'CULTIVO' field is a string and
        filtering invalid entries.
        """
        Logger.info('🚀 Preprocessing points ...')
        dataframe['CULTIVO'] = dataframe['CULTIVO'].astype(str)
        dataframe = dataframe[dataframe['CULTIVO'] != 'nan']
        return dataframe

    def __assign_class(
            self,
            parcels: GeoDataFrame,
            points: GeoDataFrame
        ) -> GeoDataFrame:
        """
        Performs a spatial join to assign class labels to parcels.
        """
        Logger.info('🔗 Joining to assign labels ...')
        return gp.sjoin(left_df=parcels, right_df=points, how='left')

    def assign(
            self,
            filename_parcel: str,
            filename_points: str,
            output: str,
            output_filename: str,
            crs: str = '32613'
        ) -> None:
        """
        Assigns class labels from points to parcel polygons and saves the result.

        Args:
            filename_parcel : str
                Path to the parcel file (GeoPackage or shapefile).
            filename_points : str
                Path to the labeled points file (GeoPackage or shapefile).
            output : str
                Directory to save the output file.
            output_filename : str
                Name of the output file (e.g., 'result.gpkg').
            crs : str, optional
                Coordinate Reference System in EPSG format (default is '32613').
        """
        points_gdf = self.__read_vector(filename=filename_points)
        points_gdf = self.__preprocess_points(dataframe=points_gdf)
        parcels_gdf = self.__read_vector(filename=filename_parcel)
        result_gdf = self.__assign_class(parcels=parcels_gdf, points=points_gdf)
        result_gdf = result_gdf.to_crs(f'epsg:{crs}')
        os.makedirs(output, exist_ok=True)
        Logger.info(f'💾 Saving in {output}')
        result_gdf.to_file(os.path.join(output, f'{output_filename}'), driver='GPKG')


if __name__ == '__main__':
    CLI(MergeParcelsClass)
