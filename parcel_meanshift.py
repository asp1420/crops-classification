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

from jsonargparse import CLI
from rsgislib.vectorutils import createvectors
from rsgislib.segmentation import shepherdseg


class RasterSegmenter:

    def segment(
        self,
        rastername: str,
        output: str,
        outputfilename: str,
        minpxls: int=50,
        dist_thres: int=1000,
        num_clusters: int=20,
        sampling: int=1000
        ) -> None:
        """
        Get raster segmentation
        Args:
            rastername: The raster file name.
            output: Directory file name.
            outputfilename: Vector file name (include .gpkg).
            minpxls: Minimum mappable unit.
            dist_thres: Distance threshold for joining the segments.
            num_clusters: Number of clusters within the KMeans clustering.
            sampling: subsampling of the image for the data used within the KMeans
        """
        clumps = os.path.join(output, 'clumps_input.kea')
        shepherdseg.run_shepherd_segmentation(
            rastername,
            clumps,
            os.path.join(output, 'mean_input.kea'),
            num_clusters=num_clusters,
            min_n_pxls=minpxls,
            dist_thres=dist_thres,
            sampling=sampling
        )
        createvectors.polygonise_raster_to_vec_lyr(
            os.path.join(output, outputfilename),
            out_vec_lyr="",
            out_format="GPKG",
            input_img=clumps
        )


if __name__ == '__main__':
    CLI(RasterSegmenter)
