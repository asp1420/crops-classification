# A Two-Stage Approach for Large-Scale Crop Type Mapping: Parcel Segmentation and Satellite Time Series Crop Classification

<img src="logo.svg" width="512"/>

![build succeeded](https://img.shields.io/badge/Application-Geo-blue.svg) ![build succeeded](https://img.shields.io/badge/Version-0.1-yellow.svg)  ![build succeeded](https://img.shields.io/badge/Python-3.12+-brightgreen.svg) ![build succeeded](https://img.shields.io/badge/License-MIT-purple.svg)

## 📖 Overview

A geospatial machine learning pipeline for agricultural crop classification in Jalisco, Mexico. This project integrates parcel segmentation (using Mask R-CNN and SegFormer) with time-series analysis of Sentinel satellite data to classify 7 crop types: Avocado, Agave, Corn grain, Citrus fruits, Banana, Sugarcane, and Mango.

**Three main steps:**
1. **Parcel Segmentation** - CNN-based detection using satellite imagery
2. **Zonal Statistics** - Extract temporal patterns from 12-month Sentinel data
3. **Crop Classification** - Time-series models predict crop type from satellite features

## 📦 Requirements

- **Python**: 3.12 or higher
- **System**: [GDAL](https://gdal.org/en/stable/), GEOS

Install all required libraries:

```bash
pip install -r requirements.txt
```

> ⚠️ **RSGISLib Installation**: Install `rsgislib` via conda instead of pip:
> ```bash
> conda install -c conda-forge rsgislib
> ```
> See [RSGISLib documentation](https://github.com/remotesensinginfo/rsgislib) for additional details.

**Key dependencies**: **Deep Learning** - PyTorch, PyTorch Lightning, TorchVision, TorchMetrics | **Time Series** - TSAI, FastAI, FastCore | **Geospatial** - GeoPandas, Rasterio, RasterStats, Shapely | **Data Processing** - NumPy, Pandas, Scikit-learn | **Visualization** - Matplotlib, Seaborn | **Image Processing** - Albumentations, OpenCV, Pillow, pycocotools | **Configuration & ML** - JSONArgparse, Optuna, Imbalanced-learn

See `requirements.txt` for the complete list with versions.

## 🗺️ Parcel Segmentation

The raster imagery used for parcel segmentation consists of WorldView-2 mosaics, which were downloaded using the [Planet](https://www.planet.com/) project.

The following diagram shows the process for extracting the parcel delimitations.

#### Base Raster Generation

<img src="images/parcel-segmentation.png" width="512"/>

The mosaics are downloaded using the Planet project, which requires an API key through an account. It contains dozens of rasters (depending on the total area).

The final result is an 8 bits compressed raster that delimitates Jalisco state.

> 💡 The 5 channel raster, created during join process is only applicable for Mask RCNN model.

- **Download Mosaics:**

```bash
python planet_download.py command \
       --config configs/planet_config.yaml
```

- **Mosaics to VRT:**

```bash
find /path/mosaics/ -type f > /path/mosaics/list.txt
```

- **VRT to TIFF:**

> 💡 Compression and 8 bits normalization are applied in command above.

```bash
gdalwarp -overwrite -ot Byte -of GTiff \
        -co COMPRESS=DEFLATE -co PREDICTOR=2 \
        -co ZLEVEL=9 -co BIGTIFF=YES \
        /path/mosaics/raster.vrt /path/mosaics/raster.tif
```

- **Join Rasters:**

```bash
python parcel_stackraster.py stack \
       --config configs/parcel_stack.yaml
```

The result of this process is the input for the following process.

#### Parcel Detection / Segmentation

The process consists of generating a CNN model capable of detecting parcels from raster imagery. In order to create the model, a dataset must be generated, which will be used as input for the training and validation process. Once the model is established, it is used to perform inference across the entire Jalisco territory. The output is a raster representing the parcels, from which a set of polygons will be extracted.

The following figure shows the process:

<img src="images/raster-to-vector.png" width="512"/>

- **Parcel Labeling:** This process is performed by humans using the QGIS application.

- **Dataset Creation:**

```bash
python parcel_chunk.py generate \
       --config configs/parcel_chunk.yaml
```

- **Training and Validation:**

The input dataset is split into training and validation sets. The sets consist of images (chunks) of size 256x256.

```bash
# Mask RCNN
python parcel_trainmrcnn.py fit \
       --config configs/fit_mrcnn.yaml
```
or 

```bash
# SegFormer
python parcel_trainsegformer.py fit \
       --config configs/fit_segformer.yaml
```

> 💡 The process generates a model file (.ckpt).

- **Inference:**

The inference uses the model file as input.

```bash
python parcel_predict.py predict \
       --config configs/parcel_predict.yaml
```

- **Raster to Vector:**

The result of the inference is a georeferenced raster that contains the detected parcels. The raster is then converted to polygons using QGIS.

## 🛰️ Google Earth Engine (GEE) Sentinel Data Extraction

This section covers the extraction of satellite imagery time-series data from Google Earth Engine using Sentinel-1 SAR and Sentinel-2 optical data. These scripts automate the download and processing of satellite imagery for crop classification analysis.

#### Sentinel Data Overview

The scripts in `gee_scripts/` extract monthly composites (Apr 2020 - Mar 2021) from:

| Data Source | Bands | Resolution | Advantages |
|---|---|---|---|
| **Sentinel-1** (SAR) | VV, VH | 10m | Cloud penetration, consistent coverage |
| **Sentinel-2** (Optical) | B2-B4, B5-B8, B11-B12 | 10-20m | High spectral resolution, vegetation indices |

- **Sentinel-1 Data Extraction:**

The script `gee_scripts/s1_gee.js` processes Sentinel-1 SAR radar data (April 2020 - March 2021), extracting VV and VH polarization bands. SAR data penetrates clouds, making it ideal for consistent coverage in tropical regions. The script applies noise reduction, terrain correction, and creates monthly composites. Output: 12 GeoTIFF files ready for download.

- **Sentinel-2 Data Extraction:**

The script `gee_scripts/s2_gee.js` processes Sentinel-2 optical data (April 2020 - March 2021), filtering for cloud-free observations (< 30% coverage). It extracts 8 agriculture-relevant bands: visible (RGB), near-infrared, and shortwave infrared for vegetation and crop stress analysis. The script applies cloud masking and radiometric calibration, then creates monthly composites. Output: 12 GeoTIFF files ready for download.

#### How to Use the GEE Scripts

1. **Sentinel-1:** Open `gee_scripts/s1_gee.js` in [Google Earth Engine Code Editor](https://code.earthengine.google.com/) and run. Files export to `Sentinel1_2020/` and `Sentinel1_2021/` in your Google Drive.

2. **Sentinel-2:** Open `gee_scripts/s2_gee.js` in [Google Earth Engine Code Editor](https://code.earthengine.google.com/) and run. Files export to `Sentinel2_2020/` and `Sentinel2_2021/` in your Google Drive.

3. **Configure AOI:** Edit the `aoi` variable in both scripts to point to your region of interest.

#### Expected Output

After running both scripts, you will have:

```
Sentinel1_2020/
  ├── s1_2020_04.tif
  ├── s1_2020_05.tif
  ├── ...
  └── s1_2020_12.tif

Sentinel1_2021/
  ├── s1_2021_01.tif
  ├── s1_2021_02.tif
  └── s1_2021_03.tif

Sentinel2_2020/
  ├── s2_2020_04.tif
  ├── s2_2020_05.tif
  ├── ...
  └── s2_2020_12.tif

Sentinel2_2021/
  ├── s2_2021_01.tif
  ├── s2_2021_02.tif
  └── s2_2021_03.tif
```

Each file is a georeferenced GeoTIFF with:
- **Sentinel-1**: 2 bands (VV, VH)
- **Sentinel-2**: 8 bands (B2, B3, B4, B5, B6, B7, B8, B11, B12)
- **CRS**: EPSG:32613 (UTM Zone 13N)
- **Resolution**: 10 meters
- **Extent**: Jalisco state (or your configured AOI)

> 💡 These raster files are the input for **Step 1: Raster Statistics Extraction** in the crop classification pipeline.

## 📈 Crop Classification and Time-Series Analysis

This pipeline extracts temporal information from satellite imagery and classifies agricultural crops using time-series models. The process integrates zonal statistics from segmented parcels with machine learning to identify crop types throughout the growing season.

The following figure shows the process:

<img src="images/crop-classification.png" width="768"/>

#### 1. Raster Statistics Extraction

Extract mean values from each satellite band for every segmented parcel across all time steps.

- **Compute Statistics:**

```bash
python crop_stats.py stats \
       --config configs/crop_stats.yaml
```

> 💡 Each file produces a CSV with mean values per band and polygon.

- **Concatenate Statistics:**

```bash
python crop_stats.py concat \
       --config configs/crop_stats_concat.yaml
```

#### 2. Statistical Normalization

Normalize the zonal statistics to zero mean and unit variance. This step fixes outliers and ensures consistent feature scaling across all satellite bands.

- **Normalize Training Data:**

```bash
python crop_stats.py normalize \
       --config configs/crop_stats_norm.yaml
```

- **Normalize Inference Data:**

```bash
python crop_stats.py normalize \
       --config configs/crop_stats_norm.yaml
```

#### 3. Model Input Preparation

Merge Sentinel-1 and Sentinel-2 statistics, filter target crops, and encode labels for model input.

```bash
python crop_stats.py statsmodel \
       --config configs/crop_stats_model.yaml
```

> 💡 This generates two files:
> - `fortrain_stats.csv` - Data with labeled crops for training
> - `forinference_stats.csv` - Data for prediction on unlabeled parcels

#### 4. Dataset Creation

Split the model statistics into training, validation, and test sets. This ensures unbiased model evaluation.

```bash
python crop_stats.py split \
       --config configs/crop_stats_split.yaml
```

> 💡 Generates three files:
> - `train.csv` - 70% of data for training
> - `validation.csv` - 20% for validation during training
> - `test.csv` - 10% for final evaluation

#### 5. Training and Validation

Train a time-series transformer model on the prepared dataset. The model learns temporal patterns to classify crop types.

```bash
python crop_train.py fit \
       --config configs/fit_crops.yaml
```

> 💡 The process generates a model file (`.ckpt`).

#### 6. Inference

Use the trained model to predict crop types for parcels with unknown labels.

```bash
python crop_predict.py predict \
       --config configs/crop_predict.yaml
```

> 💡 The result is `prediction.csv` containing:
> - `fid` - Parcel ID
> - `preds` - Predicted crop class
> - `max_prob` - Confidence of prediction
> - `probs` - Probability distribution across all crop classes

#### 7. Join Results to Vectors

Link predictions back to the original parcel polygon geometries in QGIS:

1. Open your parcel vector file (`.gpkg` or `.shp`)
2. Load the `prediction.csv` file using "Data Provider" → "Delimited Text"
3. Perform a spatial join using `fid` as the key field
4. The `preds` column will contain the crop classification for each parcel

#### 8. Final Map Rendering

Create publication-ready maps with the classified crops displayed on satellite imagery:

1. Style the parcel layer by the `preds` column using categorical symbology
2. Assign distinct colors to each crop class
3. Add transparency (50-70%) to overlay predictions on satellite basemap
4. Export as final map (PDF, PNG, or GeoTIFF)

> 💡 Use the `max_prob` column to filter uncertain predictions (< 0.7) for quality control.

## 🤝 Contributing

Contributions are welcome! Please feel free to open an issue for any suggestions or improvements.

## 📜 License

This project is licensed under the MIT License - see the [LICENSE](./LICENSE) file for details.

## 🙏 Acknowledgments

This project leverages the following open-source ecosystems:

- **Deep Learning**: [PyTorch](https://pytorch.org/), [PyTorch Lightning](https://www.lightning.ai/), [TorchVision](https://pytorch.org/vision/), [TorchMetrics](https://torchmetrics.readthedocs.io/)
- **Geospatial**: [GDAL](https://gdal.org/), [GeoPandas](https://geopandas.org/), [Rasterio](https://rasterio.readthedocs.io/), [RasterStats](https://pythonhosted.org/rasterstats/), [Shapely](https://shapely.readthedocs.io/)
- **Time Series**: [TSAI](https://timeseriesai.github.io/tsai/), [FastAI](https://www.fast.ai/)
- **Data Science**: [NumPy](https://numpy.org/), [Pandas](https://pandas.pydata.org/), [Scikit-learn](https://scikit-learn.org/), [Imbalanced-learn](https://imbalanced-learn.org/)
- **Image Processing**: [Albumentations](https://albumentations.ai/), [OpenCV](https://opencv.org/), [Pillow](https://pillow.readthedocs.io/), [pycocotools](https://github.com/cocodataset/cocoapi)
- **Visualization**: [Matplotlib](https://matplotlib.org/), [Seaborn](https://seaborn.pydata.org/), [TensorBoard](https://www.tensorflow.org/tensorboard)
- **Segmentation**: [SegFormer](https://github.com/NVlabs/SegFormer), [Mask R-CNN](https://github.com/facebookresearch/detectron2)
- **Satellite Data**: [Google Earth Engine](https://earthengine.google.com/), [Planet Labs](https://www.planet.com/)
- **Configuration**: [JSONArgparse](https://github.com/omni-us/jsonargparse), [Optuna](https://optuna.org/), [TQDM](https://tqdm.github.io/)

Special thanks to IIEG (Instituto de Información Estadística y Geográfica de Jalisco) for supporting this research.
