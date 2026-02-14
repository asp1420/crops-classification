//==============================================================================
// Instituto de Información Estadística y Geografíca de Jalisco (2025)
// Authors: Abraham Sánchez, Ulises Moya, Alejandro Zarate, Héctor Moreno
// Description:
//   In this project, we present a comprehensive approach that integrates
//   various parcel segmentation techniques with time-series models to analyze
//   and classify the temporal patterns of diverse agricultural crops in
//   Jalisco, Mexico. Our focus encompasses seven key crop classes: Avocado,
//   Agave, Corn grain, Citrus fruits, Banana, Sugarcane, and Mango. By
//   leveraging advanced segmentation methods, we aim to accurately delineate
//   agricultural parcels, which will serve as the foundation for applying
//   time-series models.
//
// License: MIT
// ==============================================================================

var aoi = ee.FeatureCollection("users/raulnanclares/jalisco_limite_combinado");

var wrapper = require('users/adugnagirma/gee_s1_ard:wrapper');
var helper = require('users/adugnagirma/gee_s1_ard:utilities');

var parameter = {
  START_DATE: "2020-04-01",
  STOP_DATE: "2021-03-31",
  POLARIZATION: 'VVVH',
  ORBIT: 'DESCENDING',
  GEOMETRY: aoi,
  APPLY_ADDITIONAL_BORDER_NOISE_CORRECTION: true,
  APPLY_SPECKLE_FILTERING: true,
  SPECKLE_FILTER_FRAMEWORK: 'MONO',
  SPECKLE_FILTER: 'LEE',
  SPECKLE_FILTER_KERNEL_SIZE: 5,
  SPECKLE_FILTER_NR_OF_IMAGES: 5,
  APPLY_TERRAIN_FLATTENING: true,
  DEM: ee.Image('USGS/SRTMGL1_003'),
  TERRAIN_FLATTENING_MODEL: 'VOLUME',
  TERRAIN_FLATTENING_ADDITIONAL_LAYOVER_SHADOW_BUFFER: 0,
  FORMAT: 'DB',
  CLIP_TO_ROI: false,
  SAVE_ASSETS: false
};

var s1_processed = wrapper.s1_preproc(parameter);
s1_processed = s1_processed[1];

if (parameter.FORMAT == 'DB') {
  s1_processed = s1_processed.map(helper.lin_to_db);
}

var months2020 = ee.List.sequence(4, 12).map(function(month) {
  var start = ee.Date.fromYMD(2020, month, 1);
  var end = start.advance(1, 'month');

  var collection = s1_processed
    .filterDate(start, end)
    .filterBounds(aoi)
    .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VV'))
    .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VH'))
    .filter(ee.Filter.eq('orbitProperties_pass', 'DESCENDING'));

  return collection.median()
    .select(['VV', 'VH']).float()
    .set('month', month)
    .set('year', 2020)
    .set('system:time_start', start.millis());
});

var months2021 = ee.List.sequence(1, 3).map(function(month) {
  var start = ee.Date.fromYMD(2021, month, 1);
  var end = start.advance(1, 'month');

  var collection = s1_processed
    .filterDate(start, end)
    .filterBounds(aoi)
    .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VV'))
    .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VH'))
    .filter(ee.Filter.eq('orbitProperties_pass', 'DESCENDING'));

  return collection.median()
    .select(['VV', 'VH']).float()
    .set('month', month)
    .set('year', 2021)
    .set('system:time_start', start.millis());
});

var compositeCollection = ee.ImageCollection.fromImages(months2020)
  .merge(ee.ImageCollection.fromImages(months2021));


var abril2020 = compositeCollection.filter(ee.Filter.and(
  ee.Filter.eq('month', 4), ee.Filter.eq('year', 2020))).first();

var mayo2020 = compositeCollection.filter(ee.Filter.and(
  ee.Filter.eq('month', 5), ee.Filter.eq('year', 2020))).first();

var junio2020 = compositeCollection.filter(ee.Filter.and(
  ee.Filter.eq('month', 6), ee.Filter.eq('year', 2020))).first();

var julio2020 = compositeCollection.filter(ee.Filter.and(
  ee.Filter.eq('month', 7), ee.Filter.eq('year', 2020))).first();

var agosto2020 = compositeCollection.filter(ee.Filter.and(
  ee.Filter.eq('month', 8), ee.Filter.eq('year', 2020))).first();

var septiembre2020 = compositeCollection.filter(ee.Filter.and(
  ee.Filter.eq('month', 9), ee.Filter.eq('year', 2020))).first();

var octubre2020 = compositeCollection.filter(ee.Filter.and(
  ee.Filter.eq('month', 10), ee.Filter.eq('year', 2020))).first();

var noviembre2020 = compositeCollection.filter(ee.Filter.and(
  ee.Filter.eq('month', 11), ee.Filter.eq('year', 2020))).first();

var diciembre2020 = compositeCollection.filter(ee.Filter.and(
  ee.Filter.eq('month', 12), ee.Filter.eq('year', 2020))).first();

var enero2021 = compositeCollection.filter(ee.Filter.and(
  ee.Filter.eq('month', 1), ee.Filter.eq('year', 2021))).first();

var febrero2021 = compositeCollection.filter(ee.Filter.and(
  ee.Filter.eq('month', 2), ee.Filter.eq('year', 2021))).first();

var marzo2021 = compositeCollection.filter(ee.Filter.and(
  ee.Filter.eq('month', 3), ee.Filter.eq('year', 2021))).first();


Export.image.toDrive({
  image: abril2020.clip(aoi),
  description: 's1_2020_04',
  folder: 'Sentinel1_2020',
  scale: 10,
  region: aoi.geometry().bounds(),
  maxPixels: 1e13,
  crs: 'EPSG:32613',
  fileFormat: 'GeoTIFF'
});

Export.image.toDrive({
  image: mayo2020.clip(aoi),
  description: 's1_2020_05',
  folder: 'Sentinel1_2020',
  scale: 10,
  region: aoi.geometry().bounds(),
  maxPixels: 1e13,
  crs: 'EPSG:32613',
  fileFormat: 'GeoTIFF'
});

Export.image.toDrive({
  image: junio2020.clip(aoi),
  description: 's1_2020_06',
  folder: 'Sentinel1_2020',
  scale: 10,
  region: aoi.geometry().bounds(),
  maxPixels: 1e13,
  crs: 'EPSG:32613',
  fileFormat: 'GeoTIFF'
});

Export.image.toDrive({
  image: julio2020.clip(aoi),
  description: 's1_2020_07',
  folder: 'Sentinel1_2020',
  scale: 10,
  region: aoi.geometry().bounds(),
  maxPixels: 1e13,
  crs: 'EPSG:32613',
  fileFormat: 'GeoTIFF'
});

Export.image.toDrive({
  image: agosto2020.clip(aoi),
  description: 's1_2020_08',
  folder: 'Sentinel1_2020',
  scale: 10,
  region: aoi.geometry().bounds(),
  maxPixels: 1e13,
  crs: 'EPSG:32613',
  fileFormat: 'GeoTIFF'
});

Export.image.toDrive({
  image: septiembre2020.clip(aoi),
  description: 's1_2020_09',
  folder: 'Sentinel1_2020',
  scale: 10,
  region: aoi.geometry().bounds(),
  maxPixels: 1e13,
  crs: 'EPSG:32613',
  fileFormat: 'GeoTIFF'
});

Export.image.toDrive({
  image: octubre2020.clip(aoi),
  description: 's1_2020_10',
  folder: 'Sentinel1_2020',
  scale: 10,
  region: aoi.geometry().bounds(),
  maxPixels: 1e13,
  crs: 'EPSG:32613',
  fileFormat: 'GeoTIFF'
});

Export.image.toDrive({
  image: noviembre2020.clip(aoi),
  description: 's1_2020_11',
  folder: 'Sentinel1_2020',
  scale: 10,
  region: aoi.geometry().bounds(),
  maxPixels: 1e13,
  crs: 'EPSG:32613',
  fileFormat: 'GeoTIFF'
});

Export.image.toDrive({
  image: diciembre2020.clip(aoi),
  description: 's1_2020_12',
  folder: 'Sentinel1_2020',
  scale: 10,
  region: aoi.geometry().bounds(),
  maxPixels: 1e13,
  crs: 'EPSG:32613',
  fileFormat: 'GeoTIFF'
});

Export.image.toDrive({
  image: enero2021.clip(aoi),
  description: 's1_2021_01',
  folder: 'Sentinel1_2021',
  scale: 10,
  region: aoi.geometry().bounds(),
  maxPixels: 1e13,
  crs: 'EPSG:32613',
  fileFormat: 'GeoTIFF'
});

Export.image.toDrive({
  image: febrero2021.clip(aoi),
  description: 's1_2021_02',
  folder: 'Sentinel1_2021',
  scale: 10,
  region: aoi.geometry().bounds(),
  maxPixels: 1e13,
  crs: 'EPSG:32613',
  fileFormat: 'GeoTIFF'
});

Export.image.toDrive({
  image: marzo2021.clip(aoi),
  description: 's1_2021_03',
  folder: 'Sentinel1_2021',
  scale: 10,
  region: aoi.geometry().bounds(),
  maxPixels: 1e13,
  crs: 'EPSG:32613',
  fileFormat: 'GeoTIFF'
});

var visParams = {
  bands: ['VV', 'VH'],
  min: [-20, -25],
  max: [0, -5]
};

Map.centerObject(aoi, 10);
Map.addLayer(aoi, {color: 'red'}, 'Área de Interés');
Map.addLayer(abril2020, visParams, 'Abril 2020');
Map.addLayer(marzo2021, visParams, 'Marzo 2021');