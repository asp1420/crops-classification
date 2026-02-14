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

function maskS2clouds(image) {
  var scl = image.select('SCL');
  var cloudMask = scl.neq(3).and(scl.neq(8)).and(scl.neq(9)).and(scl.neq(10)).and(scl.neq(11));
  
  return image.updateMask(cloudMask)
      .multiply(0.0001)
      .select(['B3', 'B4', 'B5', 'B6', 'B7', 'B8', 'B11', 'B12'])
      .copyProperties(image, ['system:time_start', 'system:index']);
}

var startDate = ee.Date('2020-04-01');
var endDate = ee.Date('2021-03-31');

var testCollection = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
  .filterDate(startDate, endDate)
  .filterBounds(aoi)
  .limit(1);

var months2020 = ee.List.sequence(4, 12, 1).map(function(month) {
  var start = ee.Date.fromYMD(2020, month, 1);
  var end = start.advance(1, 'month');

  var collection = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
    .filterDate(start, end)
    .filterBounds(aoi)
    .filter(ee.Filter.lte('CLOUDY_PIXEL_PERCENTAGE', 30))
    .map(maskS2clouds);

  var composite = collection.median();

  return composite
    .set('month', month)
    .set('year', 2020)
    .set('system:time_start', start.millis());
});

var months2021 = ee.List.sequence(1, 3, 1).map(function(month) {
  var start = ee.Date.fromYMD(2021, month, 1);
  var end = start.advance(1, 'month');

  var collection = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
    .filterDate(start, end)
    .filterBounds(aoi)
    .filter(ee.Filter.lte('CLOUDY_PIXEL_PERCENTAGE', 30))
    .map(maskS2clouds);

  var composite = collection.median();

  return composite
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
  description: 's2_2020_04',
  folder: 'Sentinel2_2020',
  scale: 10,
  region: aoi.geometry().bounds(),
  maxPixels: 1e13,
  crs: 'EPSG:32613',
  fileFormat: 'GeoTIFF'
});

Export.image.toDrive({
  image: mayo2020.clip(aoi),
  description: 's2_2020_05',
  folder: 'Sentinel2_2020',
  scale: 10,
  region: aoi.geometry().bounds(),
  maxPixels: 1e13,
  crs: 'EPSG:32613',
  fileFormat: 'GeoTIFF'
});

Export.image.toDrive({
  image: junio2020.clip(aoi),
  description: 's2_2020_06',
  folder: 'Sentinel2_2020',
  scale: 10,
  region: aoi.geometry().bounds(),
  maxPixels: 1e13,
  crs: 'EPSG:32613',
  fileFormat: 'GeoTIFF'
});

Export.image.toDrive({
  image: julio2020.clip(aoi),
  description: 's2_2020_07',
  folder: 'Sentinel2_2020',
  scale: 10,
  region: aoi.geometry().bounds(),
  maxPixels: 1e13,
  crs: 'EPSG:32613',
  fileFormat: 'GeoTIFF'
});

Export.image.toDrive({
  image: agosto2020.clip(aoi),
  description: 's2_2020_08',
  folder: 'Sentinel2_2020',
  scale: 10,
  region: aoi.geometry().bounds(),
  maxPixels: 1e13,
  crs: 'EPSG:32613',
  fileFormat: 'GeoTIFF'
});

Export.image.toDrive({
  image: septiembre2020.clip(aoi),
  description: 's2_2020_09',
  folder: 'Sentinel2_2020',
  scale: 10,
  region: aoi.geometry().bounds(),
  maxPixels: 1e13,
  crs: 'EPSG:32613',
  fileFormat: 'GeoTIFF'
});

Export.image.toDrive({
  image: octubre2020.clip(aoi),
  description: 's2_2020_10',
  folder: 'Sentinel2_2020',
  scale: 10,
  region: aoi.geometry().bounds(),
  maxPixels: 1e13,
  crs: 'EPSG:32613',
  fileFormat: 'GeoTIFF'
});

Export.image.toDrive({
  image: noviembre2020.clip(aoi),
  description: 's2_2020_11',
  folder: 'Sentinel2_2020',
  scale: 10,
  region: aoi.geometry().bounds(),
  maxPixels: 1e13,
  crs: 'EPSG:32613',
  fileFormat: 'GeoTIFF'
});

Export.image.toDrive({
  image: diciembre2020.clip(aoi),
  description: 's2_2020_12',
  folder: 'Sentinel2_2020',
  scale: 10,
  region: aoi.geometry().bounds(),
  maxPixels: 1e13,
  crs: 'EPSG:32613',
  fileFormat: 'GeoTIFF'
});

Export.image.toDrive({
  image: enero2021.clip(aoi),
  description: 's2_2021_01',
  folder: 'Sentinel2_2021',
  scale: 10,
  region: aoi.geometry().bounds(),
  maxPixels: 1e13,
  crs: 'EPSG:32613',
  fileFormat: 'GeoTIFF'
});

Export.image.toDrive({
  image: febrero2021.clip(aoi),
  description: 's2_2021_02',
  folder: 'Sentinel2_2021',
  scale: 10,
  region: aoi.geometry().bounds(),
  maxPixels: 1e13,
  crs: 'EPSG:32613',
  fileFormat: 'GeoTIFF'
});

Export.image.toDrive({
  image: marzo2021.clip(aoi),
  description: 's2_2021_03',
  folder: 'Sentinel2_2021',
  scale: 10,
  region: aoi.geometry().bounds(),
  maxPixels: 1e13,
  crs: 'EPSG:32613',
  fileFormat: 'GeoTIFF'
});

var visParams = {
  bands: ['B3', 'B4', 'B5'],
  min: 0,
  max: 0.3,
  gamma: 1.4
};

Map.centerObject(aoi, 10);
Map.addLayer(aoi, {color: 'red'}, 'Área de Interés');
Map.addLayer(abril2020, visParams, 'Abril 2020');
Map.addLayer(marzo2021, visParams, 'Marzo 2021');