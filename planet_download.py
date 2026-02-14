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
import requests
import urllib.request

from tqdm import tqdm
from typing import Any
from jsonargparse import CLI

class PlanetAPI:

    def __init__(self, api_key, bbox, product_type, product_date, dir_out) -> None:
        self.api_key = api_key
        self.bbox = ','.join(map(str, bbox))
        self.product = f"planet_medres_{product_type}_{product_date}_mosaic"
        self.dir = os.path.join(dir_out,self.product)
        self.api_url = "https://api.planet.com/basemaps/v1/mosaics"
    
    def __make_out_directory(self) -> None:
        if not os.path.exists(self.dir):
            os.makedirs(self.dir)
        else:
            print("Warning! - Quad directory already exist.")

    def __download_quads(self, items) -> None:
        print("Downloading quads...")
        for i in tqdm(items, ncols=100, ascii=True):
            link = i['_links']['download']
            name = i['id']
            name = name + '.tiff'
            filename = os.path.join(self.dir, name)

            if not os.path.isfile(filename):
                urllib.request.urlretrieve(link, filename)
            else:
                print(f"Warning! - Quad {name} already exist in folder.")
        print("Process finished.")

    def __get_quads_from_request(self) -> Any:
        session = requests.Session()
        session.auth = (self.api_key, "")

        parameters = {
            "name__is" : self.product 
        }

        res = session.get(self.api_url, params = parameters)
        mosaic = res.json()
        mosaic_id = mosaic['mosaics'][0]['id']

        search_parameters = {
            'bbox': self.bbox,
            '_page_size': 1000, 
            'minimal': False
        }

        quads_url = f"{self.api_url}/{mosaic_id}/quads"
        res = session.get(quads_url, params=search_parameters, stream=True)

        quads = res.json()
        items = quads['items']
        return items

    def start_download_process(self) -> None:
        self.__make_out_directory()
        items = self.__get_quads_from_request()
        self.__download_quads(items=items)
        

def command(api_key: str, bbox: list, product_type: str, product_date: str, dir_out: str):
    """Execute the download of the Quads form Planet API.

    Args:
        api_key: Key to access Planet API.
        bbox: The bounding box of the mosaic.
        product_type: Type of product to request in the API
        dir_out: Name of the directory where the files will be stored (if not exist, will be created)
    """
    planet = PlanetAPI(api_key=api_key, bbox=bbox, product_type=product_type, product_date=product_date, dir_out=dir_out)
    planet.start_download_process()

if __name__ == "__main__":
    CLI(command)
