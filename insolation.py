import zipfile
import shutil
import cdsapi
import netCDF4
import numpy as np
import pandas as pd
import xarray as xr
from datetime import datetime, timedelta
from pymongo import MongoClient
import logging
import os
from shapely.geometry import shape, Point, Polygon
import json

import config

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# Значения из config.py
MONGO_CONNECT_STRING = config.MONGO_CONNECT_STRING
DATABASE_NAME = config.DATABASE_NAME
COLLECTION_NAME = config.COLLECTION_NAME
CDS_API_URL = config.CDS_API_URL
CDS_API_KEY = config.CDS_API_KEY
DATASET_NAME = config.DATASET_NAME

def fetch_process_xarray(geojson: dict, time_period: list | str | None) -> xr.Dataset:
    """
    Получает данные об инсоляции ("surface_solar_radiation_downwards")
    для переданного полигона или точки и временного промежутка,
    сохраняет результат в MongoDB, затем извлекает его и
    возвращает в формате xarray.Dataset.

    Args:
        geojson (dict): GeoJSON-объект с одной feature, содержащий Point или Polygon.
        time_period (list | str | None): Временной интервал (одна дата или [начало, конец]) в формате 'YYYY-MM-DD'.

    Returns:
        xr.Dataset: Данные в формате xarray с координатами "longitude", "latitude", "time".
    """
    geometry = shape(geojson['features'][0]['geometry'])
    properties = geojson['features'][0].get('properties', None)

    if isinstance(geometry, Point):
        lat_range, lon_range = (geometry.y, geometry.y), (geometry.x, geometry.x)
    elif isinstance(geometry, Polygon):
        # bounds: (min_lon, min_lat, max_lon, max_lat)
        bounds = geometry.bounds
        lat_range = (bounds[1], bounds[3])
        lon_range = (bounds[0], bounds[2])
    else:
        raise ValueError("GeoJSON должен содержать Point или Polygon.")

    if isinstance(time_period, str):
        start_date, end_date = time_period, time_period
    elif isinstance(time_period, list) and len(time_period) == 2:
        start_date, end_date = time_period
    else:
        raise ValueError("Неверный формат времени. Должна быть одна дата или список из двух дат.")

    # Функция для сохранения данных в MongoDB
    def save_to_mongodb(data: list[dict]) -> None:
        """Сохраняет данные в MongoDB."""
        if not data:
            return
        try:
            with MongoClient(MONGO_CONNECT_STRING) as client:
                db = client[DATABASE_NAME]
                collection = db[COLLECTION_NAME]
                collection.insert_many(data)
                logging.info("Данные успешно сохранены в MongoDB.")
        except Exception as e:
            logging.error(f"Ошибка при сохранении в MongoDB: {e}")

    # Функция для скачивания и обработки данных по конкретной дате
    def fetch_data(date: str) -> list[dict]:
        """Запрашивает данные в формате ZIP, распаковывает и обрабатывает их."""
        request = {
            "variable": ["surface_solar_radiation_downwards"],  # Инсоляция
            'product_type': 'reanalysis',
            'year': date[:4],
            'month': date[5:7],
            'day': date[8:10],
            'time': ['00:00'],
            'format': 'zip',  # Скачиваем ZIP
            'area': [
                lat_range[1],  # max_lat
                lon_range[0],  # min_lon
                lat_range[0],  # min_lat
                lon_range[1]   # max_lon
            ]
        }

        target_zip = f'solar_radiation_{date}.zip'
        try:
            client = cdsapi.Client(url=CDS_API_URL, key=CDS_API_KEY)
            logging.info(f'Скачивание данных за {date}...')
            client.retrieve(DATASET_NAME, request, target_zip)
        except Exception as e:
            logging.error(f"Ошибка скачивания данных за {date}: {e}")
            return []

        # Папка, zip
        extract_folder = f"temp_extracted_{date}"
        os.makedirs(extract_folder, exist_ok=True)

        try:
            with zipfile.ZipFile(target_zip, 'r') as zip_ref:
                zip_ref.extractall(extract_folder)
                extracted_files = zip_ref.namelist()
                nc_file = next((f for f in extracted_files if f.endswith('.nc')), None)
                if not nc_file:
                    raise FileNotFoundError("В архиве не найден netCDF-файл (.nc).")
        except Exception as e:
            logging.error(f"Ошибка при распаковке zip {target_zip}: {e}")
            return []
        
        full_nc_path = os.path.join(extract_folder, nc_file)
        records = []
        try:
            with netCDF4.Dataset(full_nc_path, 'r') as ncfile:
                latitudes = ncfile.variables['latitude'][:]
                longitudes = ncfile.variables['longitude'][:]
                variable_data = ncfile.variables['ssrd'][:]
                if variable_data.ndim == 3:
                    # (time, lat, lon) => берём среднее по времени
                    variable_data = variable_data.mean(axis=0)
                lons, lats = np.meshgrid(longitudes, latitudes)
                #список словарей
                for lat_val, lon_val, rad_val in zip(lats.flatten(), lons.flatten(), variable_data.flatten()):
                    records.append({
                        'latitude': float(lat_val),
                        'longitude': float(lon_val),
                        'solar_radiation': float(rad_val),
                        'date': datetime.strptime(date, "%Y-%m-%d")
                    })
        except Exception as e:
            logging.error(f"Ошибка при чтении netCDF {full_nc_path}: {e}")
            return []
        finally:
            try:
                os.remove(target_zip)
                shutil.rmtree(extract_folder)
            except OSError as e:
                logging.warning(f'Не удалось удалить временные файлы: {e}')
        
        return records

    # диапазон дат
    date_list = [
        datetime.strptime(start_date, "%Y-%m-%d") + timedelta(days=i)
        for i in range((datetime.strptime(end_date, "%Y-%m-%d") - datetime.strptime(start_date, "%Y-%m-%d")).days + 1)
    ]
    
    # данные за каждую дату
    all_data = []
    for dt in date_list:
        all_data.extend(fetch_data(dt.strftime("%Y-%m-%d")))
    # в MongoDB
    save_to_mongodb(all_data)

    # из MongoDB
    try:
        with MongoClient(MONGO_CONNECT_STRING) as client:
            db = client[DATABASE_NAME]
            collection = db[COLLECTION_NAME]
            query = {
                "date": {
                    "$gte": datetime.strptime(start_date, "%Y-%m-%d"),
                    "$lte": datetime.strptime(end_date, "%Y-%m-%d")
                }
            }
            stored_data = pd.DataFrame(list(collection.find(query)))
    except Exception as e:
        raise Exception(f"Ошибка загрузки данных из MongoDB: {e}")

    if stored_data.empty:
        return xr.Dataset()

    stored_data['date'] = pd.to_datetime(stored_data['date'])

    stored_data.drop(columns=['_id'], errors='ignore', inplace=True)

    #xarray.Dataset
    ds = xr.Dataset(
        {
            'solar_radiation': (
                ['time', 'latitude', 'longitude'],
                stored_data.pivot_table(
                    index='date',
                    columns=['latitude', 'longitude'],
                    values='solar_radiation'
                ).values
            )
        },
        coords={
            'time': stored_data['date'].unique(),
            'latitude': stored_data['latitude'].unique(),
            'longitude': stored_data['longitude'].unique()
        }
    )

    return ds


#пример вызова fetch_process_xarray()

if __name__ == "__main__":
    # GeoJSON с полигоном
    example_geojson = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [
                        [
                            [30.0, 50.0],
                            [30.5, 50.0],
                            [30.5, 50.5],
                            [30.0, 50.5],
                            [30.0, 50.0]  # замкнутый полигон
                        ]
                    ]
                },
                "properties": {}
            }
        ]
    }

    #временный интервал
    time_range = ["2025-01-01", "2025-01-03"]

    #получаем xarray.Dataset
    ds_result = fetch_process_xarray(example_geojson, time_range)

    print(ds_result)
    # ds_result содержит координаты (time, latitude, longitude)
    # и переменную solar_radiation.

