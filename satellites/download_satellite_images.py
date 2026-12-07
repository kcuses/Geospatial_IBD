"""
Google Earth Engine Landsat-8 Image Export Pipeline
---------------------------------------------------
This script downloads cloud-masked Landsat-8 composite imagery for
locations across Telangana, India using Google Earth Engine for a
specified date range.

How to Download Images:
1. Authenticate with Google Earth Engine (once in terminal):
       earthengine authenticate
2. Prepare a CSV file with columns: lon, lat, cellname, country.
3. Update INPUT_CSV, DRIVE_FOLDER, START_DATE, and END_DATE below
   (change the date range and folder name for each year you want).
4. Run the script:
       python download_satellite_images.py
   Exported GeoTIFF patches will appear in your Google Drive under DRIVE_FOLDER.
"""

# ============================================================
# Imports
# ============================================================

from __future__ import annotations

import time

import ee
import pandas as pd


# ============================================================
# Earth Engine Authentication
# ============================================================

# Modern authentication workflow
# Run once in terminal:
# earthengine authenticate

ee.Initialize()

print("Earth Engine initialized successfully.")


# ============================================================
# Configuration Parameters
# ============================================================

# Input CSV containing Telangana grid locations
INPUT_CSV = "data/Telangana_year.csv"

# Google Drive export folder
DRIVE_FOLDER = "telangana_2023"

# Temporal filtering (YYYY-MM-DD)
START_DATE = "2023-01-01"
END_DATE = "2023-12-31"

# Export dimensions
IMAGE_DIMS = "224x224"

# Half-width of image patch in degrees (~5 km half-width, ~10 km × 10 km window)
PATCH_RESOLUTION = 0.045

# Band preset ("RGB" or "IR") from Landsat Collection 2 Level 2
BAND_SELECTION = "RGB"
BAND_PRESETS = {
    "RGB": ["SR_B4", "SR_B3", "SR_B2"],
    "IR": ["SR_B7", "SR_B6", "SR_B5"],
}

# Export throttling
EXPORT_DELAY_SECONDS = 10
BATCH_PAUSE_INTERVAL = 100
BATCH_PAUSE_SECONDS = 600


# ============================================================
# Load Survey Locations
# ============================================================

print("Loading survey locations...")

locations = pd.read_csv(INPUT_CSV)

print(f"Loaded {len(locations)} locations.")


# ============================================================
# Landsat Composite Construction
# ============================================================

def mask_landsat8_sr(image: ee.Image, bands: list[str]) -> ee.Image:
    """
    Mask clouds and cloud shadows using the QA_PIXEL band.

    Parameters
    ----------
    image : ee.Image
        Landsat-8 Collection 2 Level-2 image
    bands : list[str]
        Surface reflectance bands to retain

    Returns
    -------
    ee.Image
        Cloud-masked image
    """

    qa_pixel = image.select("QA_PIXEL")
    cloud_shadow = qa_pixel.bitwiseAnd(1 << 4).eq(0)
    clouds = qa_pixel.bitwiseAnd(1 << 3).eq(0)
    mask = cloud_shadow.And(clouds)

    return image.updateMask(mask).select(bands)


def build_landsat_composite(
    start_date: str = START_DATE,
    end_date: str = END_DATE,
    band_selection: str = BAND_SELECTION,
) -> ee.Image:
    """
    Build cloud-masked Landsat-8 median composite.

    Parameters
    ----------
    start_date : str
        Start date (YYYY-MM-DD)
    end_date : str
        End date (YYYY-MM-DD)
    band_selection : str
        Band preset ("RGB" or "IR")

    Returns
    -------
    ee.Image
        Composite image
    """

    if band_selection not in BAND_PRESETS:
        raise ValueError(f"Unsupported band selection: {band_selection}")

    bands = BAND_PRESETS[band_selection]

    print(f"Building Landsat composite ({start_date} to {end_date})...")

    collection = (
        ee.ImageCollection("LANDSAT/LC08/C02/T1_L2")
        .filterDate(start_date, end_date)
        .select(bands + ["QA_PIXEL"])
        .map(lambda img: mask_landsat8_sr(img, bands))
    )

    # Median composite reduces residual cloud artefacts
    composite = collection.median()

    return composite


# ============================================================
# Geometry Construction
# ============================================================

def create_patch_geometry(
    lon: float,
    lat: float,
    resolution: float,
) -> ee.Geometry.Rectangle:
    """
    Create rectangular geometry around a location.

    Parameters
    ----------
    lon : float
        Longitude
    lat : float
        Latitude
    resolution : float
        Half-width of patch in degrees

    Returns
    -------
    ee.Geometry.Rectangle
    """

    return ee.Geometry.Rectangle([
        lon - resolution,
        lat - resolution,
        lon + resolution,
        lat + resolution,
    ])


# ============================================================
# Filename Construction
# ============================================================

def create_filename(
    index: int,
    lon: float,
    lat: float,
    country: str,
    cell_name: str,
    start_date: str = START_DATE,
    end_date: str = END_DATE,
) -> str:
    """
    Create reproducible filename for exports.

    Parameters
    ----------
    index : int
        Row index
    lon : float
        Longitude
    lat : float
        Latitude
    country : str
        Country label
    cell_name : str
        Grid cell identifier
    start_date : str
        Start date (YYYY-MM-DD)
    end_date : str
        End date (YYYY-MM-DD)

    Returns
    -------
    str
        Export filename prefix
    """

    start_year = start_date[:4]
    end_year = end_date[:4]
    date_tag = start_year if start_year == end_year else f"{start_year}-{end_year}"

    lon_str = str(lon).replace(".", "dd")
    lat_str = str(lat).replace(".", "dd")
    country_str = str(country).replace(".", "dd")
    cell_str = str(cell_name).replace(".", "dd")
    res_str = str(PATCH_RESOLUTION)[2:5]

    return (
        f"{date_tag}_{index}-IMAGE_{BAND_SELECTION}_"
        f"{res_str}_{IMAGE_DIMS}_"
        f"{lon_str}_{lat_str}_{country_str}_{cell_str}"
    )


# ============================================================
# Image Export Function
# ============================================================

def export_images_to_drive(
    dataframe: pd.DataFrame,
    start_index: int = 0,
    end_index: int | None = None,
) -> None:
    """
    Export Landsat image patches to Google Drive.

    Parameters
    ----------
    dataframe : pandas.DataFrame
        Survey locations
    start_index : int
        Start index
    end_index : int or None
        End index
    """

    if end_index is None:
        end_index = len(dataframe)

    composite = build_landsat_composite(
        start_date=START_DATE,
        end_date=END_DATE,
        band_selection=BAND_SELECTION,
    )

    print(f"Starting exports from {start_index} to {end_index}")

    for i in range(start_index, end_index):

        # ----------------------------------------------------
        # Extract coordinates
        # ----------------------------------------------------

        lon = dataframe["lon"].iloc[i]
        lat = dataframe["lat"].iloc[i]
        country = str(dataframe["country"].iloc[i])
        cell_name = str(dataframe["cellname"].iloc[i])

        # ----------------------------------------------------
        # Create geometry
        # ----------------------------------------------------

        geometry = create_patch_geometry(
            lon,
            lat,
            PATCH_RESOLUTION,
        )

        # ----------------------------------------------------
        # Construct filename
        # ----------------------------------------------------

        filename = create_filename(
            i,
            lon,
            lat,
            country,
            cell_name,
        )

        print(f"Submitting export: {filename}")

        # ----------------------------------------------------
        # Export image to Google Drive
        # ----------------------------------------------------

        task = ee.batch.Export.image.toDrive(
            image=composite,
            description=f"landsat_export_{i}",
            folder=DRIVE_FOLDER,
            fileNamePrefix=filename,
            region=geometry,
            dimensions=IMAGE_DIMS,
            maxPixels=1e13,
        )

        task.start()

        # ----------------------------------------------------
        # Avoid Earth Engine rate limits
        # ----------------------------------------------------

        time.sleep(EXPORT_DELAY_SECONDS)

        if (i + 1) % BATCH_PAUSE_INTERVAL == 0:

            print(
                "Pausing temporarily to avoid "
                "Earth Engine task throttling..."
            )

            time.sleep(BATCH_PAUSE_SECONDS)


# ============================================================
# Main Execution
# ============================================================

if __name__ == "__main__":

    export_images_to_drive(
        dataframe=locations,
        start_index=0,
        end_index=len(locations),
    )

    print("All export tasks submitted.")
