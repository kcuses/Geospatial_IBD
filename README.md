# Geospatial IBD Modelling Pipeline (Telangana)

Codebase for downloading multi-year Landsat-8 satellite imagery, learning a satellite-derived Deep Learning Urbanicity Index (DLUI) via SimSiam self-supervised pretraining, and modelling village-level inflammatory bowel disease (IBD) burden and scenario-based projections (2023–2033) in Telangana, India.

## Repository Structure

```text
.
├── satellite/
│   └── download_satellite_images.py          # Google Earth Engine Landsat-8 patch export script
├── helper/
│   └── helper_functions.ipynb                # GeoTIFF-to-PNG, prefix renaming, filename parsing, table merging
├── pretraining/
│   ├── simsiam_pipeline.py                   # SimSiam contrastive pretraining & CNN feature extraction
│   └── plot_tel_urbanicity_maps.ipynb        # DLUI calculation (K-means + PCA), spatial maps & UMAP
├── modelling/
│   ├── villages.ipynb                        # Village-level IBD prevalence by DLUI quintile & 10-year shift
│   └── projections_dynamic_scenarios.ipynb   # Poisson GLM & Monte Carlo scenario projections (2023–2033)
├── requirements.txt
└── .gitignore
```

## Pipeline Workflow

All scripts and notebooks expect to be run from the **repository root** using relative paths (`data/`, `weights/`, and `outputs/`).

1. **Download Satellite Imagery** (`satellite/download_satellite_images.py`):
   - Authenticate once with `earthengine authenticate`.
   - Set `INPUT_CSV`, `DRIVE_FOLDER`, `START_DATE`, and `END_DATE`, then run `python satellite/download_satellite_images.py`.
2. **Preprocess Imagery and Metadata** (`helper/helper_functions.ipynb`):
   - Convert exported GeoTIFFs to normalised RGB PNG patches, fix filename prefixes if needed, parse coordinates/year from filenames, and combine multi-year urbanicity tables.
3. **Self-Supervised Pretraining, Feature Extraction & DLUI Mapping** (`pretraining/`):
   - Run `python pretraining/simsiam_pipeline.py` to train the SimSiam encoder and extract 1024-dimensional CNN embeddings per image.
   - Run `pretraining/plot_tel_urbanicity_maps.ipynb` to compute the DLUI, fill enclosed spatial holes, and plot the 2013–2023 maps and UMAP projection.
4. **Epidemiological Modelling & Scenario Projections** (`modelling/`):
   - Run `modelling/villages.ipynb` for observed village-level prevalence analyses across DLUI quintiles and 10-year urbanisation shifts.
   - Run `modelling/projections_dynamic_scenarios.ipynb` to fit the baseline Poisson GLM and simulate 2023–2033 urbanisation, migration, and IBD burden scenarios.

## Setup

```bash
pip install -r requirements.txt
```
