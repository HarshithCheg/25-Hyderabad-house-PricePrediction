# Hyderabad Apartment Price Prediction

**CSVikings — Team 25 | CS5113 Essentials of Data Science**

We predict Hyderabad apartment asking prices using property details, locality and neighbourhood development measurements. The main model is Gradient Boosting trained on log price. We test whether Urban Development Index (UDI) and Urban Growth Index (UGI) improve predictions beyond property features and locality names.

- [GitHub repository](https://github.com/HarshithCheg/25-Hyderabad-house-PricePrediction)
- [Demonstration video folder](https://drive.google.com/drive/folders/1zreqfqpJ9pQNRGwSJcodHZH-cv_E8SIK?usp=sharing)
- [Demonstration Video Youtube](https://youtu.be/HC49ge2qwTw)
- [Final report](documents/Final_Report.pdf)

## Team

| Roll number | Name | Assigned area |
|---|---|---|
| SE24UARI007 | Harshith Chegondi | Geocoding, GHSL data and UDI/UGI |
| SE24UARI069 | Koushik Vakadani | Models, validation and ablations |
| SE24UARI088 | Petla Rohit Kumar | Dataset, preprocessing and EDA |
| SE24UARI185 | Pati Gowri Karthikeya | Statistics, explanations and results |

The planned share is 25% per member, with final review and presentation preparation shared.

## Dataset

We use the Hyderabad file from [Anshul Raj Verma's 99acres collection](https://www.kaggle.com/datasets/arvanshul/gurgaon-real-estate-99acres-com), version 2. The collector provides [the collection code](https://github.com/arv-anshul/99acres-scrape). We use this published snapshot rather than scrape live listings.

The source has 9,487 records and 55 columns. We retain 3,232 individual apartment sale listings after filtering and deduplication. Dates range from 17 May 2022 to 26 August 2023. Geographic matching supports 1,857 listings in 62 localities, or 57.46% of the cleaned data.

| File | Contents |
|---|---|
| `data/Hyderabad_99acres_Raw.csv` | Unchanged Hyderabad source records |
| `data/Hyderabad_99acres_Clean.csv` | Cleaned apartment listings and decoded features |
| `data/Hyderabad_Enriched.csv` | Consolidated dataset: 3,232 rows and 60 columns |
| `data/Locality_Coordinates.csv` | Locality matches, coordinates and source evidence |
| `data/Urban_Development.csv` | Built-up and population measurements by locality |
| `data/Data_Dictionary.csv` | Column meanings and units |

Prices are in INR lakh (1 lakh = 100,000 INR). These are asking prices, not verified sale transactions. Exact age and physical condition are unavailable; bathroom counts are only partly observed. The source AGE field is a category code, not age in years. Area is parsed from text explicitly labelled sq.ft. because the MIN_AREA_SQFT field is misleading.

The clean and enriched files are modified datasets produced through filtering, unit conversion, category decoding, text extraction and geographic joins. Source attribution, licences and references are in [Sources.txt](references/Sources.txt).

## How to run

Tested with Python 3.14.10. From the project folder:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows, activate the environment with `.venv\Scripts\activate`.

Open the notebooks in VS Code or Jupyter and select the environment's Python kernel:

1. **`notebooks/01_Data_Collection.ipynb`** cleans the raw source, matches localities and extracts geographic measurements. Run its cells from top to bottom. Missing GHSL archives are downloaded when `ALLOW_DOWNLOADS=True` in the first code cell. They total about 257 MiB and are checked against recorded hashes.
2. **`notebooks/02_Statistical_Analysis_and_ML.ipynb`** runs EDA, statistics, models, validation, ablations and explanations. It can run directly using the included enriched CSV. It includes a prediction example for a held-out apartment.

The geographic rerun uses the supplied GeoNames snapshot and cached geocoding responses. Large GHSL archives are excluded from Git; download URLs and hashes are retained. Required libraries are NumPy, Pandas, SciPy, Scikit-learn, Statsmodels, Matplotlib, Seaborn, Rasterio, PyProj, Shapely, Requests, SHAP and ipykernel. Versions are listed in [requirements.txt](requirements.txt).

## Method

Each supported locality centre has a 1-km circle. We combine GHSL 100-m built-up surface and population cells, weighting boundary cells by their overlap with the circle. Built-up surface becomes a percentage of circle area, and population becomes people/km².

- UDI = 50 × [M(2020 built-up percentage) + M(2020 population density)].
- UGI = 50 × [M(2015–2020 built-up percentage-point change) + M(2015–2020 population-density change)].

M is min-max scaling fitted on unique training localities in each fold. The descriptive full-sample index columns in the CSV are excluded from prediction. UDI measures intensity and UGI measures change; neither is a living-quality score.

The model fits natural-log price and converts predictions back to lakh. Missing-value handling and categorical encoding are fitted on training data. IDs, descriptions and price-per-square-foot values are excluded from predictors.

Strategy A uses grouped property profiles, with 1,484 development listings and 373 held-out listings. Strategy B uses five locality-exclusive outer folds to evaluate predictions for unseen locality labels. Mean, linear, tree and Random Forest models provide comparisons.

## Results

Holdout metrics are calculated on original prices after inverse transformation. MAE and RMSE are in INR lakh.

| Model | MAE | RMSE | R² | MAPE |
|---|---:|---:|---:|---:|
| Mean-price baseline | 78.33 | 138.44 | 0.000 | 66.37% |
| Gradient Boosting + locality (E3) | 23.90 | 80.02 | 0.666 | 12.97% |
| Gradient Boosting + locality + UDI/UGI (E8) | 22.96 | 75.31 | 0.704 | 12.59% |

![Holdout predictions and errors](results/figures/Prediction_and_Residuals.png)

Adding UDI/UGI reduces holdout MAE by about 0.94 lakh. Across development folds, the improvement is smaller: E3/E8 MAE is 28.42/28.11 lakh, with uncertainty that includes no improvement. Unseen-locality MAE is higher at 36.39/36.17 lakh. The fixed Random Forest E8 reference has slightly lower A-fold MAE (27.28 lakh) than Gradient Boosting (28.11 lakh).

The indices' extra benefit is small and uncertain. R² is not classification accuracy, and F1 is not used for this regression task.

The results are organised as follows:

```text
results/
  metrics/       main submission tables and holdout predictions
  figures/       EDA, model comparison and explanation plots
  supporting/    detailed folds, splits, tuning, audits and SHAP records
```

Recommended main result files for the submission:

| File in `results/metrics/` | Purpose |
|---|---|
| [Heldout_Test_Metrics.csv](results/metrics/Heldout_Test_Metrics.csv) | Final holdout MAE, RMSE, R² and percentage errors |
| [Model_Comparison.csv](results/metrics/Model_Comparison.csv) | Baseline, model and feature comparisons across folds |
| [Statistical_Results.csv](results/metrics/Statistical_Results.csv) | Correlations and adjusted regression evidence for H1/H2 |
| [Paired_Comparisons.csv](results/metrics/Paired_Comparisons.csv) | Paired feature-comparison evidence for H3/H4 |
| [Ablation_Results.csv](results/metrics/Ablation_Results.csv) | Effect of adding or removing feature groups |
| [Error_Analysis.csv](results/metrics/Error_Analysis.csv) | Errors by price and development-index segments |
| [Heldout_Predictions.csv](results/metrics/Heldout_Predictions.csv) | Row-level asking prices, predictions and errors |

Keep `results/figures/` with these tables. The files under `supporting/` provide extra detail for checking folds, source quality, tuning and explanations; they are optional for a minimal upload. All result files are generated outputs, rather than notebook inputs. Future notebook runs recreate the same folder layout.

## Limitations

Source prices are not independently verified, and expensive listings have large absolute errors. Geographic matching covers a selected subset. Locality centres and overlapping circles approximate neighbourhoods. Posting dates do not provide repeated price observations, and SHAP/regression results do not establish causal effects.

## Files

- `notebooks/` — preprocessing, geographic features, EDA and model code.
- `data/` — datasets, geographic caches and data dictionary.
- `results/` — main tables in `metrics/`, plots in `figures/`, and additional evidence in `supporting/`.
- `documents/` — final report, proposal and viva notes.
- `references/` — published papers, source records and licence details; category tables are grouped in `codebooks/`.

## References and AI assistance

The [primary research paper PDF](references/papers/An_et_al_2025_Housing_Price_Appraisal.pdf) and [supporting spatial-validation paper](references/papers/Deppner_Cajias_2022_Spatial_Validation.pdf) are included under `references/papers/`.

Notebook 01 needs `references/Replacement_Dataset_Provenance.json` and `references/Geodata_Downloads.json`. The files under `references/codebooks/` are supporting documentation. Keep [Sources.txt](references/Sources.txt), which contains source attribution and data-licence notices, with the submission.

The main paper is [An et al. (2025)](https://doi.org/10.1186/s40854-025-00874-w). Locality-aware validation is motivated by [Deppner and Cajias](https://doi.org/10.1007/s11146-022-09915-y). Geographic data come from [GHSL](https://human-settlement.emergency.copernicus.eu/), [GeoNames](https://www.geonames.org/) and [OpenStreetMap](https://www.openstreetmap.org/copyright). Full references and data-licence notices are in [Sources.txt](references/Sources.txt).

AI assistance (OpenAI Codex/ChatGPT) was used for code development and for understanding topics beyond the course, including PCA, which had not been introduced in the course. PCA was studied conceptually and was not implemented. AI also assisted with understanding and implementing gradient boosting.
