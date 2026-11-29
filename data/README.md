# Data

The raw data are not part of this repository. They are published by Scania CV AB through the Swedish National Data
Service under the Creative Commons Attribution 4.0 licence:

> Lindgren, T., Steinert, O., Andersson Reyna, O., Kharazian, Z., & Magnússon, S. (2025). *SCANIA Component X
> Dataset: A Real-World Multivariate Time Series Dataset for Predictive Maintenance* (Version 3). Scania CV AB.
> https://doi.org/10.5878/bnh5-ka77

Version 3 (2025-04-09) differs from Version 2 (https://doi.org/10.5878/jvb5-d390, the version cited in the data
descriptor) only in its documentation; the data files are the same. The data descriptor is Kharazian, Z. et al.
(2025), *Scientific Data* 12, 493, https://doi.org/10.1038/s41597-025-04802-6.

## Download

```bash
python scripts/download_data.py --parquet
```

This writes the nine CSV files (about 1.5 GiB) to `data/` and a Parquet copy with compact dtypes to `data_parquet/`.
The notebooks read the Parquet copy when it exists and fall back to the CSV files otherwise. Alternatively, download
the archive from the dataset page and place the CSV files in `data/`.

| File | Content |
|---|---|
| `{train,validation,test}_operational_readouts.csv` | one row per readout: `vehicle_id`, `time_step`, 8 counters, 6 histograms (105 columns) |
| `{train,validation,test}_specifications.csv` | eight categorical specifications `Spec_0`–`Spec_7` per vehicle |
| `train_tte.csv` | `length_of_study_time_step` and `in_study_repair` per training vehicle |
| `{validation,test}_labels.csv` | class 0–4 of the last readout of each vehicle |

## Intermediate files

Notebooks 00 and 02a write intermediate tables (labels, folds, features, selected features) to `processed/`. The
location of the Parquet copy and of the intermediate files can be changed with the environment variables
`COMPONENTX_PARQUET` and `COMPONENTX_PROCESSED`.
