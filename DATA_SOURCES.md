# Data Sources

Large raw and derived data files are not included in this GitHub repository. The analysis scripts expect the files below to be placed in this folder using the paths shown.

## TLC HVFHV Trip Records

Source: NYC Taxi & Limousine Commission trip record data.

Download page:

- https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page

Direct parquet URL pattern:

```text
https://d37ci6vzurychx.cloudfront.net/trip-data/fhvhv_tripdata_YYYY-MM.parquet
```

Required files:

```text
fhvhv_tripdata_2024-01.parquet
fhvhv_tripdata_2024-12.parquet
fhvhv_tripdata_2025-01.parquet
fhvhv_tripdata_2025-02.parquet
fhvhv_tripdata_2025-03.parquet
fhvhv_tripdata_2025-04.parquet
fhvhv_tripdata_2026-01.parquet
```

## MTA CBD Taxi/FHV Aggregate Data

These are the MTA aggregate CBD taxi/FHV speed and trip datasets used as external validation.

Expected local files:

```text
mta_cbd_taxi_fhv_speeds.csv
mta_cbd_taxi_fhv_trips.csv
```

Source page:

- https://new.mta.info/project/CBDTP

## MTA Subway Ridership

Station-day and monthly subway ridership inputs are stored under `transit_inputs/`.

Expected local files:

```text
transit_inputs/mta_subway_hourly_ridership_limited.csv
transit_inputs/mta_subway_monthly_ridership_panel.csv
transit_inputs/nyct_subway_gtfs/stops.txt
```

API/source URLs used by the pipeline:

```text
https://data.ny.gov/resource/wujg-7c2s.json
https://data.ny.gov/resource/5wq4-mkjj.json
https://web.mta.info/developers/data/nyct/subway/google_transit.zip
```

## External Controls

Expected local files:

```text
external_controls/nyc_air_quality_open_meteo_2024_2026.json
external_controls/fred_gasoline_ny_regular_APUS12A74714.csv
```

Sources:

- Open-Meteo Air Quality API: https://open-meteo.com/en/docs/air-quality-api
- FRED/BLS gasoline price series APUS12A74714: https://fred.stlouisfed.org/series/APUS12A74714

## Optional DOT Speed Data

Expected local file:

```text
DotTraffic Speed.csv
```

This file is optional in the pipeline and is used only for a supplementary speed validation chart.

## Generated Outputs

The following folders are generated locally by the scripts and are intentionally not tracked:

```text
project_outputs_four_month/
outputs/
monthly_samples/
```

