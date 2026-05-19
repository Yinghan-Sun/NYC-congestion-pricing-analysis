# NYC Congestion Pricing Analysis Replication Notes

This folder contains the scripts and local data used to produce the analysis tables and figures for the final report and presentation.

Run order:

```bash
python3 nyc_congestion_four_month_pipeline.py
python3 external_controls_extension.py
python3 behavioral_external_conditions.py
```

Optional standalone transit proxy script:

```bash
python3 transit_ridehail_analysis.py
```

Key local inputs:

- `fhvhv_tripdata_2024-01.parquet`
- `fhvhv_tripdata_2024-12.parquet`
- `fhvhv_tripdata_2025-01.parquet`
- `fhvhv_tripdata_2025-02.parquet`
- `fhvhv_tripdata_2025-03.parquet`
- `fhvhv_tripdata_2025-04.parquet`
- `fhvhv_tripdata_2026-01.parquet`
- `mta_cbd_taxi_fhv_speeds.csv`
- `mta_cbd_taxi_fhv_trips.csv`
- `transit_inputs/`
- `external_controls/`

Main outputs are written inside this folder:

- `project_outputs_four_month/`
- `outputs/tables/`
- `outputs/transit_ridehail/`

