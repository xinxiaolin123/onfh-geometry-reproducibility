# Femoral neck fixation and osteonecrosis — clinical modelling code

This repository contains the clinical modelling and frozen-score reproduction scripts for the manuscript “Structured reporting of postoperative screw geometry for osteonecrosis assessment after femoral neck fracture fixation”.

## Run locally

Install Python dependencies with `python -m pip install -r requirements.txt`.

```text
python analysis_scripts/reproduce_clinical.py <authorised_master_workbook> <frozen_partition_csv> <frozen_scores_directory> <archived_OOB_draws_csv> <results_directory>
python analysis_scripts/adult_and_geometry.py <authorised_master_workbook> <frozen_partition_csv> <archived_clinical_OOF_csv> <results_directory>
```

These scripts require authorised local inputs to reproduce the published analyses. Patient data, radiographs, patient-level predictions, model weights and reader records are not distributed.
