# 1. Class Objects to Store Patient Information

A patient record class with validation and an insurance cost estimate. The cost uses Codecademy's illustrative formula (not a real pricing model), held in one coefficient table that drives both the single-patient method and a vectorised version for whole tables.

| | |
|---|---|
| **Topic** | Python classes (OOP) |
| **Files** | [patient.py](patient.py) |
| **Libraries** | Python standard library (dataclasses), pandas |
| **Data** | None |
| **Changes from the course version** | Updates re-validate and roll back if invalid; one coefficient table for both code paths; WHO BMI bands. |

## Run it

From the top folder of the repo:

```bash
python -m projects.p01_patient_records.patient
```

[Back to all projects](../../README.md)
