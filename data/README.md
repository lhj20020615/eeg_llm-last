# Data Directory

This directory contains the two input files for the main experiment:

```text
train_region200_subject.xlsx
VAL_region200_subject.xlsx
```

The two tables contain 4065 rows in total (3243 + 822). Each row is one valid EEG observation for one subject and one sentence. `Score=1/2/3` corresponds to LNM/MNM/HNM; class-A anomalous/literal fillers are excluded from three-way classification. Each table contains 200 ERP feature columns, and the main experiment uses the 20-dimensional N400 peak feature (4 time bins of 50 ms x 5 scalp regions).

The uploaded code does not hard-code this directory path. Training and summary resolve the data root through the `{{DATA_ROOT}}` placeholder in `config.py` or the `EEG_LLM_DATA_ROOT` environment variable, then read `train_region200_subject.xlsx` and `VAL_region200_subject.xlsx`. To run, either replace `{{DATA_ROOT}}` with the real path to this directory or set:

```bash
export EEG_LLM_DATA_ROOT=/path/to/your/data
```
