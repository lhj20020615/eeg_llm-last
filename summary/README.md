# Aggregation + Contribution Summary Program

Standalone CPU summary program. It only reads existing `best_result.json` files and does not train models.

## Run

```bash
python summary/main.py
```

By default, it reads the output directory shared with the training package:

```text
{{OUTPUT_ROOT}}
```

You can specify another result directory with `--run-root`. To match training, use the same `{{OUTPUT_ROOT}}` (or the same `EEG_LLM_OUTPUT_ROOT` environment variable).

## Placeholder Consistency

`summary/config.py` and `training/config.py` are identical and define the same placeholders:

```text
{{DATA_ROOT}}
{{MODEL_ROOT}}
{{OUTPUT_ROOT}}
{{CACHE_ROOT}}
{{LR_PROBE_OUTPUT_ROOT}}
{{DERIVED_DATA_ROOT}}
```

Training writes `{{OUTPUT_ROOT}}/training/<stage>/best_result.json`, and the summary package reads `{{OUTPUT_ROOT}}`. When deploying, replace the placeholders in both packages or set the same environment variables for both packages (especially `EEG_LLM_OUTPUT_ROOT` and `EEG_LLM_DATA_ROOT`).

## Input Format

Only six-part stage directories are read:

```text
model__mode__condition__feature__seed__fold
```

Rows are deduplicated by `model + mode + condition + feature + seed + fold` to prevent old directories from being counted twice.

## Outputs

Outputs are written to `summary/` and `anova/` under the result directory, including `FINAL_REPORT.txt`, paired-significance tables, ablation tables, `novelty_wide_summary.xlsx`, `summary_results.xlsx`, and `FINAL_SUMMARY.txt`.
