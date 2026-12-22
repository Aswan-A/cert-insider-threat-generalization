# What Do CERT Insider-Threat Detectors Learn?

Code and result files for the paper "What Do CERT Insider-Threat Detectors Learn?
Generalization Across Time, Users and Attack Scenarios".

## Data
CERT r4.2 and r5.2 are not included. Download them and the answer key from
https://doi.org/10.1184/R1/12841247.v1 and set the paths as in `configs/datasets/`.

## Layout
- `src/`: preparation, splits, models and the analyses
- `configs/`: dataset, model and run configurations
- `reports/`: saved metrics behind the tables (`reports/transformer/` for the Transformer)
- `tests/`: tests

## Notes
Frozen split indices and saved predictions are not included. `src/make_splits.py`
generates splits; they have not been checked against those used for the paper.
This copy was reduced from the working repository and has not been re-run end to end.
`src/transformer_baseline.py` is a trimmed extract of the script that produced the Transformer results.
