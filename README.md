# Kaggle Team 1

## Initialization
Run
```sh
uv sync
uv run pre-commit install
```
to install all necessary packages.

## Machine-learning pipeline (no neural networks)
Leave one participant out: three feature classes, one linear classifier per class, scores added.
```sh
uv run python main.py data.path="<path to>/Training set"
```
The run takes about a minute, reads only the `Training set` folder and prints the accuracy per participant.

Settings are in `config/config.yaml`, `config/feature_extraction/feature_extraction.yaml` and
`config/model/family_fusion.yaml`. Examples:
```sh
uv run python main.py "feature_extraction.use=[slow_potential]"
uv run python main.py "channels=[1,2,3]"
uv run python main.py cleaning.ica=true
```

How it works: [models/ml/README.md](models/ml/README.md).
