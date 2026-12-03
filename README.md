# Emotion-Bridge

Emotion-Bridge is organized into separate areas for data, preprocessing,
training, evaluation, model definitions, and real-time inference.

## Project layout

- `main.py` — project entrypoint
- `data/` — training, test, and validation datasets
- `models/` — model definitions and generated model artifacts
- `preprocessing/` — data preprocessing
- `training/` — training scripts
- `evaluation/` — evaluation scripts and results
- `realtime/` — webcam inference

The source files are scaffolds. Add dependencies to `requirements.txt` as
the implementation requires them. Training should generate
`models/trained_model.h5`; a placeholder file is intentionally not included
because it would not be a usable model.

The FER2013 image archive has been extracted into `data/train/` and
`data/test/`. The archive did not include a validation split, so
`data/validation/` remains empty.