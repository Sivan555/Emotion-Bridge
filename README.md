# Emotion-Bridge

Emotion-Bridge is a facial emotion recognition (FER) project using the FER2013-style directory dataset. It contains two image-classification approaches:

1. **Baseline CNN** — a convolutional neural network trained from scratch on 48 × 48 grayscale facial images.
2. **MobileNetV2** — an ImageNet-pretrained convolutional network adapted to seven emotion classes using 224 × 224 RGB images.

The project includes dataset preparation, model training, validation-based experiments, metric tables, learning curves, test-set evaluation, qualitative prediction examples, and real-time webcam inference.

> **Important research practice:** Use the training split to fit models, the validation split to select configurations and compare experiments, and the test split only for final evaluation. Do not repeatedly tune models against test-set results.

---

## Table of contents

<details>
<summary>Click to expand the contents</summary>

**Project overview**
- [Project structure](#project-structure)
- [Emotion classes and dataset layout](#emotion-classes-and-dataset-layout)

**Getting started**
- [First-time setup on Windows](#first-time-setup-on-windows)
- [Verify the dataset and preprocessing](#verify-the-dataset-and-preprocessing)

**Training and experiments**
- [Train the models](#train-the-models)
- [Run the experiment studies](#run-the-experiment-studies)
- [View results and plots](#view-results-and-plots)

**Evaluation and application**
- [Final test-set evaluation](#final-test-set-evaluation)
- [Qualitative prediction and failure analysis](#qualitative-prediction-and-failure-analysis)
- [Run webcam inference](#run-webcam-inference)

**Reference**
- [Code reference](#code-reference)
- [Generated files](#generated-files)
- [Troubleshooting](#troubleshooting)
- [Research notes and limitations](#research-notes-and-limitations)

</details>

---

## Project structure

The main source files are organized by responsibility:

```text
Emotion-Bridge/
│
├── data/
│   ├── train/
│   │   ├── angry/
│   │   ├── disgust/
│   │   ├── fear/
│   │   ├── happy/
│   │   ├── neutral/
│   │   ├── sad/
│   │   └── surprise/
│   ├── val/
│   │   └── [same seven class folders]
│   └── test/
│       └── [same seven class folders]
│
├── models/
│   ├── baseline_cnn.py
│   └── mobilenet_model.py
│
├── preprocessing/
│   ├── preprocess.py
│   ├── countDatasets.py
│   ├── splitValidation.py
│   └── test_preprocess.py
│
├── training/
│   ├── train_cnn.py
│   └── train_mobilenet.py
│
├── evaluation/
│   ├── metrics.py
│   ├── evaluate.py
│   ├── confusion_matrix.py
│   ├── plot_history.py
│   └── visualize_predictions.py
│
├── experiments/
│   ├── runner.py
│   ├── run_model_comparison.py
│   ├── run_ablation.py
│   ├── run_sensitivity.py
│   └── compare_results.py
│
├── realtime/
│   └── webcam_emotion.py
│
├── view_results.py
├── main.py
├── README.md
└── .gitignore
```

Some files shown in this tree are generated only after running training or experiments (for example, `.keras` models, JSON histories, CSV result tables, and PNG plots). They should not normally be committed to Git.

---

## Emotion classes and dataset layout

The model predicts these seven classes:

| Label | Emotion |
|---:|---|
| 0 | angry |
| 1 | disgust |
| 2 | fear |
| 3 | happy |
| 4 | neutral |
| 5 | sad |
| 6 | surprise |

The preprocessing code expects the exact split folder names `train`, `val`, and `test`. Each split must contain one subfolder per emotion class:

```text
data/
├── train/
│   ├── angry/
│   ├── disgust/
│   └── ...
├── val/
│   ├── angry/
│   ├── disgust/
│   └── ...
└── test/
    ├── angry/
    ├── disgust/
    └── ...
```

The directory names matter because `image_dataset_from_directory()` uses the subfolder names as class labels. Keep the same seven class folders in every split and ensure they map to the same class order.

The project preprocessing configuration currently uses:

| Setting | Baseline CNN | MobileNetV2 |
|---|---|---|
| Image size | 48 × 48 | 224 × 224 |
| Color | Grayscale | RGB |
| Batch size | 32 | 32 |
| Pixel preprocessing | Scale to [0, 1] | MobileNetV2 `preprocess_input` |
| Training shuffle | Enabled | Enabled |
| Validation/test shuffle | Disabled | Disabled |

### If you need to create a validation split

`preprocessing/splitValidation.py` moves 20% of the images in each class from `data/train/` into `data/val/`, using random seed 42.

**Warning:** This script moves files; it does not copy them. Run it only once when creating a validation split. 

```powershell
python -m preprocessing.splitValidation
```

If your dataset already contains `train`, `val`, and `test`, skip this step.

---

## First-time setup on Windows

The instructions below use PowerShell and Python 3.12, which is the Python version used for the project's Windows environment. Run commands from the project root—the folder containing `README.md`.

### 1. Install Python

Install Python 3.12 if it is not already installed. Verify it in PowerShell:

```powershell
py -3.12 --version
```

### 2. Create a virtual environment

```powershell
py -3.12 -m venv .venv
```

Activate it:

```powershell
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation because of the execution policy, you can avoid activation and call the virtual environment's Python executable directly:

```powershell
.\.venv\Scripts\python.exe --version
```

If you choose this alternative, use `.\.venv\Scripts\python.exe` in place of `python` in the commands below.

### 3. Upgrade pip and install dependencies

```powershell
python -m pip install --upgrade pip
python -m pip install tensorflow opencv-python matplotlib scikit-learn pandas
```

These packages provide:

| Package | Purpose |
|---|---|
| `tensorflow` | Dataset pipelines, CNN and MobileNetV2 models, training, and inference |
| `opencv-python` | Webcam capture, face detection, and display |
| `matplotlib` | Learning curves, confusion matrices, and prediction contact sheets |
| `scikit-learn` | Accuracy, precision, recall, F1, classification reports, and confusion matrices |
| `pandas` | Reading and displaying experiment CSV files |
| `numpy` | Numerical operations; installed as a TensorFlow dependency |

If the repository includes a maintained `requirements.txt`, use that file as the dependency source instead. The commands above are the direct package installation for the current scripts described here.

### 4. Check the project folders

Make sure the dataset is present in `data/train`, `data/val`, and `data/test`, with the seven class subfolders in each split.

Do not commit private environment files, your virtual environment, or generated model files.

### 5. Verify imports and dataset loading

```powershell
python -m preprocessing.test_preprocess
```

The script loads one batch from each preprocessing pipeline and prints the image and label tensor shapes. Expected image batch shapes are similar to:

- CNN: `(32, 48, 48, 1)`
- MobileNetV2: `(32, 224, 224, 3)`

The final batch can contain fewer than 32 images.

---

## Verify the dataset and preprocessing

### Inspect the dataset folders

```powershell
python -m data.inspect_data
```

This reports the number of images per class in the `train`, `val`, and `test` folders and gives overall split totals.

### Test preprocessing pipelines

```powershell
python -m preprocessing.test_preprocess
```

This confirms that the CNN and MobileNetV2 input pipelines can load and transform images.

---

## Train the models

Training commands should be run from the project root.

### 1. Train the baseline CNN

```powershell
python -m training.train_cnn --epochs 20
```

The configurable CNN supports:
- Learning-rate selection.
- Convolution kernel-size selection.
- Optional data augmentation.
- Optional dropout.
- Optional third convolutional layer.
- Either Flatten or Global Average Pooling as the classifier head.
- A fixed random seed for reproducibility.

Example variations:

```powershell
python -m training.train_cnn --epochs 20 --learning-rate 0.001
python -m training.train_cnn --epochs 20 --kernel-size 5
python -m training.train_cnn --epochs 20 --no-augmentation
python -m training.train_cnn --epochs 20 --no-dropout
python -m training.train_cnn --epochs 20 --no-third-conv
python -m training.train_cnn --epochs 20 --pooling-head global_average
```

The CNN uses 48 × 48 grayscale images. Training saves a `.keras` model and training history/configuration files in its output directory (by default under `models/`).

### 2. Train MobileNetV2

```powershell
python -m training.train_mobilenet --head-epochs 5 --fine-tune-epochs 10
```

MobileNetV2 training has two stages:

1. **Classifier-head training:** the pretrained MobileNetV2 feature-extraction backbone is frozen while the new seven-class classification head learns.
2. **Fine-tuning:** the selected top layers of the backbone are unfrozen and trained with a smaller learning rate.

Useful options:

```powershell
python -m training.train_mobilenet --head-epochs 5 --fine-tune-epochs 10
python -m training.train_mobilenet --head-epochs 10 --head-only
python -m training.train_mobilenet --head-epochs 5 --fine-tune-epochs 10 --unfreeze-layers 20
python -m training.train_mobilenet --head-epochs 5 --fine-tune-epochs 10 --no-augmentation
```

The first run may download pretrained ImageNet weights. This requires an internet connection. Later runs may use the cached weights.

The current training script's default output file is `models/model.keras`. If you want to use the webcam script's default MobileNet path, copy or rename the trained model to `models/mobilenetv2.keras` after training, or change the webcam model path to match your chosen output file.

### Training time

Training time depends heavily on CPU/GPU hardware, batch throughput, image loading, and epoch count. MobileNetV2 at 224 × 224 is typically much slower than the 48 × 48 CNN. Start with a small smoke test before committing to a long run.

---

## Run the experiment studies

The experiment scripts use a shared runner in `experiments/runner.py`. Each run saves its configuration, training history, model, and validation metrics under its own result folder.

**The experiment studies use the validation split.** They are for model/configuration selection, not final reporting on the held-out test set.

For a quick smoke test, use 2 epochs. For final research comparisons, use a longer, consistent training budget and consider repeating key runs with multiple seeds.

### 1. Model comparison: CNN vs. MobileNetV2

```powershell
python -m experiments.run_model_comparison --epochs 10 --seed 42
```

This trains:
- `baseline_cnn`
- `mobilenetv2`

The MobileNetV2 epoch budget is divided between the classifier-head stage and fine-tuning stage. Its higher input resolution means it may take substantially longer than the baseline CNN.

Output run folders:

```text
results/
└── algorithm_comparison/
    ├── baseline_cnn/
    └── mobilenetv2/
```

### 2. Ablation study

```powershell
python -m experiments.run_ablation --epochs 8 --seed 42
```

The ablation script starts with one baseline CNN configuration and changes one component at a time:

| Experiment | Change from full model |
|---|---|
| `full_model` | Baseline configuration |
| `without_augmentation` | Turns off data augmentation |
| `without_dropout` | Turns off dropout |
| `without_third_conv` | Removes the third convolutional layer |
| `global_average_pooling` | Replaces Flatten with Global Average Pooling |

The combined table is saved to:

```text
results/ablation/ablation_results.csv
```

Individual experiment folders contain files such as `model.keras`, `history.json`, `metrics.json`, and `config.json`.

### 3. Hyperparameter sensitivity study

```powershell
python -m experiments.run_sensitivity --epochs 8 --seed 42
```

This is a one-factor-at-a-time study. It compares the baseline against:
- Learning rate `0.0001`
- Learning rate `0.0003`
- Learning rate `0.003`
- Kernel size `5`

All other baseline settings are kept constant for each variation.

The combined table is saved to:

```text
results/sensitivity/sensitivity_results.csv
```

**Patch size is not included:** the current CNN and MobileNetV2 architectures do not use image patches as a tunable model parameter. Patch-size experiments would require adding a patch-based architecture such as a Vision Transformer.

### 4. Build a model-comparison CSV

After running the model comparison, create a comparison table from only those two model runs:

```powershell
python -m experiments.compare_results --results-dir results/algorithm_comparison --output results/comparison_table.csv
```

The `--results-dir` argument is important. If you omit it, the collector's default is the entire `results/` directory and it recursively finds metrics from ablation and sensitivity runs too. Restricting it to `results/algorithm_comparison` keeps this CSV focused on the two algorithms.

The comparison table includes parameter count and classification metrics.

---

## View results and plots

### 1. Display all three studies separately

From the project root:

```powershell
python view_results.py
```

The results viewer reads:

| Study | CSV file |
|---|---|
| Model comparison | `results/comparison_table.csv` |
| Ablation | `results/ablation/ablation_results.csv` |
| Sensitivity | `results/sensitivity/sensitivity_results.csv` |

It prints the columns, full tables, best accuracy, best macro F1, and rankings within each study. The model-comparison section filters to `baseline_cnn` and `mobilenetv2`.

If a CSV is missing, run the corresponding experiment or result-collection command first.

### 2. Generate convergence curves

```powershell
python -m evaluation.plot_history
```

The plotter searches `results/` recursively for `history.json` files and creates:
- `accuracy_curve.png` — training and validation accuracy by epoch.
- `loss_curve.png` — training and validation loss by epoch.

The MobileNetV2 experiment runner stores separate `head` and `fine_tune` histories in its JSON file. The plotter combines these stage histories for visualization.

You can also specify particular history files:

```powershell
python -m evaluation.plot_history results/ablation/full_model/history.json
```

### What the curves mean

- Training accuracy should generally increase as the model learns.
- Validation accuracy estimates performance on images not used to update the weights.
- Training loss should generally decrease.
- Validation loss helps show whether improvements on training data are carrying over to unseen validation data.

A widening gap between training and validation performance can be a sign of overfitting. A flat curve can indicate underfitting, an unsuitable learning rate, or insufficient training.

---

## View results and plots

### 1. Display all three studies separately

From the project root:

```powershell
python view_results.py
```

The results viewer reads:

| Study | CSV file |
|---|---|
| Model comparison | `results/comparison_table.csv` |
| Ablation | `results/ablation/ablation_results.csv` |
| Sensitivity | `results/sensitivity/sensitivity_results.csv` |

It prints the columns, full tables, best accuracy, best macro F1, and rankings within each study. The model-comparison section filters to `baseline_cnn` and `mobilenetv2`.

If a CSV is missing, run the corresponding experiment or result-collection command first.

### 2. Generate convergence curves

```powershell
python -m evaluation.plot_history
```

The plotter searches `results/` recursively for `history.json` files and creates:
- `accuracy_curve.png` — training and validation accuracy by epoch.
- `loss_curve.png` — training and validation loss by epoch.

The MobileNetV2 experiment runner stores separate `head` and `fine_tune` histories in its JSON file. The plotter combines these stage histories for visualization.

You can also specify particular history files:

```powershell
python -m evaluation.plot_history results/ablation/full_model/history.json
```

### What the curves mean

- Training accuracy should generally increase as the model learns.
- Validation accuracy estimates performance on images not used to update the weights.
- Training loss should generally decrease.
- Validation loss helps show whether improvements on training data are carrying over to unseen validation data.

A widening gap between training and validation performance can be a sign of overfitting. A flat curve can indicate underfitting, an unsuitable learning rate, or insufficient training.

---

## Model selection using validation results

Before performing the final test-set evaluation, select the best model configuration using validation results.

The project includes `experiments/select_best_model.py`, which compares the results from:

- `results/comparison_table.csv`
- `results/ablation/ablation_results.csv`
- `results/sensitivity/sensitivity_results.csv`

By default, the script selects the configuration with the highest validation macro F1.

### Run model selection

From the project root, run:

```powershell
python -m experiments.select_best_model --metric macro_f1 --metrics-are-validation
```

---


## Final test-set evaluation

Only after selecting the model/configuration using validation results should you run final evaluation on `data/test`.

### Baseline CNN

```powershell
python -m evaluation.evaluate --model models/baseline_cnn.keras --model-type cnn
```

### MobileNetV2

Use the actual path where your MobileNetV2 model was saved:

```powershell
python -m evaluation.evaluate --model models/mobilenetv2.keras --model-type mobilenet
```

The evaluator produces:
- A per-class classification report.
- A confusion-matrix image.
- A machine-readable metrics JSON file.

By default, output is saved under:

```text
results/final_test/
├── cnn/
│   ├── classification_report.txt
│   ├── confusion_matrix.png
│   └── metrics.json
└── mobilenet/
    ├── classification_report.txt
    ├── confusion_matrix.png
    └── metrics.json
```

The confusion matrix shows which emotion classes are commonly confused. For example, a cell off the main diagonal indicates that images belonging to one actual class were predicted as another class.

---

## Qualitative prediction and failure analysis

To inspect actual test images and their predictions, run `evaluation.visualize_predictions`.

### Baseline CNN example

```powershell
python -m evaluation.visualize_predictions --model models/baseline_cnn.keras --model-type cnn --samples 24
```

### MobileNetV2 example

```powershell
python -m evaluation.visualize_predictions --model models/mobilenetv2.keras --model-type mobilenet --samples 24
```

The script selects images from `data/test/<class>/`, runs model predictions, and creates:

- `prediction_examples.csv` — image path, actual class, predicted class, confidence, and correctness.
- `prediction_examples.png` — a contact sheet showing selected test images and their predictions.

Default output:

```text
results/qualitative/
├── prediction_examples.csv
└── prediction_examples.png
```

Use incorrect examples to investigate possible causes such as:
- Similar-looking expressions across emotion classes.
- Partial occlusion (for example, a hand covering part of the face).
- Head pose or face alignment.
- Lighting, contrast, or image quality.
- Ambiguous or weak facial expressions.

These are possible explanations, not proven causes. Inspect the actual misclassified images before making claims in a report.

---

## Run webcam inference

The webcam script uses OpenCV's Haar cascade face detector and a trained classifier to estimate the emotion of detected faces in live camera frames.

### Baseline CNN

Make sure `models/baseline_cnn.keras` exists, then run:

```powershell
python -m realtime.webcam_emotion --model cnn
```

### MobileNetV2

Make sure `models/mobilenetv2.keras` exists, then run:

```powershell
python -m realtime.webcam_emotion --model mobilenet
```

Optional camera index:

```powershell
python -m realtime.webcam_emotion --model cnn --camera 0
```

Press `q` or `Esc` to close the webcam window.

The script flips the webcam image horizontally, detects faces, preprocesses each face for the selected architecture, and averages prediction probabilities over a short rolling window to reduce frame-to-frame flicker.

Webcam predictions are model estimates, not reliable measurements of a person's internal emotional state. Lighting, camera angle, occlusion, and domain differences can affect results.

---

## Code reference

This section describes the original project files and the experiment/evaluation code added for the research workflow.

### Original project code

| File | Responsibility |
|---|---|
| `main.py` | Original project entrypoint placeholder. The current workflow is run through the specific module commands in this README. |
| `data/inspect_data.py` | Counts images in the original dataset folder names. Its validation folder name is `validation`, so it may need updating for the current `val` split. |
| `preprocessing/preprocess.py` | Central dataset loader and preprocessing pipelines for CNN and MobileNetV2; defines image sizes, batch size, seed, normalization, and augmentation. |
| `preprocessing/countDatasets.py` | Counts images by emotion class across train, validation, and test splits. |
| `preprocessing/splitValidation.py` | Moves a seeded 20% portion of each training class into the validation directory. This is a file-moving operation; run only once. |
| `preprocessing/test_preprocess.py` | Smoke-tests both dataset pipelines and prints tensor shapes. |
| `models/baseline_cnn.py` | Builds the configurable CNN, including convolution layers, pooling, dropout, Flatten/Global Average Pooling, and softmax classifier. |
| `models/mobilenet_model.py` | Builds the MobileNetV2 transfer-learning model and provides compilation/fine-tuning helpers. |
| `training/train_cnn.py` | Trains and saves the baseline CNN using training and validation data, callbacks, and a training history. |
| `training/train_mobilenet.py` | Trains the MobileNetV2 classifier head and optionally fine-tunes selected backbone layers; saves model, configuration, and stage histories. |
| `evaluation/evaluate.py` | Loads a saved model and evaluates it on the held-out test split; writes a classification report, confusion matrix, and structured metrics. |
| `evaluation/confusion_matrix.py` | Original placeholder module; the implemented confusion-matrix workflow is in `evaluation/evaluate.py`. |
| `realtime/webcam_emotion.py` | Runs live face detection and emotion classification using a webcam. |

### Experiment and research code

| File | Responsibility |
|---|---|
| `experiments/runner.py` | Shared experiment engine. Builds the selected model, trains it, saves artifacts, and evaluates it on the validation split. |
| `experiments/run_model_comparison.py` | Runs baseline CNN and MobileNetV2 using selected configurations and a specified seed/epoch budget. |
| `experiments/run_ablation.py` | Changes one CNN component at a time and writes `ablation_results.csv`. |
| `experiments/run_sensitivity.py` | Runs one-factor-at-a-time learning-rate and kernel-size variations and writes `sensitivity_results.csv`. |
| `experiments/compare_results.py` | Collects per-run `metrics.json` and `config.json` files into a CSV. Use `--results-dir results/algorithm_comparison` to restrict the table to the two algorithm runs. |
| `evaluation/metrics.py` | Shared accuracy, macro precision/recall/F1, weighted precision/recall/F1, and sample-count calculation. |
| `evaluation/plot_history.py` | Generates training/validation accuracy and loss curves from saved history JSON files. |
| `evaluation/visualize_predictions.py` | Creates a CSV and contact sheet of real test-image predictions, including correct and incorrect examples. |
| `view_results.py` | Displays model-comparison, ablation, and sensitivity CSVs as separate studies and ranks each study independently. |

---

## Generated files

Training and experiment runs create model artifacts and metadata. A typical experiment folder contains:

```text
results/
├── algorithm_comparison/
│   ├── baseline_cnn/
│   │   ├── model.keras
│   │   ├── history.json
│   │   ├── metrics.json
│   │   └── config.json
│   └── mobilenetv2/
│       ├── model.keras
│       ├── history.json
│       ├── metrics.json
│       └── config.json
├── ablation/
│   ├── ablation_results.csv
│   └── [one folder per ablation configuration]
├── sensitivity/
│   ├── sensitivity_results.csv
│   └── [one folder per sensitivity configuration]
├── comparison_table.csv
├── final_test/
└── qualitative/
```

The exact set of files depends on which commands have been run. Keep generated files locally for analysis, but avoid committing large model files, caches, or the full generated results directory unless your team specifically requires them.

---

## Troubleshooting

### PowerShell says script execution is disabled

You can run the virtual environment's Python directly:

```powershell
.\.venv\Scripts\python.exe -m pip install tensorflow opencv-python matplotlib scikit-learn pandas
.\.venv\Scripts\python.exe -m preprocessing.test_preprocess
```

### `ModuleNotFoundError`

Check that:
1. PowerShell is in the project root.
2. The virtual environment is active, or you are using `.venv\Scripts\python.exe`.
3. The required packages have been installed in that environment.

### Dataset folder not found

Check that the project uses `data/train`, `data/val`, and `data/test`. The current preprocessing code uses `val`, not `validation`.

### Model file not found

Check the exact path printed by the training script. The webcam script expects:
- `models/baseline_cnn.keras`
- `models/mobilenetv2.keras`

The MobileNetV2 training script may save `models/model.keras` by default, so copy/rename it or update the webcam path.

### CSV file not found in `view_results.py`

Run the corresponding experiment first:
- Model comparison CSV: run model comparison, then `experiments.compare_results`.
- Ablation CSV: run `experiments.run_ablation`.
- Sensitivity CSV: run `experiments.run_sensitivity`.

### MobileNetV2 takes much longer

MobileNetV2 processes 224 × 224 RGB images and fine-tunes part of a pretrained network. It is expected to take longer than the smaller 48 × 48 CNN. Start with a short run to verify the pipeline.

### TensorFlow informational messages

Messages about oneDNN custom operations or CPU instruction optimizations are generally informational. They do not by themselves mean training failed. A Keras warning that `shuffle=True` is ignored when passing an already-created `tf.data.Dataset` is also not necessarily fatal; configure shuffling when constructing the dataset pipeline.

---

## Research notes and limitations

1. **Short runs are smoke tests.** Two-epoch results are useful for checking that experiment scripts work, but they are not sufficient to establish a final model ranking.
2. **Keep training budgets comparable.** Use the same split, seed, and appropriate epoch budget when comparing configurations. Record differences in architecture and input resolution.
3. **Use multiple seeds for stronger evidence.** Repeat key configurations with several seeds and report mean ± standard deviation where practical.
4. **Prioritize macro F1 alongside accuracy.** Macro F1 gives each emotion class equal weight and can reveal poor performance on less frequent classes. Weighted F1 reflects class frequency.
5. **Do not tune on the test set.** Use validation metrics for configuration selection and reserve the test set for final evaluation.
6. **Interpret ablations cautiously.** Removing augmentation or dropout may look better in a short run but may not generalize better after longer training.
7. **Patch size is not currently applicable.** The current CNN and MobileNetV2 implementations do not use patch embeddings.
8. **Qualitative explanations require inspection.** Occlusion, lighting, pose, and class ambiguity are hypotheses until the relevant misclassified images have been reviewed.
9. **Webcam output is not ground truth.** Facial-expression classification is imperfect and should not be treated as a definitive reading of a person's emotional state.

