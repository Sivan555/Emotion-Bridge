# Emotion-Bridge

Emotion-Bridge is a facial-expression classification project built around the FER-2013 dataset. It compares two approaches for predicting seven expression labels:

- **Baseline CNN:** trained from scratch using 48 × 48 grayscale images.
- **MobileNetV2:** an ImageNet-pretrained model adapted to the seven classes using 224 × 224 RGB images.

The project includes dataset preparation, model training, validation-based experiments, result tables, learning curves, test-set evaluation, prediction examples, and webcam inference.

> **Important:** Train models with `data/train`, choose configurations using `data/val`, and use `data/test` only for the final evaluation. Do not repeatedly tune a model using test-set results.

---

## Contents

<details>
<summary>Show table of contents</summary>

- [1. Project structure](#1-project-structure)
- [2. Dataset and emotion labels](#2-dataset-and-emotion-labels)
  - [Create a validation split](#create-a-validation-split)
- [3. Set up the project on Windows](#3-set-up-the-project-on-windows)
- [4. Check the dataset and preprocessing](#4-check-the-dataset-and-preprocessing)
- [5. Train the models](#5-train-the-models)
- [6. Run the experiment studies](#6-run-the-experiment-studies)
- [7. View tables and learning curves](#7-view-tables-and-learning-curves)
- [8. Select a model using validation results](#8-select-a-model-using-validation-results)
- [9. Run final test-set evaluation](#9-run-final-test-set-evaluation)
- [10. Inspect prediction examples](#10-inspect-prediction-examples)
- [11. Run webcam inference](#11-run-webcam-inference)
- [12. Generated files](#12-generated-files)
- [13. Code reference](#13-code-reference)
- [14. Troubleshooting](#14-troubleshooting)
- [15. Research notes and limitations](#15-research-notes-and-limitations)

</details>

---

## 1. Project structure

The main folders and files are organized by responsibility:

```text
Emotion-Bridge/
│
├── data/
│   ├── train/                  # Images used to train model weights
│   ├── val/                    # Images used to compare/select models
│   ├── test/                   # Held-out images for final evaluation
│   └── inspect_data.py
│
├── preprocessing/
│   ├── preprocess.py           # CNN and MobileNetV2 input pipelines
│   ├── countDatasets.py        # Counts images in each split/class
│   ├── splitValidation.py     # Creates the validation split
│   └── test_preprocess.py      # Checks both input pipelines
│
├── models/
│   ├── baseline_cnn.py         # CNN architecture
│   └── mobilenet_model.py      # MobileNetV2 architecture/helpers
│
├── training/
│   ├── train_cnn.py            # Standalone CNN training
│   └── train_mobilenet.py      # Standalone MobileNetV2 training
│
├── experiments/
│   ├── runner.py               # Shared experiment training/evaluation
│   ├── run_model_comparison.py # CNN vs. MobileNetV2
│   ├── run_ablation.py         # CNN component ablations
│   ├── run_sensitivity.py      # Learning-rate/kernel-size variations
│   ├── compare_results.py      # Builds a comparison CSV
│   └── select_best_model.py    # Ranks saved result CSVs
│
├── evaluation/
│   ├── metrics.py              # Shared classification metrics
│   ├── evaluate.py             # Final test-set evaluation
│   ├── plot_history.py         # Training/validation curves
│   ├── visualize_predictions.py# Test-image prediction examples
│   └── confusion_matrix.py
│
├── realtime/
│   └── webcam_emotion.py       # Webcam face detection/classification
│
├── view_results.py             # Displays the three experiment studies
├── README.md
└── .gitignore
```

Generated models, histories, CSV files, and plots are created when you run training or experiments. They are not all present in a fresh copy of the source project.

---

## 2. Dataset and emotion labels

The model predicts these seven classes:

| Label | Class |
|---:|---|
| 0 | angry |
| 1 | disgust |
| 2 | fear |
| 3 | happy |
| 4 | neutral |
| 5 | sad |
| 6 | surprise |

The preprocessing code expects this directory layout:

```text

data/
├── train/
│   ├── angry/
│   ├── disgust/
│   ├── fear/
│   ├── happy/
│   ├── neutral/
│   ├── sad/
│   └── surprise/
├── val/
│   └── [same seven class folders]
└── test/
    └── [same seven class folders]
```

Keep the same class folders in all three splits. `image_dataset_from_directory()` derives labels from folder names, so consistent names and class ordering matter.

### Preprocessing settings

| Setting | Baseline CNN | MobileNetV2 |
|---|---|---|
| Image size | 48 × 48 | 224 × 224 |
| Color | Grayscale | RGB |
| Batch size | 32 | 32 |
| Input scaling | Pixel values scaled to [0, 1] | MobileNetV2 `preprocess_input` |
| Training shuffle | Enabled | Enabled |
| Validation/test shuffle | Disabled | Disabled |

### Create a validation split

If you have the original training data but no validation folder, run:

```powershell
python -m preprocessing.splitValidation
```

The script moves 20% of the images in each class from `data/train/` into `data/val/`. It uses random seed `42`. For a consistent split from the same starting dataset, sort both the class-folder listing and each filename list before shuffling. In `splitValidation.py`, use `sorted(os.listdir(train_dir))` in the class loop and `sorted(os.listdir(class_path))` when creating the image list.

**Important:** This script moves files; it does not copy them. It checks whether `data/val/` already contains images and exits if it does. Run it only when creating the validation split for the first time. Do not delete the validation folder and rerun it unless you have restored the original, unsplit training data.

If `data/train`, `data/val`, and `data/test` already exist and are populated, skip this step.

---

## 3. Set up the project on Windows

Use PowerShell and run the commands from the project root—the directory containing `README.md`.

### Step 1: Check Python

The project environment uses Python 3.12. Check that it is installed:

```powershell
py -3.12 --version
```

### Step 2: Create a virtual environment

```powershell
py -3.12 -m venv .venv
```

Activate it:

```powershell
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation because of its execution policy, use the environment's Python executable directly instead:

```powershell
.\.venv\Scripts\python.exe --version
```

When using this alternative, replace `python` in the commands below with `\.venv\Scripts\python.exe`.

### Step 3: Install dependencies

```powershell
python -m pip install --upgrade pip
python -m pip install tensorflow opencv-python matplotlib scikit-learn pandas
```

| Package | Used for |
|---|---|
| TensorFlow | Dataset pipelines, model creation, training, and inference |
| OpenCV | Webcam capture and face detection |
| Matplotlib | Learning curves, confusion matrices, and prediction contact sheets |
| scikit-learn | Classification metrics and reports |
| pandas | Reading and comparing experiment CSV files |
| NumPy | Numerical operations; installed as a TensorFlow dependency |

### Step 4: Check the dataset

Make sure the `data/train`, `data/val`, and `data/test` folders contain the seven emotion subfolders. Do not commit your `.venv` folder or local environment files.

---

## 4. Check the dataset and preprocessing

### Count images in each split

```powershell
python data/inspect_data.py
```

This reports the number of images in each class and the total number of images in the train, validation, and test splits.

### Test both preprocessing pipelines

```powershell
python -m preprocessing.test_preprocess
```

Expected image batch shapes are:

- CNN: `(32, 48, 48, 1)`
- MobileNetV2: `(32, 224, 224, 3)`

The final batch may contain fewer than 32 images. This command is a smoke test: it checks that the dataset loaders can read and transform images; it does not train either model.

---

## 5. Train the models

Run training commands from the project root.

The standalone training scripts save their models to the following default paths:

- CNN: `models/baseline_cnn.keras`
- MobileNetV2: `models/mobilenetv2.keras`

The `--output-dir` argument specifies the model file path, despite its name. When overriding the default, provide a `.keras` filename rather than a directory.

The standalone training scripts are separate from the experiment workflow in Section 6. You do not need to run them before conducting the model comparison, ablation, or sensitivity experiments.

### Train the baseline CNN

```powershell
python -m training.train_cnn --epochs 20 --output-dir models/cnn_training.keras
```

The CNN supports these configuration options:

```powershell
python -m training.train_cnn --epochs 20 --learning-rate 0.001 --output-dir models/cnn_training
python -m training.train_cnn --epochs 20 --kernel-size 5 --output-dir models/cnn_kernel5
python -m training.train_cnn --epochs 20 --no-augmentation --output-dir models/cnn_no_augmentation
python -m training.train_cnn --epochs 20 --no-dropout --output-dir models/cnn_no_dropout
python -m training.train_cnn --epochs 20 --no-third-conv --output-dir models/cnn_no_third_conv
python -m training.train_cnn --epochs 20 --pooling-head global_average --output-dir models/cnn_global_average
```

Options include learning rate, kernel size, augmentation, dropout, the third convolutional layer, and the classifier pooling head (`flatten` or `global_average`).

### Train MobileNetV2

```powershell
python -m training.train_mobilenet --head-epochs 5 --fine-tune-epochs 10 --output-dir models/mobilenet_training.keras
```

MobileNetV2 training has two stages:
1. **Classifier-head training:** the pretrained MobileNetV2 backbone is frozen while the new seven-class classifier learns.
2. **Fine-tuning:** selected top layers of the backbone are unfrozen and trained with a smaller learning rate.

Useful options:

```powershell
python -m training.train_mobilenet --head-epochs 10 --head-only --output-dir models/mobilenet_head_only
python -m training.train_mobilenet --head-epochs 5 --fine-tune-epochs 10 --unfreeze-layers 20 --output-dir models/mobilenet_finetune20
python -m training.train_mobilenet --head-epochs 5 --fine-tune-epochs 10 --no-augmentation --output-dir models/mobilenet_no_augmentation
```

The first run may download pretrained ImageNet weights and therefore requires an internet connection. MobileNetV2 uses larger images and will generally take longer to train than the baseline CNN.

---

## 6. Run the experiment studies

The experiment scripts use `experiments/runner.py`. Each experiment trains a configuration and evaluates it on the **validation split**. These experiments are for comparing configurations, not for final test-set reporting.

For a quick smoke test, use a small epoch count. For a stronger comparison, use a consistent training budget and repeat important runs with multiple seeds where practical.

### A. Model comparison: CNN vs. MobileNetV2

```powershell
python -m experiments.run_model_comparison --epochs 10 --seed 42
```

This runs the `baseline_cnn` and `mobilenetv2` configurations. Results are saved under:

```text
results/algorithm_comparison/
├── baseline_cnn/
└── mobilenetv2/
```

Each run folder contains its model, configuration, history, and validation metrics.

### B. Ablation study

```powershell
python -m experiments.run_ablation --epochs 8 --seed 42
```

The ablation study changes one CNN component at a time:

| Experiment | Change |
|---|---|
| `full_model` | Baseline configuration |
| `without_augmentation` | Disables data augmentation |
| `without_dropout` | Disables dropout |
| `without_third_conv` | Removes the third convolutional layer |
| `global_average_pooling` | Uses Global Average Pooling instead of Flatten |

Output table: `results/ablation/ablation_results.csv`.

### C. Hyperparameter sensitivity study

```powershell
python -m experiments.run_sensitivity --epochs 8 --seed 42
```

The current one-factor-at-a-time study compares the baseline with these variations:

- Learning rate `0.0001`
- Learning rate `0.0003`
- Learning rate `0.003`
- Kernel size `5`

Output table: `results/sensitivity/sensitivity_results.csv`.

The current models do not use image patches, so patch size is not a parameter in these experiments.

### D. Build the model-comparison CSV

After running the model comparison, collect its two run folders into one CSV:

```powershell
python -m experiments.compare_results --results-dir results/algorithm_comparison --output results/comparison_table.csv
```

Using `--results-dir results/algorithm_comparison` keeps this table focused on the two model-comparison runs. If you omit that argument, the collector searches the broader `results/` directory and may include other experiment runs.

---

## 7. View tables and learning curves

### Display the three experiment studies

```powershell
python view_results.py
```

The viewer reads these files independently:

| Study | CSV file |
|---|---|
| Model comparison | `results/comparison_table.csv` |
| Ablation | `results/ablation/ablation_results.csv` |
| Sensitivity | `results/sensitivity/sensitivity_results.csv` |

It prints the columns and results for each study, then reports the best accuracy and macro F1 within each table. If a CSV is missing, run its corresponding experiment first.

### Generate training curves

```powershell
python -m evaluation.plot_history
```

By default, the plotter searches `results/` for `history.json` files and saves accuracy and loss plots alongside each history file:

- `accuracy_curve.png`
- `loss_curve.png`

You can also pass a specific history file:

```powershell
python -m evaluation.plot_history results/ablation/full_model/history.json
```

Training accuracy/loss describe performance on training batches. Validation accuracy/loss show how the model performs on data that is not used to update its weights. A widening gap between training and validation performance can indicate overfitting.

---

## 8. Select a model using validation results

After completing the model comparison, ablation, and sensitivity experiments, select the best configuration using validation macro F1.

Run:

```powershell
python -m experiments.select_best_model --metrics-are-validation
```

The selection script reads:

- `results/comparison_table.csv`
- `results/ablation/ablation_results.csv`
- `results/sensitivity/sensitivity_results.csv`

The default selection metric is **macro F1**. Macro F1 is used because it gives equal importance to each of the seven emotion categories.

Alternative metrics can be selected:

```powershell
python -m experiments.select_best_model --metric accuracy --metrics-are-validation
python -m experiments.select_best_model --metric weighted_f1 --metrics-are-validation
```

The `--metrics-are-validation` option confirms that unprefixed metric columns, such as `macro_f1`, contain validation results rather than test results. The experiment runner evaluates each configuration using the validation split.

### Understanding the selected model

The selector identifies the highest-performing experiment configuration and attempts to locate its saved `.keras` model.

It first checks the `model_path` column in the comparison CSV. For ablation and sensitivity experiments, it identifies the model using the source experiment folder.

The selection record is saved to:

`results/best_model_selection.csv`

Important columns include:

| Column | Description |
|---|---|
| `experiment` | Name of the selected configuration |
| `model_type` | CNN or MobileNetV2 |
| `selected_metric` | Metric used for selection |
| `selected_model_path` | Full path to the selected model |
| `model_path_note` | How the model path was identified |

Before proceeding, verify that `selected_model_path` points to an existing `.keras` file.

If the path is empty or the selector reports `NOT IDENTIFIED`, do not guess which model to evaluate.

**Important:** The selector does not train a new model. It identifies an already-trained model saved by the experiment runner. Model selection uses validation results only; the test set is reserved for final evaluation.

## 9. Run final test-set evaluation

After selecting the best configuration using validation results, evaluate its saved model on the held-out test set.

First, open:

`results/best_model_selection.csv`

Copy the exact path from the `selected_model_path` column.

Use the appropriate model type based on the `model_type` column.

### If the selected model is a CNN

```powershell
python -m evaluation.evaluate --model "PASTE_SELECTED_MODEL_PATH_HERE" --model-type cnn
```

### If the selected model is MobileNetV2

```powershell
python -m evaluation.evaluate --model "PASTE_SELECTED_MODEL_PATH_HERE" --model-type mobilenet
```

Replace `PASTE_SELECTED_MODEL_PATH_HERE` with the actual path from the selection CSV.

The explicit `--model-type` argument is important because experiment-generated models are named `model.keras`, so their architecture cannot reliably be identified from their filenames.

The evaluator produces:

- A per-class classification report.
- A confusion matrix image.
- A machine-readable metrics JSON file.

The default output folders are:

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

Only evaluate the selected model for the final reported test results. Do not use test performance to choose between configurations.

The confusion matrix shows which classes are predicted correctly and which classes are confused with one another. Off-diagonal cells represent incorrect predictions.

If you selected a model saved under a different path, pass that exact path with `--model` instead of the standard filename above.

---

## 10. Inspect prediction examples

The qualitative prediction script displays predictions for images from the held-out test split and writes a CSV plus an image contact sheet.

### Baseline CNN

```powershell
python -m evaluation.visualize_predictions --model models/baseline_cnn.keras --model-type cnn --samples 24
```

### MobileNetV2

```powershell
python -m evaluation.visualize_predictions --model models/mobilenetv2.keras --model-type mobilenet --samples 24
```

Default output:

```text
results/qualitative/
├── prediction_examples.csv
└── prediction_examples.png
```

The CSV includes the image path, actual class, predicted class, confidence, and whether the prediction was correct. Inspect incorrect examples before suggesting possible causes such as occlusion, lighting, head pose, image quality, or ambiguous expressions. These are hypotheses, not proven explanations.

---

## 11. Run webcam inference

The webcam script uses OpenCV's Haar cascade face detector and the selected trained model to estimate expression labels from live camera frames.

Make sure the corresponding standard model file exists first.

### Baseline CNN

```powershell
python -m realtime.webcam_emotion --model cnn
```

### MobileNetV2

```powershell
python -m realtime.webcam_emotion --model mobilenet
```

To select a camera index:

```powershell
python -m realtime.webcam_emotion --model cnn --camera 0
```

Press `q` or `Esc` to close the webcam window. The script flips the camera frame horizontally, detects faces, preprocesses each face for the selected architecture, and smooths predictions over a short rolling window.

Webcam predictions are model estimates, not reliable measurements of a person's internal emotional state. Lighting, camera angle, occlusion, and differences between webcam images and the training dataset can affect results.

---

## 12. Generated files

Training and experiments create model files and metadata. A typical experiment output structure looks like this:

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
│   └── [one folder per configuration]
├── sensitivity/
│   ├── sensitivity_results.csv
│   └── [one folder per configuration]
├── comparison_table.csv
├── best_model_selection.csv
├── final_test/
└── qualitative/
```

Standalone training outputs are kept in their chosen output folders. The commands in [Train the models](#5-train-the-models) use separate folders under `models/` for this reason.

The `.gitignore` excludes generated `.keras` models, the `results/` directory, Python caches, and virtual environments. Keep generated artifacts locally unless your project submission specifically requires them.

---

## 13. Code reference

| File | Purpose |
|---|---|
| `preprocessing/preprocess.py` | Loads datasets and prepares CNN/MobileNetV2 inputs, normalization, and augmentation. |
| `preprocessing/countDatasets.py` | Counts images by class and split. |
| `preprocessing/splitValidation.py` | Moves a seeded 20% portion of each training class into validation. |
| `preprocessing/test_preprocess.py` | Smoke-tests both preprocessing pipelines. |
| `models/baseline_cnn.py` | Defines the configurable CNN architecture. |
| `models/mobilenet_model.py` | Defines the MobileNetV2 transfer-learning model and fine-tuning helpers. |
| `training/train_cnn.py` | Runs standalone CNN training and saves model/history/configuration. |
| `training/train_mobilenet.py` | Trains the MobileNetV2 classifier head and optionally fine-tunes backbone layers. |
| `experiments/runner.py` | Shared experiment training and validation evaluation. |
| `experiments/run_model_comparison.py` | Compares the CNN and MobileNetV2. |
| `experiments/run_ablation.py` | Runs CNN ablation configurations. |
| `experiments/run_sensitivity.py` | Runs learning-rate and kernel-size sensitivity configurations. |
| `experiments/compare_results.py` | Collects run metadata and metrics into a comparison CSV. |
| `experiments/select_best_model.py` | Selects the best configuration from result CSVs using a validation metric. |
| `evaluation/metrics.py` | Calculates accuracy, precision, recall, F1, and sample counts. |
| `evaluation/evaluate.py` | Evaluates a selected model on the test split. |
| `evaluation/plot_history.py` | Creates training/validation accuracy and loss plots. |
| `evaluation/visualize_predictions.py` | Creates qualitative prediction examples from test images. |
| `view_results.py` | Displays comparison, ablation, and sensitivity tables separately. |
| `realtime/webcam_emotion.py` | Runs webcam-based face detection and classification. |

---

## 14. Troubleshooting

### PowerShell blocks virtual-environment activation

Use the environment's Python directly:

```powershell
.\.venv\Scripts\python.exe -m pip install tensorflow opencv-python matplotlib scikit-learn pandas
.\.venv\Scripts\python.exe -m preprocessing.test_preprocess
```

### `ModuleNotFoundError`

Check that:

1. PowerShell is in the project root.
2. The virtual environment is active, or you are using `.venv\Scripts\python.exe`.
3. The required packages are installed in that environment.

### Dataset folder not found

Check that the split names are exactly `train`, `val`, and `test`. The current preprocessing code uses `val`, not `validation`.

### Model file not found

Check the path passed to `--model`. The standard paths used by the evaluation and webcam examples are:

- `models/baseline_cnn.keras`
- `models/mobilenetv2.keras`

If you trained into a custom output folder, copy the resulting `model.keras` file to the standard path or pass its actual path to the command.

### A results CSV is missing

Run the relevant experiment first:

- Model comparison: run `experiments.run_model_comparison`, then `experiments.compare_results`.
- Ablation: run `experiments.run_ablation`.
- Sensitivity: run `experiments.run_sensitivity`.

### MobileNetV2 is much slower than the CNN

MobileNetV2 processes 224 × 224 RGB images and may fine-tune part of a pretrained network. It is expected to take longer than the 48 × 48 CNN. Start with a small epoch count to check that the pipeline works.

### TensorFlow informational messages

Messages about oneDNN custom operations or CPU instruction optimizations are generally informational. They do not by themselves mean training failed. Check the final traceback or process exit code to determine whether a command actually failed.

---

## 15. Research notes and limitations

1. **Short runs are smoke tests.** A two-epoch run can check that a script works, but it is not strong evidence for a final model ranking.
2. **Keep comparisons fair.** Use the same data split and record the seed, training budget, and architecture differences.
3. **Use multiple seeds when possible.** Repeating important configurations helps show whether a result is stable; report mean and standard deviation when appropriate.
4. **Report macro F1 as well as accuracy.** Macro F1 gives each class equal weight and can expose poor performance on less frequent classes. Weighted F1 accounts for class frequency.
5. **Do not tune on the test set.** Use validation results for model selection and reserve the test set for final evaluation.
6. **Interpret ablations carefully.** A component that appears unhelpful in a short run may still improve generalization after longer training.
7. **Patch size is not currently applicable.** The current CNN and MobileNetV2 architectures do not use image patches.
8. **Inspect misclassified images.** Lighting, pose, occlusion, and class ambiguity are possible explanations, not conclusions, unless the examples have been reviewed.
9. **Webcam output is not ground truth.** Facial-expression classification is imperfect and should not be treated as a definitive reading of a person's emotional state.
