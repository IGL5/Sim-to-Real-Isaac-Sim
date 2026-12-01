# 🎯 Sim-to-Real-Isaac-Sim Pipeline

A complete, end-to-end synthetic data generation, training, and auditing pipeline leveraging **Nvidia Isaac Sim Replicator** and **YOLO architectures (v8, v9, v10, 11, 26)** for both **Object Detection** and **Instance Segmentation** to bridge the Sim-to-Real gap for any custom target object.

This project enables generalized, physics-aware domain randomized data generation, dataset cleaning, ETL processing, model training with MLOps metadata tracking, interactive HTML auditing reports, Explainable AI (XAI), and multi-model benchmarking dashboards.

---

## 📐 System Architecture

The following diagram illustrates the workflow of the unified pipeline, from Isaac Sim generation to model benchmarking and XAI:

```mermaid
flowchart TD
    classDef default color:#2c3e50,fill:#ffffff,stroke:#bdc3c7;

    subgraph Simulation [1. Simulation & Generation]
        A["Isaac Sim Replicator"] --> B["synthetic_data_randomizer.py"]
        B --> C["data/01_raw/ (KITTI + Masks)"]
    end

    subgraph DataPrep [2. Data Cleaning & Preparation]
        C --> D["clean_dataset.py (Quality QC)"]
        D --> E["dataset_manager.py (ETL)"]
        E --> DEG["data/02_processed/ (YOLO Bboxes/Polygons + metadata)"]
        DEG --> F["degrade_dataset.py (Optional)"]
        
    end

    subgraph Training [3. YOLO Training]
        F --> G["train_YOLO.py"]
        G --> H["data/04_project_name/experiment_name/ (Weights & MLOps Vault)"]
    end

    subgraph Evaluation [4. Auditing & Benchmarking]
        H --> I["visualize_results.py & batch_auditor.py"]
        H --> T["tiled_inference.py (Sliced Inference)"]
        H --> J["xai_YOLO.py (Grad-CAM & Weights)"]
        H --> K["compare_models.py (Benchmarking)"]
        I --> L["audit_report.html / inference_report.html"]
        T --> LT["tiled_inference_report.html"]
        J --> M["XAI Heatmaps & Catastrophic Forgetting Analysis"]
        K --> N["comparison_report.html (Chart.js Dashboard)"]
    end

    style Simulation fill:#d5e8d4,stroke:#82b366,stroke-width:2px,color:#2c3e50
    style DataPrep fill:#ffe6cc,stroke:#d79b00,stroke-width:2px,color:#2c3e50
    style Training fill:#dae8fc,stroke:#6c8ebf,stroke-width:2px,color:#2c3e50
    style Evaluation fill:#f8cecc,stroke:#b85450,stroke-width:2px,color:#2c3e50
```

---

## 📂 Project Structure

```text
.
├── src/
│   ├── core/                        # Core config, metadata builders & project utilities
│   │   ├── metadata/                # Metadata JSON builders for tracking runs
│   │   ├── utils/                   # Shared mathematical and project utilities
│   │   ├── config.py                # Global settings & constants
│   │   └── classes.txt              # Object class definitions
│   │
│   ├── simulation/                  # Synthetic generation module (runs in Isaac Sim)
│   │   ├── utils/                   # Asset managers & scene/physics-raycast utilities
│   │   └── synthetic_data_randomizer.py # Main simulation entry point
│   │
│   ├── data_prep/                   # Dataset ETL and Quality Control
│   │   ├── utils/                   # Mask analysis & filesystem utilities
│   │   ├── clean_dataset.py         # Filters corrupt, dark, or empty frames
│   │   ├── dataset_manager.py       # Converts KITTI to YOLO & splits dataset
│   │   └── degrade_dataset.py       # Photometric & sensor Sim-to-Real domain degradation
│   │
│   ├── training/                    # YOLO Training pipeline
│   │   └── train_YOLO.py            # Train, fine-tune and export to ONNX
│   │
│   └── evaluation/                  # Explainable AI & Auditing
│       ├── utils/                   # Report, HTML, and plot generators
│       ├── visualize_results.py     # Audits test datasets & runs real-world inference
│       ├── batch_auditor.py         # Automates evaluation of multiple models
│       ├── tiled_inference.py       # Sliced/tiled inference for high-res images
│       ├── xai_YOLO.py              # Explainable AI (Grad-CAM & structural weight drift)
│       └── compare_models.py        # Multi-model Chart.js comparison tool
│
├── assets/                          # Simulation maps, USD files, and textures
├── data/                            # Central data directory
│   ├── 01_raw/                      # Raw simulation output (KITTI format)
│   ├── 02_processed/                # Cleaned and split YOLO dataset
│   ├── 03_real/                     # Real world images and labels
│   ├── 04_project_name/             # Project saved experiments
│   │   ├── experiment_name/         # Experiment-specific data and models
│   │   └── ...
│   └── 05_metrics/                  # Evaluation metrics, reports and XAI outputs
└── templates/                       # HTML/CSS Jinja2 templates for reports
```

---

## 🛠️ Prerequisites & Installation

This project is structured with two separate execution environments to prevent dependency conflicts with Nvidia Isaac Sim's custom Python distribution.

### 1. Simulation Environment (Isaac Sim)
All scripts inside `src/simulation/` run directly inside Nvidia Isaac Sim, utilizing its bundled Python interpreter.
* **Prerequisites**: A working installation of **Nvidia Isaac Sim**.
* **Execution**: Run simulation scripts using the `python.bat` (Windows) or `./python.sh` (Linux) scripts found in your Isaac Sim installation directory.
* **Dependencies**: Isaac Sim comes preloaded with the required APIs (`isaacsim`, `omni`, `carb`, `pxr`, `numpy`, etc.), so no extra installation is necessary for this environment.

---

### 2. Training & Evaluation Environment (Conda / standard Python)
All scripts for dataset preparation, YOLO model training, metrics evaluation, XAI, and interactive HTML report rendering (`src/data_prep/`, `src/training/`, and `src/evaluation/`) run in your local Python environment.

#### Recommended Environment Setup (Conda)
It is highly recommended to create a dedicated Conda environment to run these scripts:

```bash
# 1. Create a new Conda environment
conda create -n sim2real_env python=3.10 -y

# 2. Activate the environment
conda activate sim2real_env
```

#### Package Installation
Install the project dependencies using the root `requirements.txt`:

```bash
# 3. Install requirements
pip install -r requirements.txt
```

---

## 🏃 Pipeline Workflow

### Step 1: Synthetic Data Generation
Generates synthetic frames using domain randomization (materials, lighting, camera perspectives, distractor placements) with physics-aware object placement.

```bash
# Executed via Isaac Sim's Python interpreter
C:\isaac-sim\python.bat .\src\simulation\synthetic_data_randomizer.py --headless --num_frames 100 --width 640 --height 480
```

* **CLI Arguments**:
  * `--num_frames`: Number of frames to generate (default: `1`)
  * `--width` / `--height`: Output image resolution (default: `1440x810`)
  * `--headless`: Runs without launching the Isaac Sim GUI editor (default: `False`)
  * `--data_dir`: Output storage folder (default: `data/01_raw`)

---

### Step 2: Data Cleaning & YOLO ETL
Before training, filter out bad frames (e.g., excessively dark or empty frames) and compile the data into YOLO format (bounding boxes or segmentation polygons).

#### 1. Quality Control Cleaning
```bash
# Preview files to delete
python -m src.data_prep.clean_dataset --dir data/01_raw --dry

# Execute basic cleaning (removes corrupted images)
python -m src.data_prep.clean_dataset --dir data/01_raw

# Review suspicious annotations visually (outputs to _review_occlusions/):
python -m src.data_prep.clean_dataset --dir data/01_raw --review

# Review with segmentation masks overlay & disable specific filters (e.g. edge slivers, occlusion):
python -m src.data_prep.clean_dataset --dir data/01_raw --review --seg --disable_filters edge occ

# Execute annotation cleaning without removing occluded objects:
python -m src.data_prep.clean_dataset --dir data/01_raw --clean_labels --disable_filters occ

# Review ONLY occluded annotations manually in a second pass:
python -m src.data_prep.clean_dataset --dir data/01_raw --review --enable_filters occ

# Execute annotation cleaning:
# - Option A (Whitelist): Saves only annotations listed in whitelist.txt; deletes the rest of suspicious ones.
# - Option B (Blacklist): Deletes ONLY annotations listed in blacklist.txt; keeps everything else. (Takes priority if both exist).
python -m src.data_prep.clean_dataset --dir data/01_raw --clean_labels
```

#### 2. KITTI to YOLO Conversion & Splits
```bash
# Rebuild the dataset from scratch (Detection: Bboxes)
python -m src.data_prep.dataset_manager

# Rebuild dataset without test split (80% train / 20% val for external test set workflows)
python -m src.data_prep.dataset_manager --skip_test

# Convert dataset for Instance Segmentation (Polygons) and move files to save disk
python -m src.data_prep.dataset_manager --segmentation --move

# Append new Isaac Sim frames to the existing dataset
python -m src.data_prep.dataset_manager --append
```

#### 3. Sim-to-Real Photometric & Sensor Degradation
Simulate realistic sensor noise, lens blur, video transmission compression, and optical artifacts on processed dataset images to narrow the Sim-to-Real domain gap before training.

**Available Presets & Effects:**
* **Operational Presets (`--effects`)**:
  * `transmission`: Downscale & JPEG compression (simulates digital video streaming, low bitrate, and sensor crop).
  * `flight`: Motion blur, chromatic aberration, and lens vignette (simulates gimbal vibration, wind gusts, and wide-angle optics).
  * `weather`: Contrast loss/washout, vignette, and noise (simulates distance atmospheric haze, Rayleigh scattering, and bright sunlight).
  * `sensor`: CMOS sensor noise, chromatic aberration, and contrast (simulates hardware camera noise at medium ISO).
  * `all`: Full balanced battery of all 7 effects.
  * *Custom*: Any combination of individual effects (`downscale`, `contrast`, `noise`, `compression`, `motion_blur`, `chromatic`, `vignette`).
* **Hardness Levels (`--hardness`)**:
  * `low`: Subtle regularization for fine objects.
  * `medium` *(default)*: Realistic operational drone inspection conditions.
  * `high`: Adverse conditions (high wind, severe compression, high ISO).

```bash
# In-place degradation with transmission preset (streaming compression + zoom):
python -m src.data_prep.degrade_dataset --effects transmission --hardness medium --ratio 0.7

# Flight dynamics preset (vibrations and optical distortion):
python -m src.data_prep.degrade_dataset --effects flight --hardness medium

# Augment mode: generate duplicated *_deg copies and labels without overwriting originals
python -m src.data_prep.degrade_dataset --mode augment --effects transmission --hardness low

# Dry-run mode: in-memory simulation test without modifying files on disk
python -m src.data_prep.degrade_dataset --effects all --hardness medium --dry
```

---

### Step 3: Model Training
Train or fine-tune YOLO models (v8, v9, v10, 11, 26) for Object Detection (`[d]`) or Instance Segmentation (`[s]`). The script reads `classes.txt` to dynamically name the project folder.

```bash
# Interactive selection (Task, YOLO version, size, experiment name)
python -m src.training.train_YOLO

# Custom duration & early stopping patience
python -m src.training.train_YOLO --epochs 100 --patience 15

# Fine-tune starting from an existing model
python -m src.training.train_YOLO --finetune --lr0 0.0001

# Train skipping test set evaluation (evaluates on val split, auto-detected if test split is missing)
python -m src.training.train_YOLO --skip_test
```

> [!NOTE]
> Upon completion, a snapshot of both the dataset metadata and training metadata is archived into an MLOps vault inside the experiment directory.

---

### Step 4: Model Auditing & Visual Reports
Generate comprehensive, tabbed interactive HTML reports to evaluate model performance.

#### 🕵️ Audit Mode (Test Dataset with Labels)
```bash
# Find and export only errors (False Negatives, False Positives, etc.)
python -m src.evaluation.visualize_results

# Generate report.html with full visual diagnostics
python -m src.evaluation.visualize_results --draw_all
```

#### 🌍 Inference Mode (Real-world Unlabeled Images)
```bash
python -m src.evaluation.visualize_results --source /path/to/real_photos
```

#### 🧩 Tiled / Sliced Inference Mode (High-Resolution Real Images)
Run tiled sliding-window inference with Weighted Boxes Fusion (WBF) over large images (e.g. 4K, drone photos, high-res captures) to detect small objects without downscaling loss:
```bash
# Run interactive model selection on real photos:
python -m src.evaluation.tiled_inference --source /path/to/large_images

# Custom tile size (e.g., 640), 20% overlap, and confidence threshold 0.25:
python -m src.evaluation.tiled_inference --source data/grapas/images --tile_size 640 --overlap 0.2 --conf 0.25

# Save evaluation permanently to model folder:
python -m src.evaluation.tiled_inference --source /path/to/large_images --save
```


#### 💾 Save Audits and Inferences permanently
```bash
python -m src.evaluation.visualize_results --draw_all --save
```


#### 🚂 Batch Auditing Mode (Evaluate Multiple Models)
To run the evaluation pipeline across multiple models sequentially, use the batch orchestrator. It allows you to select which models and which types of audits (Synthetic, Real Inference, or Real Audit) to execute in a single interactive workflow:

```bash
# Launch interactive batch auditor
python -m src.evaluation.batch_auditor

# Launch batch auditor with advanced options (draw_all, force confidence, video)
python -m src.evaluation.batch_auditor --complete
```

---

### Step 5: Multi-Model Benchmarking
Compare different training iterations side-by-side. This script launches an interactive CLI, scanning saved evaluations to build a Chart.js dashboard (`comparison_report.html`).

```bash
python -m src.evaluation.compare_models
```

---

### Step 6: Explainable AI (XAI)
Explain YOLO decisions using activation maps and examine model drift/catastrophic forgetting.

```bash
python -m src.evaluation.xai_YOLO
```
* **Options**:
  1. **Spatial XAI (Grad-CAM)**: Visualizes model focus layer-by-layer.
  2. **Structural XAI**: Computes weight drift, bias shifts, and sparsity relative to COCO base weights.
  3. **Full Suite**: Runs both automatically.

---

## 📈 Reports Overview

* **`audit_report.html`**: Details PR Curves, F1-scores, confidence distributions, and Sim-to-Real metadata.
* **`inference_report.html`**: Analyzes real-world predictions, crowdness heatmaps, and overlaps (IoU overlap anomalies).
* **`tiled_inference_report.html`**: Sliced/tiled inference metrics and detections for high-resolution images.
* **`comparison_report.html`**: Grouped bar charts, trend lines, and training hyperparameter matrices comparing models.