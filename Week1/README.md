# README for Baseline Implementation

## Project Overview
This project implements a baseline model for Bag of Visual Words (BoVW) with various local descriptors. The model is used to extract visual features from images and classify them using a logistic regression model. It supports descriptors such as **SIFT**, **ORB**, and **AKAZE**.

## Requirements
- Python 3.8+
- Required Python libraries:
  - OpenCV (`cv2`)
  - Numpy (`numpy`)
  - Scikit-learn (`scikit-learn`)
  - PIL (`Pillow`)
  - Matplotlib (`matplotlib`)
  - tqdm (`tqdm`)

To install the required packages, run:
```bash
pip install numpy opencv-python scikit-learn pillow matplotlib tqdm
```

## Code Structure
1. **`bovw.py`**: Contains the `BOVW` class, responsible for feature extraction, codebook creation, and histogram computation.
2. **`main.py`**: Main script to load datasets, train the BoVW model, and evaluate its performance.

## Usage

### Dataset Preparation
This year's dataset is the **Oxford-IIIT Pet dataset, cats only** (12 breeds).
Build it once from the repository root as explained in the main `README.md`
(`python prepare_data.py`). It creates:
```
data/pets_cats/
  ├── train/<Breed>/<image>.jpg
  └── test/<Breed>/<image>.jpg
```
`main.py` reads from `data/pets_cats` (or from the folder in the `C3_DATA` environment variable).

### Run the Script
To execute the baseline model:
```bash
python main.py
```

### Training Process
- The `train` function fits a codebook and trains a logistic regression classifier on the BoVW histograms.
- The `test` function evaluates the classifier on the test set.

## Customization
- Modify `BOVW` initialization to change descriptors:
  ```python
  bovw = BOVW(detector_type="ORB", codebook_size=100)
  ```
- Add more parameters via `detector_kwargs` and `codebook_kwargs`.

## Results Table
Baseline performance from a previous edition, on a **different dataset** (MIT scenes).
Re-run the baseline on the cats dataset to get your own reference numbers:

| Local Descriptor Model | Accuracy Train  | Accuracy Test |
|------------------------|-----------------|---------------|
| SIFT                   | 0.334           | 0.313         |
| ORB                    | 0.22            | 0.171         |
| AKAZE                  | 0.2367          | 0.2032        |

## Future Improvements
- Implement other machine learning models (e.g., SVM) for classification.
- Experiment with different codebook sizes.
- Add support for dense feature extraction.
```
