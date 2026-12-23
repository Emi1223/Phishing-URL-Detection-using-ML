# Phishing URL Detection Using Machine Learning

This repository contains the source code and trained models developed for the research project *Comparative Analysis of Machine Learning Models for Phishing URL Detection Using Lexical and Structural Features*.

The main objective of this project is to compare different machine learning models for phishing URL detection using lexical and structural characteristics extracted directly from URLs.

Two feature configurations are implemented: one using 6 lexical features and another using 18 lexical and structural features. The same models and evaluation methodology are used in both configurations.

## Project Structure

```text
phishing-url-detection-ml/
│
├── src/
│   ├── generate_6_features.py
│   ├── generate_18_features.py
│   ├── evaluation.py
│   └── testing.py
│
├── models/
│   ├── 6_features/
│   └── 18_features/
│
├── requirements.txt
├── README.md
├── LICENSE
├── CITATION.cff
└── .gitignore
```

## Dataset

This project uses the [PhiUSIIL Phishing URL Dataset](https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset).

The original dataset is not included in this repository and must be downloaded separately.

The dataset must contain the following columns:

- `URL`: Original URL used for feature extraction.
- `label`: Class assigned to each URL.

The classification labels are:

- `0`: Phishing (malicious URL).
- `1`: Legitimate (benign URL).

## Requirements

- Python 3.14.5
- The dependencies listed in `requirements.txt`.

To install the required libraries, run:

```bash
py -3.14 -m pip install -r requirements.txt
```

## Usage

All scripts must be executed from the root directory of the repository.

### 1. Feature Extraction

The repository includes two scripts for extracting URL characteristics.

**6 Features**

```bash
python src/generate_6_features.py --input "path/to/PhiUSIIL_Phishing_URL_Dataset.zip"
```

**18 Features**

```bash
python src/generate_18_features.py --input "path/to/PhiUSIIL_Phishing_URL_Dataset.zip"
```

Both scripts generate a processed CSV file inside the `processed_data/` directory.

### 2. Model Evaluation

The evaluation script trains five machine learning models using the selected feature configuration.

The models are:

- Logistic Regression
- Decision Tree
- Random Forest
- K-Nearest Neighbors (KNN)
- XGBoost

To evaluate the 6-feature configuration:

```bash
python src/evaluation.py --input processed_data/processed_6_features.csv --features 6
```

To evaluate the 18-feature configuration:

```bash
python src/evaluation.py --input processed_data/processed_18_features.csv --features 18
```

The trained models and the corresponding StandardScaler are automatically saved in their respective directories inside `models/`.

### 3. Model Testing

The testing script loads the previously saved models and evaluates their performance using the test set.

**6 Features**

```bash
python src/testing.py --input processed_data/processed_6_features.csv --features 6
```

**18 Features**

```bash
python src/testing.py --input processed_data/processed_18_features.csv --features 18
```

The evaluation and testing scripts use the same stratified 60/20/20 data partitioning strategy, with a fixed random state of 42.

The classification threshold is set to 0.75, and phishing URLs are treated as the positive class when calculating the evaluation metrics.

## Evaluation Metrics

The following metrics are calculated:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Training time (evaluation only).
- Inference time.

## Notes

- The original dataset must be downloaded separately.
- Processed datasets are generated locally and are not included in the repository.
- The `evaluation.py` script must be executed before `testing.py` to generate the trained models and scaler.
- The same processed dataset must be used for both evaluation and testing to preserve the original data partitioning.
- The saved models are separated according to their feature configuration.

## License

This project is distributed under the license specified in the `LICENSE` file.
