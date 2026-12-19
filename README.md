# Interpretable Breast Cancer Classification

An academic machine learning project developed for the **DLBDSME01 – Model Engineering** module at IU International University of Applied Sciences.

The project investigates interpretable machine learning approaches for classifying breast tumours as benign or malignant using numerical features extracted from fine-needle aspiration (FNA) images.

Three classification models are developed and compared:

1. Logistic Regression
2. Decision Tree Classifier
3. Explainable Boosting Machine (EBM)

The main objective is to achieve a test-set F1-score greater than 0.95 while maintaining interpretability and examining the features and classification errors associated with each model.

---

## 1. Project Overview

Breast cancer classification is a binary classification task in which a tumour is assigned to one of two categories:

- **Benign (B):** Non-malignant tumour.
- **Malignant (M):** Malignant tumour.

This project focuses on both predictive performance and model interpretability. In healthcare-related applications, understanding why a model produces a particular prediction is important for assessing its behaviour and communicating its results to domain experts.

The project follows the **CRISP-DM (Cross-Industry Standard Process for Data Mining)** methodology and covers data understanding, data preparation, exploratory analysis, model development, evaluation, interpretation, and a proposed deployment concept.

## 2. Dataset

The project uses the Breast Cancer Wisconsin (Diagnostic) dataset supplied for the case study.

The dataset is associated with the [UCI Machine Learning Repository – Breast Cancer Wisconsin (Diagnostic)](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic).

It contains 569 observations and 30 numerical predictive features. The measurements are computed from digitised fine-needle aspiration images and describe characteristics of cell nuclei.

The 30 predictive features are organised into three groups:

- **Mean features:** Mean values of the measured nuclear characteristics.
- **Standard error features:** Standard-error measurements.
- **Worst features:** Mean values of the three largest measurements for each characteristic.

The original dataset contains 33 columns, including an identification column, the diagnosis variable, 30 predictive features, and one entirely empty column.

### Dataset distribution

| Diagnosis | Observations | Percentage |
|---|---:|---:|
| Benign | 357 | 62.74% |
| Malignant | 212 | 37.26% |
| **Total** | **569** | **100%** |

### Data quality assessment

The initial data understanding notebook examines:

- Dataset dimensions and data types.
- Missing values and completely empty columns.
- Duplicate observations and unique identifiers.
- Descriptive statistics of the 30 predictive features.
- Feature distributions and potential outliers.
- Differences in feature distributions between diagnosis classes.
- Pearson correlations between numerical features.

No missing values were identified among the 30 predictive features, and no completely duplicated observations were detected. The entirely empty `Unnamed: 32` column and the identifier column were excluded from model development.

Potential outliers identified through the IQR method were examined rather than automatically removed.

## 3. Repository Structure

The project is organised into the following directory structure:

```text
breast-cancer-interpretable-model/
│
├── data/
│   └── raw/
│       └── data.csv
│
├── notebooks/
│   ├── 01_data_understanding.ipynb
│   └── 02_preparation_modelling_evaluation.ipynb
│
├── README.md
├── requirements.txt
└── .gitignore
```

### Directory description

| File or folder | Description |
|---|---|
| `data/raw/` | Contains the original CSV dataset used in the experiment. |
| `notebooks/` | Contains both Jupyter Notebooks for the complete workflow. |
| `01_data_understanding.ipynb` | Dataset inspection, data quality assessment, EDA, and visualisation. |
| `02_preparation_modelling_evaluation.ipynb` | Data preparation, model development, evaluation, feature importance, and error analysis. |
| `README.md` | Project description and setup instructions. |
| `requirements.txt` | Required Python libraries. |
| `.gitignore` | Specifies files and directories excluded from Git version control. |

## 4. Methodology

The project follows the CRISP-DM methodology.

### 4.1 Business Understanding

The objective is to develop an interpretable classification approach that can distinguish benign and malignant breast tumour cases. The intended outcome is a model that provides additional information to support clinical assessment rather than replacing professional judgement.

### 4.2 Data Understanding

The first notebook, `01_data_understanding.ipynb`, performs the initial examination of the dataset.

The analysis includes class distribution, descriptive statistics, histograms, IQR-based outlier detection, diagnosis-wise boxplots, and correlation analysis.

### 4.3 Data Preparation

The second notebook, `02_preparation_modelling_evaluation.ipynb`, performs the preparation required for classification.

The following operations are conducted:

- Removal of the `id` and `Unnamed: 32` columns.
- Encoding the target variable: benign = 0 and malignant = 1.
- Separation of predictors (`X`) and target (`y`).
- Stratified 80/20 training and testing split.
- Application of feature scaling within the Logistic Regression pipeline.

The resulting dataset partitions are:

| Partition | Observations | Benign | Malignant |
|---|---:|---:|---:|
| Training | 455 | 285 | 170 |
| Testing | 114 | 72 | 42 |

The split uses `random_state=42` to support reproducibility.

### 4.4 Model Development

Three interpretable classification approaches are developed.

**Logistic Regression**

A pipeline containing `StandardScaler` and `LogisticRegression` is used.

GridSearchCV is applied with five-fold stratified cross-validation. The search considers:

- `C`: [0.01, 0.1, 1, 10, 100]
- `l1_ratio`: [0, 1]

The model-selection metric is F1-score.

The selected configuration is `C=1` and `l1_ratio=0`, corresponding to L2 regularisation.

**Decision Tree Classifier**

A Decision Tree is developed to provide a rule-based classification approach.

GridSearchCV evaluates the following configurations:

- `max_depth`: [2, 3, 4, 5]
- `min_samples_leaf`: [2, 5, 10]
- `criterion`: ['gini', 'entropy']

Five-fold stratified cross-validation and F1-score are used for model selection.

The selected configuration uses entropy, a maximum depth of 4, and a minimum of 2 observations per leaf.

**Explainable Boosting Machine (EBM)**

An Explainable Boosting Machine from the InterpretML framework is included as a more advanced glassbox model.

The model is configured with:

- `interactions=0`
- `random_state=42`
- `n_jobs=-1`

Its performance is evaluated using five-fold cross-validation. The model is subsequently fitted on the complete training dataset, and its global explanation is examined.

Unlike the other two models, EBM is not subjected to the same grid-search optimisation procedure. This difference is considered when interpreting the comparative results.

## 5. Model Evaluation

The positive class is defined as malignant (`1`). Performance is assessed using accuracy, precision, recall, and F1-score.

### Cross-validation performance

| Model | Mean CV F1-score |
|---|---:|
| Logistic Regression | 0.9640 |
| Decision Tree | 0.9163 |
| EBM | 0.9702 ± 0.0094 |

For EBM, the five individual fold F1-scores are:

`[0.9697, 0.9706, 0.9552, 0.9706, 0.9851]`

### Test-set performance

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.9737 | 0.9756 | 0.9524 | **0.9639** |
| Decision Tree | 0.9298 | 1.0000 | 0.8095 | 0.8947 |
| EBM | 0.9737 | 1.0000 | 0.9286 | 0.9630 |

Both Logistic Regression and EBM achieved a test F1-score above the required threshold of 0.95.

Logistic Regression was selected as the preferred candidate in this experiment because it achieved the highest test F1-score and malignant-class recall. EBM produced similarly strong performance and remains an important alternative.

## 6. Feature Importance and Interpretability

Feature importance is investigated across all three classification models.

- Logistic Regression coefficients are examined to understand the direction and relative magnitude of feature relationships.
- Decision Tree feature importance is used to identify measurements contributing to the model's splitting decisions.
- EBM global feature importance is used to examine the relative contribution of individual features.

The analysis identifies differences in feature rankings across the three models. For example:

- Logistic Regression ranks `texture_worst` as its most important feature.
- Decision Tree ranks `perimeter_worst` highest.
- EBM ranks `area_se` highest.

Despite these differences, `texture_worst` and `area_se` appear among the five leading features across all three models.

The notebook also creates a combined feature-importance comparison containing all 30 features and their corresponding importance measures.

The numerical importance scores should be interpreted within each model because the three approaches use different feature-importance calculations.

## 7. Error Analysis

Confusion matrices are generated for the three models to examine their classification errors.

| Model | True negatives | False positives | False negatives | True positives |
|---|---:|---:|---:|---:|
| Logistic Regression | 71 | 1 | 2 | 40 |
| Decision Tree | 72 | 0 | 8 | 34 |
| EBM | 72 | 0 | 3 | 39 |

False negatives receive particular attention because they represent malignant observations incorrectly classified as benign.

The notebook also identifies individual misclassified observations and records their actual diagnosis, predicted diagnosis, error type, and estimated malignant-class probability.

Logistic Regression produced two false negatives and one false positive. EBM produced three false negatives, while the Decision Tree produced eight false negatives.

Some observations were misclassified by more than one model, indicating that certain cases were difficult for the evaluated approaches to distinguish.

## 8. Software and Dependencies

The notebooks were developed using Python **3.13.9** in a Jupyter-compatible environment.

The project uses the following libraries:

| Library | Purpose |
|---|---|
| NumPy | Numerical operations and array handling. |
| pandas | Data loading, tabular manipulation, and analysis. |
| Matplotlib | Data visualisation. |
| Seaborn | Statistical visualisation, including histograms, boxplots, and heatmaps. |
| scikit-learn | Data preparation, scaling, classification, cross-validation, hyperparameter tuning, and evaluation. |
| InterpretML | Explainable Boosting Machine and global model explanations. |
| Jupyter | Interactive notebook environment. |
| IPykernel | Python kernel integration. |

All required dependencies are listed in `requirements.txt`.

## 9. Installation and Setup

### Prerequisites

- Python 3.13.x
- Visual Studio Code or another Jupyter-compatible environment
- Git
- The repository files

### Step 1: Clone the repository

Open a terminal and execute:

```bash
git clone https://github.com/YOUR_USERNAME/breast-cancer-interpretable-model.git
```

Navigate to the project directory:

```bash
cd breast-cancer-interpretable-model
```

Replace `YOUR_USERNAME` with your GitHub username.

### Step 2: Create a virtual environment

Create an isolated Python environment:

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

For Windows Command Prompt:

```cmd
.venv\Scripts\activate.bat
```

For macOS or Linux:

```bash
source .venv/bin/activate
```

### Step 3: Install the dependencies

Upgrade pip:

```bash
python -m pip install --upgrade pip
```

Install the packages:

```bash
python -m pip install -r requirements.txt
```

### Step 4: Register the Jupyter kernel

```bash
python -m ipykernel install --user --name breast-cancer-env --display-name "Python (Breast Cancer Project)"
```

### Step 5: Open the project in Visual Studio Code

1. Open Visual Studio Code.
2. Select **File → Open Folder**.
3. Open the `breast-cancer-interpretable-model` folder.
4. Open `notebooks/01_data_understanding.ipynb`.
5. Select the **Python (Breast Cancer Project)** kernel.
6. Execute the notebook cells sequentially.
7. Repeat the process for `02_preparation_modelling_evaluation.ipynb`.

### Dataset location

The notebooks expect the dataset at:

```text
data/raw/data.csv
```

Place the supplied CSV file in this directory and use the filename `data.csv`.

For consistent execution in different working directories, the dataset-loading cell in the second notebook uses a relative-path fallback, as described in the repository setup.

## 10. Reproducing the Experiment

To reproduce the experiment:

1. Clone or download the repository.
2. Install the dependencies in a virtual environment.
3. Place the dataset in `data/raw/data.csv`.
4. Execute `01_data_understanding.ipynb` from beginning to end.
5. Execute `02_preparation_modelling_evaluation.ipynb` from beginning to end.

The first notebook performs the data audit and exploratory analysis. The second notebook prepares the data, trains the candidate models, performs cross-validation, examines feature importance, evaluates test-set performance, and conducts error analysis.

The models are fitted when the second notebook is executed. The current notebooks do not export trained models as separate `.pkl` or `.joblib` files.

The visualisations and displayed results are embedded in the saved Jupyter Notebooks. They are not automatically exported as separate image files.

## 11. Limitations

This project is an academic machine learning experiment and has several limitations:

- The experiment uses a single dataset containing 569 observations.
- The test set contains 114 observations, including 42 malignant cases.
- The test-set results were used to compare and select the preferred candidate; independent external validation is therefore necessary.
- Logistic Regression and Decision Tree underwent grid-search optimisation, whereas EBM was evaluated with a default configuration apart from disabling interactions.
- No probability calibration analysis was performed.
- The experiment uses numerical measurements already extracted from FNA images; image processing and feature extraction were not implemented.
- The models have not undergone clinical validation and should not be used for medical diagnosis.

The selected model is considered a research prototype for a proposed decision-support application. Real-world implementation would require independent validation, clinical oversight, privacy safeguards, and further regulatory assessment.

## 12. Disclaimer

This repository is an academic project developed for educational and research purposes.

The classification models are not clinically validated and are not intended for autonomous medical diagnosis or medical decision-making. All reported results must be interpreted within the limitations of the dataset and experimental design.
