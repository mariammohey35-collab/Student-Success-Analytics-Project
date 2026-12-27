# Student Success Analytics
## AIE323 – Data Mining Project

### Project Overview
This project analyzes student engagement and academic performance using the Open University Learning Analytics Dataset (OULAD).

The main goal is to identify students who may be at risk of failing before the final examination using data mining techniques.

### Project Structure
- `src/`: Python source code for all project stages.
- `data/raw/`: Original OULAD dataset.
- `data/processed/`: Cleaned and processed datasets.
- `outputs/`: Generated figures, tables, and results.
- `run_project.ipynb`: Project notebook.
- `config.py`: Project configuration.
- `requirements.txt`: Required Python libraries.

### Requirements
- Python 3.12
- Visual Studio Code
- Python extension for VS Code

### Installation

Open the project folder in VS Code and run:

```bash
python -m venv .venv
```

Activate the environment on Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install the required libraries:

```bash
python -m pip install -r requirements.txt
```

### Run the Project

Run the scripts in the following order:

```bash
python src/01_prepare_data.py
python src/02_clean_integrate.py
python src/03_eda_outliers.py
python src/04_scale_reduce.py
python src/05_kmeans.py
python src/06_apriori.py
python src/07_decision_tree.py
```

Alternatively, open `run_project.ipynb`, select the `.venv` Python kernel, and run all cells from top to bottom.

### Dataset
Open University Learning Analytics Dataset (OULAD).

Official dataset:
https://research.stem.open.ac.uk/ouanalyse/open-dataset-more/

### Prediction Setup
- Prediction cutoff: Day 60.
- The project uses information available up to the prediction cutoff.
- `final_result` is used as the target, not as a model input feature.

### Main Techniques
- Data Cleaning and Integration
- Exploratory Data Analysis
- Outlier Detection
- Feature Scaling
- Feature Selection
- Principal Component Analysis (PCA)
- K-Means Clustering
- Apriori Association Rules
- Decision Tree Classification

### Important Note
The project uses online LMS activity as an engagement indicator. The dataset does not provide direct attendance or survey information.