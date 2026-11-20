# AI-Based Predictive Maintenance with Limited Failure Data


## Project Overview

The **AI-Based Predictive Maintenance System** is a machine learning project designed to predict the Remaining Useful Life (RUL) of aircraft engines using historical sensor measurements.

The project uses the NASA C-MAPSS FD001 dataset to train and evaluate machine learning models. Its main objective is to estimate how many operational cycles remain before an engine reaches its end-of-life condition.

The project focuses on predictive performance, model comparison, limited training-data experiments, bias correction, and engine-level error analysis.

## Objectives

- Develop a machine learning-based predictive maintenance system.
- Predict Remaining Useful Life (RUL) using engine sensor data.
- Compare Random Forest and Extra Trees regression models.
- Evaluate model performance using MAE, RMSE, and NASA Score.
- Investigate model performance when training data is limited.
- Analyze prediction errors across individual engines.
- Explore bias correction and other techniques to improve prediction accuracy.

## Dataset

This project uses the **NASA C-MAPSS FD001 dataset**.

C-MAPSS (Commercial Modular Aero-Propulsion System Simulation) contains simulated aircraft engine run-to-failure data.

The dataset includes:

- Engine operational cycles.
- Engine operating settings.
- Multiple sensor measurements.
- Training data containing complete engine degradation histories.
- Test data containing partial engine histories.
- Actual RUL values for evaluating test predictions.

### Dataset Characteristics

| Feature | Description |
|---|---|
| Dataset | NASA C-MAPSS |
| Subset | FD001 |
| Data type | Multivariate time-series |
| Prediction target | Remaining Useful Life |
| Application | Predictive Maintenance |

**Dataset source:** [NASA C-MAPSS dataset on Zenodo](https://doi.org/10.5281/zenodo.15346912)

Download the dataset and place the required files inside `data/raw/`:

- `train_FD001.txt`
- `test_FD001.txt`
- `RUL_FD001.txt`

The raw dataset files are not included in this GitHub repository.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Streamlit
- Joblib

## Machine Learning Models

### 1. Random Forest Regressor

Random Forest is an ensemble learning algorithm that combines multiple decision trees to produce a final prediction.

It helps capture nonlinear relationships between engine sensor measurements and remaining useful life.

### 2. Extra Trees Regressor

Extra Trees (Extremely Randomized Trees) is another ensemble learning algorithm. It introduces additional randomness during tree construction and combines predictions from multiple trees.

It is evaluated to determine whether it provides better RUL prediction performance than Random Forest.

## Methodology

The project follows a structured machine learning workflow.

1. **Data Loading:** Load the NASA C-MAPSS FD001 dataset.
2. **Data Preprocessing:** Organize engine cycles, sensor measurements, and operating settings.
3. **Feature Engineering:** Prepare input features and RUL targets.
4. **Model Training:** Train Random Forest and Extra Trees regression models.
5. **Model Evaluation:** Evaluate predictions using official test data and RUL labels.
6. **Limited-Data Experiments:** Investigate model performance using different numbers of training engines.
7. **Error Analysis:** Examine prediction errors and performance across individual engines.

## Official Test Evaluation

Both models were trained on the FD001 training dataset and evaluated using the official test dataset, containing 100 unseen engines.

### Official Test Results

| Evaluation Metric | Random Forest | Extra Trees |
|---|---:|---:|
| MAE | 25.05 | **23.54** |
| RMSE | 33.96 | **31.98** |
| NASA Score | 48,627.96 | **28,214.11** |

### Performance Observations

- Extra Trees achieved a lower MAE than Random Forest.
- Extra Trees also achieved a lower RMSE.
- Extra Trees obtained a lower NASA Score.
- Extra Trees demonstrated better performance across all three reported metrics.

These results indicate that Extra Trees performed better than Random Forest in this FD001 official test evaluation.

## Limited Training Data Experiments

An important part of this project investigates how machine learning models perform when only a limited number of engine failure histories are available for training.

The experiments investigate four training-data sizes:

- 20 engines
- 40 engines
- 60 engines
- 80 engines

The evaluation uses:

- Three different group-based data splits.
- Five repeated engine-subset selections per training size and split.
- The same selected engine subsets for both models.
- MAE and RMSE for performance measurement.

This produces 60 training runs per model, or 120 model training runs in total.

### Random Forest vs Extra Trees

| Training Engines | Extra Trees MAE | Random Forest MAE |
|---:|---:|---:|
| 20 | **30.72** | 31.09 |
| 40 | **28.37** | 28.68 |
| 60 | **27.71** | 27.99 |
| 80 | **27.60** | 27.87 |

### RMSE Comparison

| Training Engines | Extra Trees RMSE | Random Forest RMSE |
|---:|---:|---:|
| 20 | **41.55** | 42.15 |
| 40 | **38.76** | 39.20 |
| 60 | **37.79** | 38.21 |
| 80 | **37.58** | 37.96 |

### MAE Comparison Graph

![MAE Comparison](reports/limited_data_mae_comparison.png)

### RMSE Comparison Graph

![RMSE Comparison](reports/limited_data_rmse_comparison.png)

### Model Stability Comparison

![Model Stability](reports/limited_data_stability_comparison.png)

### Experimental Findings

- Extra Trees achieved lower average MAE at all four training-data sizes.
- Extra Trees also achieved lower average RMSE at all four sizes.
- Both models improved as the number of training engines increased.
- Performance improvements became smaller between 60 and 80 training engines.
- Extra Trees showed slightly lower MAE standard deviation across the repeated runs.

These findings suggest that Extra Trees provided a modest but consistent advantage over Random Forest under the tested limited-data conditions.

## Per-Engine Evaluation

Overall metrics such as MAE and RMSE provide a general picture of model performance. However, they do not explain how well a model performs on every individual engine.

The per-engine evaluation experiment investigates prediction errors separately for different engines using group-based validation splits.

### Experimental Results

| Training Engines | Mean Equal-Engine MAE | Mean Equal-Engine RMSE |
|---:|---:|---:|
| 20 | 31.08 | 39.44 |
| 40 | 28.47 | 36.46 |
| 60 | 27.91 | 35.71 |
| 80 | 27.84 | 35.54 |

The results indicate that prediction performance generally improves with more training engines, while improvements become smaller at higher training-data sizes.

## Bias Correction Experiments

The project also investigates bias correction as a technique for improving RUL predictions.

The purpose is to examine whether systematic prediction errors can be reduced through post-processing.

The reported repeated-experiment results are:

| Metric | Before Correction | After Correction |
|---|---:|---:|
| MAE | 29.05 | 26.00 |
| RMSE | 37.64 | 31.23 |

### Observations

- MAE decreased after bias correction.
- RMSE also decreased.
- The results indicate improved prediction performance in the reported experiment.

## Engine-Level Error Analysis

Engine-level error analysis investigates prediction errors separately for different engines.

This helps identify:

- Engines with relatively high prediction errors.
- Differences in model performance across engine histories.
- Whether overall evaluation metrics hide difficult prediction cases.
- Areas where further model improvement may be useful.

## Evaluation Metrics

### Mean Absolute Error (MAE)

MAE measures the average absolute difference between actual and predicted RUL values. A lower MAE indicates more accurate predictions on average.

### Root Mean Squared Error (RMSE)

RMSE measures the square root of the average squared prediction error. It gives greater weight to larger prediction errors.

### NASA Score

The NASA scoring function evaluates prediction errors using an asymmetric penalty. Overestimating and underestimating RUL do not receive identical penalties.

A lower NASA Score indicates better performance under this scoring function.

## Project Structure

```text
Predictive-Maintenance-AI/
│
├── app.py
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
├── reports/
│   ├── official_test_results.csv
│   ├── official_test_predictions.csv
│   ├── limited_data_model_comparison_runs.csv
│   ├── limited_data_model_comparison_summary.csv
│   ├── limited_data_mae_comparison.png
│   ├── limited_data_rmse_comparison.png
│   └── limited_data_stability_comparison.png
│
├── src/
│   └── predictive_maintenance/
│       ├── prepare_data.py
│       ├── prepare_official_test.py
│       ├── evaluate_official_test.py
│       ├── per_engine_evaluation.py
│       ├── compare_limited_data_models.py
│       ├── plot_limited_data_comparison.py
│       └── ...
│
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/Basit366/Predictive-Maintenance-AI-Enhanced.git
```

### 2. Navigate to the Project Directory

```bash
cd Predictive-Maintenance-AI-Enhanced
```

### 3. Create a Virtual Environment

```bash
python -m venv .venv
```

### 4. Activate the Virtual Environment

For Windows:

```powershell
.venv\Scripts\activate
```

For macOS or Linux:

```bash
source .venv/bin/activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Prepare Training Data

```bash
$env:PYTHONPATH = "src"
python -m predictive_maintenance.prepare_data
```

### 7. Prepare Official Test Data

```bash
python -m predictive_maintenance.prepare_official_test
```

### 8. Run Official Test Evaluation

```bash
python -m predictive_maintenance.evaluate_official_test
```

### 9. Run Limited-Data Model Comparison

```bash
python -m predictive_maintenance.compare_limited_data_models
```

### 10. Generate Comparison Graphs

```bash
python -m predictive_maintenance.plot_limited_data_comparison
```

### 11. Run the Application

```bash
streamlit run app.py
```

The Streamlit application should open in your browser.

## Application

The project includes a Streamlit-based interface for interacting with the predictive maintenance workflow and viewing relevant model evaluation information.

The application is intended for model demonstration and evaluation using the project's available data and artifacts. It should not be interpreted as a live aircraft engine monitoring system.

## Future Improvements

Potential future development areas include:

- Exploring additional machine learning algorithms.
- Improving feature engineering.
- Investigating more advanced time-series models.
- Improving generalization under limited failure data.
- Expanding engine-level error analysis.
- Improving the Streamlit dashboard.
- Adding automated model evaluation and reporting.
- Developing a more comprehensive prediction pipeline.

## Limitations

- The project uses simulated NASA C-MAPSS engine data.
- Results on FD001 may not generalize to other C-MAPSS subsets or real-world aircraft engines.
- Prediction performance depends on training-data availability and quality.
- The system is a research and educational project, not a certified aviation maintenance solution.
- Model predictions should not be used as the sole basis for real-world maintenance decisions.

## Conclusion

This project demonstrates the application of machine learning techniques to aircraft engine Remaining Useful Life prediction.

By comparing Random Forest and Extra Trees, investigating limited training-data scenarios, exploring bias correction, and performing engine-level error analysis, the project provides a practical study of machine learning approaches for predictive maintenance.

The experimental results show that Extra Trees achieved better performance than Random Forest in the reported official test and limited-data comparisons.

## Author

**Basit Baig**

AI & Machine Learning | Software Engineering

GitHub: [Basit366](https://github.com/Basit366)

---

*This project is developed for academic and research purposes.*
