# AI-Based Predictive Maintenance with Limited Failure Data

**Developed by Basit Baig**

## Project Overview

The **AI-Based Predictive Maintenance System** is a machine learning project designed to predict the Remaining Useful Life (RUL) of aircraft engines using historical sensor measurements.

The project uses the NASA C-MAPSS FD001 dataset to train and evaluate machine learning models. Its main objective is to estimate how many operational cycles remain before an engine reaches its end-of-life condition.

The project focuses on evaluating predictive performance, comparing machine learning algorithms, investigating limited failure-data scenarios, and analyzing prediction errors at the individual engine level.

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

### Dataset characteristics

| Feature | Description |
|---|---|
| Dataset | NASA C-MAPSS |
| Subset | FD001 |
| Data type | Multivariate time-series |
| Prediction target | Remaining Useful Life |
| Application | Predictive Maintenance |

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

The project investigates and compares two tree-based regression algorithms.

### 1. Random Forest Regressor

Random Forest is an ensemble learning algorithm that combines multiple decision trees to produce a final prediction.

It helps capture nonlinear relationships between engine sensor measurements and remaining useful life.

### 2. Extra Trees Regressor

Extra Trees (Extremely Randomized Trees) is another ensemble learning algorithm. It introduces additional randomness during tree construction and combines predictions from multiple trees.

It is evaluated to determine whether it provides better RUL prediction performance than Random Forest.

## Methodology

The project follows a structured machine learning workflow.

### 1. Data Loading

The NASA C-MAPSS FD001 dataset is loaded and organized for further processing.

### 2. Data Preprocessing

The data is prepared for machine learning by handling:

- Engine operational cycles.
- Sensor measurements.
- Operating settings.
- Input features and prediction targets.

### 3. Feature Engineering

Relevant features are prepared from engine operating and sensor information to help models learn degradation patterns.

### 4. Model Training

Random Forest and Extra Trees regression models are trained using the prepared training data.

### 5. Model Evaluation

The trained models are evaluated using the official test data and corresponding RUL labels.

### 6. Error Analysis

Prediction errors are investigated to understand model performance beyond overall evaluation metrics, including engine-level error patterns.

## Model Performance

The following results represent the reported evaluation results for the two baseline models.

| Evaluation Metric | Random Forest | Extra Trees |
|---|---:|---:|
| MAE | 25.05 | 23.54 |
| RMSE | 33.96 | 31.98 |
| NASA Score | 48,627.96 | 28,214.11 |

### Performance Observations

- Extra Trees achieved a lower MAE than Random Forest.
- Extra Trees also achieved a lower RMSE.
- Extra Trees obtained a lower NASA Score.
- These results indicate better overall performance for Extra Trees in the reported evaluation.

## Limited Failure Data Experiments

An important part of this project investigates how machine learning models perform when only a limited number of engine failure histories are available for training.

The experiments investigate different training-data sizes:

- 20 engines
- 40 engines
- 60 engines
- 80 engines

The experimental evaluation uses repeated runs to investigate the consistency of model performance under different data-availability conditions.

The experimental design includes multiple data splits and repeated trials to reduce dependence on a single random split.

### Purpose

These experiments help investigate:

- How training-data availability affects RUL prediction.
- Whether models remain reliable with fewer failure examples.
- How prediction errors change across different training-data sizes.
- The consistency of results across repeated experiments.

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
- The results indicate that bias correction improved the reported prediction performance.

## Engine-Level Error Analysis

Overall metrics such as MAE and RMSE provide a general picture of model performance. However, they do not explain how well a model performs on every individual engine.

Engine-level error analysis investigates prediction errors separately for different engines.

This helps identify:

- Engines with relatively high prediction errors.
- Differences in model performance across engine histories.
- Whether overall evaluation metrics hide difficult prediction cases.
- Areas where further model improvement may be useful.

## Evaluation Metrics

### Mean Absolute Error (MAE)

MAE measures the average absolute difference between actual and predicted RUL values.

A lower MAE indicates more accurate predictions on average.

### Root Mean Squared Error (RMSE)

RMSE measures the square root of the average squared prediction error.

It gives greater weight to larger prediction errors.

### NASA Score

The NASA scoring function evaluates prediction errors using an asymmetric penalty. Overestimating and underestimating RUL do not receive identical penalties.

A lower NASA Score indicates better performance under this scoring function.

## Project Structure

The repository is organized into separate components for data processing, model development, analysis, and application functionality.

```text
Predictive-Maintenance-AI/
│
├── app.py
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│
├── notebooks/
│
├── reports/
│
├── src/
│   └── predictive_maintenance/
│       ├── engine_error_analysis.py
│       └── ...
│
├── requirements.txt
├── README.md
└── .gitignore
```

*Note: The structure above is a guide. Keep it aligned with the actual folders and files in the repository.*

## Installation and Setup

Follow these steps to run the project locally.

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

### 6. Run the Application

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

By comparing Random Forest and Extra Trees, investigating limited failure-data scenarios, exploring bias correction, and performing engine-level error analysis, the project provides a practical study of machine learning approaches for predictive maintenance.

The results highlight the importance of model evaluation, data availability, and detailed error analysis when developing reliable predictive maintenance systems.

## Author

**Basit Baig**

AI & Machine Learning | Software Engineering

GitHub: [Basit366](https://github.com/Basit366)

---

*This project is developed for academic and research purposes.*