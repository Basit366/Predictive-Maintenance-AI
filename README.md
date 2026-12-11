# AI-Based Predictive Maintenance with Limited Failure Data

Remaining Useful Life (RUL) prediction for turbofan engines using machine learning on the NASA C-MAPSS dataset (FD001), with a focus on how well models perform when only a few run-to-failure histories are available.

**Final Year Project** | Department of Software Engineering | Quaid-e-Awam University of Engineering, Science & Technology (QUEST), Nawabshah

| | |
|---|---|

---

## Project Overview

This project predicts the Remaining Useful Life (RUL) of aircraft engines from historical sensor measurements, in other words, how many operating cycles an engine has left before it reaches its end-of-life condition.

It uses the NASA C-MAPSS FD001 dataset to train and evaluate machine learning models. The work covers model comparison, limited training-data experiments, feature importance and its stability, per-engine error analysis, bias correction, and a Streamlit dashboard.

## Objectives

- Develop a machine learning-based predictive maintenance system.
- Predict RUL from engine sensor data.
- Compare Ridge, Random Forest, Extra Trees and HistGradientBoosting models (plus an optional GRU).
- Evaluate models with MAE, RMSE and the NASA Score.
- Study model performance when training data is limited (20, 40, 60 and 80 engines).
- Analyze prediction errors across individual engines.
- Investigate feature importance and its stability across data splits.
- Explore bias correction of predictions.

## Dataset

**NASA C-MAPSS FD001**: simulated aircraft engine run-to-failure data (Commercial Modular Aero-Propulsion System Simulation).

- 100 training engines with complete degradation histories
- 100 test engines with partial histories, plus their true RUL values
- Engine operating settings and 21 sensor measurements per cycle
- Single operating condition

| Feature | Description |
|---|---|
| Dataset | NASA C-MAPSS |
| Subset | FD001 |
| Data type | Multivariate time series |
| Prediction target | Remaining Useful Life |
| Application | Predictive Maintenance |

**Source:** [NASA C-MAPSS dataset on Zenodo](https://doi.org/10.5281/zenodo.15346912)

Download the dataset and place these files in `data/raw/`:

- `train_FD001.txt`
- `test_FD001.txt`
- `RUL_FD001.txt`

The raw dataset files are not included in this repository.

## Technologies Used

Python, Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn, Streamlit, Joblib, PyTorch (optional, for the GRU model)

## Machine Learning Models

| Model | Description |
|---|---|
| Ridge Regression | Linear baseline |
| Random Forest | Ensemble of decision trees; captures nonlinear sensor-to-RUL relationships |
| Extra Trees | Extremely randomized trees; adds randomness during tree construction |
| HistGradientBoosting | Gradient-boosted trees |
| GRU (optional) | Recurrent neural network for sequence data |

## Methodology

1. **Data loading:** load NASA C-MAPSS FD001.
2. **Target:** piece-wise linear RUL, capped at 125 cycles.
3. **Feature engineering:** for each sensor, a 30-cycle rolling mean, a 30-cycle rolling standard deviation and the change over the last 10 cycles.
4. **Model training:** train Ridge, Random Forest, Extra Trees and HistGradientBoosting (GRU optional).
5. **Evaluation:** one protocol for all models: prediction at the last observed cycle of each of the 100 official test engines.
6. **Limited-data experiments:** same engine subsets for every model, with a Wilcoxon significance test against Random Forest.
7. **Feature importance and stability analysis:** permutation importance, repeated over several random seeds.
8. **Error analysis:** per-engine and engine-level analysis of prediction errors.

## Official Test Results

Evaluation on the 100 official FD001 test engines (RUL cap = 125). Source: `reports/official_test_results.csv`.

| Model                | MAE       | RMSE      | NASA Score |
| -------------------- | --------: | --------: | ---------: |
| Ridge (baseline)     | 15.00     | 18.69     | 582.61     |
| Random Forest        | 13.36     | 17.08     | 439.55     |
| **Extra Trees**      | **11.83** | **15.97** | **385.92** |
| HistGradientBoosting | 12.08     | 16.19     | 456.81     |

- Extra Trees obtained the lowest MAE, RMSE and NASA Score.
- Its advantage over Random Forest remained under limited training data (20 to 80 engines), see `reports/limited_data_summary.csv` and `reports/significance_vs_randomforest.csv`.
- The Ridge baseline is only about 2.7 RMSE points behind, which shows that the rolling-window features account for a large part of the accuracy.

![Official test RMSE per model](reports/official_rmse.png)

![Extra Trees predicted vs actual RUL](reports/pred_vs_actual.png)

## Additional Experiments: Random Forest vs Extra Trees

The experiments below compare Random Forest and Extra Trees with the raw RUL target and single-cycle sensor features. Their numbers are therefore not directly comparable with the table above.

### Official Test Results (raw RUL target)

| Evaluation Metric | Random Forest | Extra Trees |
|---|---:|---:|
| MAE | 25.05 | **23.54** |
| RMSE | 33.96 | **31.98** |
| NASA Score | 48,627.96 | **28,214.11** |

Extra Trees performed better than Random Forest on all three metrics.

### Limited Training Data Experiments

These experiments study how the models perform when only a few engine failure histories are available. They use training sizes of 20, 40, 60 and 80 engines, with:

- Three different group-based data splits
- Five repeated engine-subset selections per training size and split
- The same selected engine subsets for both models
- MAE and RMSE for measurement

This gives 60 training runs per model, 120 in total.

**MAE**

| Training Engines | Extra Trees MAE | Random Forest MAE |
|---:|---:|---:|
| 20 | **30.72** | 31.09 |
| 40 | **28.37** | 28.68 |
| 60 | **27.71** | 27.99 |
| 80 | **27.60** | 27.87 |

**RMSE**

| Training Engines | Extra Trees RMSE | Random Forest RMSE |
|---:|---:|---:|
| 20 | **41.55** | 42.15 |
| 40 | **38.76** | 39.20 |
| 60 | **37.79** | 38.21 |
| 80 | **37.58** | 37.96 |

#### MAE Comparison Graph

![MAE Comparison](reports/limited_data_mae_comparison.png)

#### RMSE Comparison Graph

![RMSE Comparison](reports/limited_data_rmse_comparison.png)

#### Model Stability Comparison

![Model Stability](reports/limited_data_stability_comparison.png)

**Findings**

- Extra Trees had lower average MAE and RMSE at all four training sizes.
- Both models got better as the number of training engines increased.
- The gain became smaller between 60 and 80 training engines.
- Extra Trees showed slightly lower MAE standard deviation across the repeated runs.

Extra Trees therefore showed a modest but consistent advantage over Random Forest in the tested limited-data conditions.

### Feature Importance Analysis

Permutation importance was used to find which sensor measurements contribute most to RUL prediction.

**Setup:** Random Forest and Extra Trees, FD001, GroupShuffleSplit (80/20), random seed 42, 5 permutation repeats, negative MAE as the metric.

**Key findings**

- Sensor 9 and Sensor 11 showed particularly high permutation importance in both models.
- The models differed in the importance they gave to other sensors.

Permutation importance is the increase in prediction error when a feature is shuffled. A high value means a high predictive contribution in this experiment, not causation.

![Feature Importance Model Comparison](reports/permutation_feature_importance.png)

### Feature Importance Stability Analysis

To check whether important features stay the same across different splits, permutation importance was repeated for both models across three random seeds.

| Parameter | Configuration |
|---|---|
| Models | Random Forest and Extra Trees |
| Dataset | NASA C-MAPSS FD001 |
| Validation strategy | GroupShuffleSplit |
| Training/validation split | 80/20 |
| Random seeds | 42, 123, 2026 |
| Permutation repeats | 5 |
| Evaluation metric | Negative Mean Absolute Error |
| Total model runs | 6 |

**Random Forest, top features**

| Feature | Mean Importance | Std Importance | Rank |
|---|---:|---:|---:|
| sensor_9 | 7.7893 | 1.0905 | 1 |
| sensor_11 | 7.4466 | 0.5066 | 2 |
| sensor_14 | 1.7038 | 0.0606 | 3 |
| sensor_4 | 1.6118 | 0.2702 | 4 |
| sensor_12 | 1.1743 | 0.2531 | 5 |

**Extra Trees, top features**

| Feature | Mean Importance | Std Importance | Rank |
|---|---:|---:|---:|
| sensor_9 | 4.2840 | 0.8709 | 1 |
| sensor_11 | 3.8848 | 0.5727 | 2 |
| sensor_4 | 1.6783 | 0.2487 | 4 |
| sensor_12 | 1.6367 | 0.3682 | 5 |
| sensor_7 | 1.0371 | 0.3478 | 6 |

**Findings**

- Sensor 9 ranked first and Sensor 11 ranked second in both models.
- Other rankings differed between the models.
- A lower standard deviation means more consistent importance across the splits.

The stability results are descriptive and based on three splits; they do not prove statistical significance.

![Feature Importance Stability Comparison](reports/feature_importance_stability_comparison.png)

![Feature Importance Stability Standard Deviation](reports/feature_importance_stability_std.png)

![Top 10 Feature Ranking](reports/feature_importance_top10_ranking.png)

**Generated reports**

- `reports/permutation_feature_importance.csv`
- `reports/feature_importance_model_comparison.csv`
- `reports/feature_importance_stability_runs.csv`
- `reports/feature_importance_stability_summary.csv`

### Per-Engine Evaluation

Overall MAE and RMSE do not show how a model does on each individual engine, so errors were also computed per engine using group-based validation splits.

| Training Engines | Mean Equal-Engine MAE | Mean Equal-Engine RMSE |
|---:|---:|---:|
| 20 | 31.08 | 39.44 |
| 40 | 28.47 | 36.46 |
| 60 | 27.91 | 35.71 |
| 80 | 27.84 | 35.54 |

Prediction error falls as more training engines are used, with smaller gains at higher training sizes.

### Engine-Level Error Analysis

Engine-level analysis helps find:

- Engines with relatively high prediction errors
- Differences in model performance across engine histories
- Difficult cases that overall metrics can hide

### Bias Correction Experiments

Bias correction was tested as a post-processing step to reduce systematic prediction errors.

| Metric | Before Correction | After Correction |
|---|---:|---:|
| MAE | 29.05 | 26.00 |
| RMSE | 37.64 | 31.23 |

Both errors were lower after correction in this repeated experiment. These results are separate from the official test evaluation.

## Evaluation Metrics

- **MAE (Mean Absolute Error):** average absolute difference between actual and predicted RUL. Lower is better.
- **RMSE (Root Mean Squared Error):** square root of the average squared error. It gives more weight to large errors.
- **NASA Score:** asymmetric penalty; overestimating and underestimating RUL are not penalized equally (late predictions cost more). Lower is better.

## Dashboard

The Streamlit app (`app.py`) simulates live engine monitoring: choose an engine and a cycle, then view the predicted RUL against the actual RUL along with a health status.

It is a demonstration and evaluation tool built on the project data. It is not a live aircraft engine monitoring system.

## Project Structure

```text
Predictive-Maintenance-AI/
│
├── app.py
├── data/
│   ├── raw/
│   └── processed/
├── models/
├── reports/
│   ├── official_test_results.csv
│   ├── limited_data_summary.csv
│   ├── significance_vs_randomforest.csv
│   ├── limited_data_mae_comparison.png
│   ├── limited_data_rmse_comparison.png
│   ├── limited_data_stability_comparison.png
│   ├── permutation_feature_importance.png
│   ├── feature_importance_stability_comparison.png
│   ├── feature_importance_stability_std.png
│   └── feature_importance_top10_ranking.png
├── src/predictive_maintenance/
│   ├── data.py
│   ├── run_experiments.py
│   ├── lstm_model.py
│   ├── prepare_data.py
│   ├── prepare_official_test.py
│   ├── evaluate_official_test.py
│   ├── per_engine_evaluation.py
│   ├── compare_limited_data_models.py
│   ├── plot_limited_data_comparison.py
│   ├── feature_importance.py
│   ├── compare_feature_importance.py
│   ├── feature_importance_stability.py
│   ├── plot_feature_importance_stability.py
│   └── ...
├── tests/
│   └── make_synthetic.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation and Setup

**1. Clone the repository**

```bash
git clone https://github.com/Basit366/Predictive-Maintenance-AI.git
cd Predictive-Maintenance-AI
```

**2. Create and activate a virtual environment**

```bash
python -m venv .venv
```

Windows: `.venv\Scripts\activate`  |  macOS/Linux: `source .venv/bin/activate`

**3. Install dependencies**

```bash
pip install -r requirements.txt
```

**4. Add the data** to `data/raw/` (see the Dataset section).

**5. Run the main experiments**

```powershell
$env:PYTHONPATH = "src"        # Linux/macOS: export PYTHONPATH=src
python -m predictive_maintenance.run_experiments
```

This writes the result tables and plots to `reports/` and saves the best model to `models/best_model.joblib`.

**6. Optional: GRU model** (needs PyTorch)

```powershell
python -m predictive_maintenance.lstm_model
python -m predictive_maintenance.lstm_model --n-engines 40
```

**7. Optional: additional experiments**

```powershell
python -m predictive_maintenance.prepare_data
python -m predictive_maintenance.prepare_official_test
python -m predictive_maintenance.evaluate_official_test
python -m predictive_maintenance.compare_limited_data_models
python -m predictive_maintenance.plot_limited_data_comparison
python -m predictive_maintenance.compare_feature_importance
python -m predictive_maintenance.feature_importance_stability
python -m predictive_maintenance.plot_feature_importance_stability
```

**8. Run the dashboard**

```bash
streamlit run app.py
```

`tests/make_synthetic.py` creates fake data in C-MAPSS format for a quick smoke test without the real dataset.

## Limitations

- The project uses simulated NASA C-MAPSS data with a single operating condition (FD001).
- Results may not generalize to other C-MAPSS subsets or to real aircraft engines.
- `CONSTANT_FD001` in `data.py` is specific to FD001.
- Prediction performance depends on the amount and quality of training data.
- Feature importance shows predictive contribution, not causation.
- This is a research and educational project, not a certified aviation maintenance solution, and its predictions should not be the sole basis for real maintenance decisions.

## Future Work

- Extend the experiments to FD002, FD003 and FD004
- Evaluate GRU/LSTM models under limited data
- Expand engine-level error analysis
- Add alerts and more views to the dashboard
- Add automated evaluation and reporting

## Conclusion

This project applies machine learning to aircraft engine RUL prediction. It compares several models, studies limited training-data scenarios, analyzes feature importance and its stability, examines per-engine errors and tests bias correction.

Extra Trees gave the lowest error in the official test evaluation and in the limited-data comparisons, and sensors 9 and 11 were the most influential features across the evaluated splits.

## Author

**Basit Baig**: AI & Machine Learning | Software Engineering

GitHub: [Basit366](https://github.com/Basit366)

---

*This project is developed for academic and research purposes.*
