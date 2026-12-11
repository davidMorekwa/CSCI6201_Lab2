# Predicting California House Values: Linear Regression versus Random Forest

CSCI 6201 Software Fundamentals, Final Project (The George Washington University, Fall 2026)

## Project Goal

We predict the median house value of California districts and compare a simple model (Linear Regression) with a more flexible one (Random Forest). We also study where Linear Regression makes its biggest mistakes.

**Research questions**

1. **RQ1:** How much more accurately does a Random Forest predict median house values than Linear Regression and a simple baseline?
2. **RQ2:** Where does Linear Regression make its largest errors, and do engineered features reduce them?

The full write-up is in the report: [CSCI6201_Final_Report.pdf](CSCI6201_Final_Report.pdf)

## Team Members

- **Yehowashidaa Ashong-Kotei:** shared evaluation code, baseline and Linear Regression, RQ2 analysis, figures and report
- **David Morekwa:** data loading, exploratory visualizations, Random Forest (tuning and evaluation), single-command pipeline (`main.py`)

## Dataset

**California Housing** from scikit-learn (Real World Datasets), loaded with `fetch_california_housing`.

- 20,640 districts from the 1990 US Census
- 8 features: median income, house age, average rooms, average bedrooms, population, average occupancy, latitude and longitude
- Target: `MedHouseVal`, the median house value (in units of $100,000)
- No missing values
- House values are capped at $500,000 (965 districts). We kept these districts and discuss the cap as a limitation in the report.

## How to Run

Install the packages, then run everything with one command from the project folder:

```
pip install -r requirements.txt
python main.py     # runs the whole project in order
python test.py     # unit tests
```

`main.py` runs each step in order and prints its results:

1. Load the dataset
2. Exploratory analysis (statistics, correlations)
3. Visualizations (geographic scatter plot, histogram)
4. Models: Lab 2 Linear Regression, baseline and Linear Regression with cross-validation (RQ1), tuned Random Forest (RQ1, takes a few minutes), and the RQ2 analysis

The dataset downloads automatically the first time. Charts are saved in `figures/` and tables in `results/`.

All models use the same 80/20 train/test split (`random_state=42`), so their results can be compared fairly.

## Files

| File | What it does |
|------|--------------|
| `load.py` | Loads the California Housing dataset |
| `explore.py` | Exploratory analysis: shape, statistics, missing values, correlations |
| `visualize.py` | Geographic scatter plot and histogram of house values |
| `model.py` | Splits the data 80/20 and trains the Lab 2 Linear Regression |
| `main.py` | Runs the whole project in order: load, explore, visualize, all models and the RQ2 analysis |
| `evaluate.py` | Shared evaluation tools: data split, MAE, MSE, RMSE, R² and 5-fold cross-validation |
| `linear_models.py` | Baseline (predicts the average) and Linear Regression, with results and coefficients |
| `model_random_forest.py` | Tunes a Random Forest with randomized search, then trains the best version |
| `evaluate_random_forest.py` | Evaluates the tuned Random Forest and draws its prediction and error charts |
| `rq2_analysis.py` | RQ2 analysis: correlation heatmap, error map, errors by price range, engineered features |
| `test.py` | Unit tests for the helper functions and dataset loading |
| `figures/` | Saved charts used in the report |
| `results/` | Saved result tables (CSV and text) |
| `dataset_info.txt` | Short description of the dataset |
| `CSCI6201_Final_Report.pdf` | Final report |

## Main Results

Test-set results on 4,128 districts (MAE in $100,000s):

| Model | MAE | R² |
|-------|-----|----|
| Baseline (predicts the average) | 0.906 | 0.000 |
| Linear Regression | 0.533 | 0.576 |
| Linear Regression + engineered features | 0.535 | 0.575 |
| Random Forest (default) | 0.328 | 0.805 |
| Random Forest (tuned) | 0.322 | 0.814 |

- **RQ1:** Random Forest cuts Linear Regression's average error by about 38%.
- **RQ2:** Linear Regression undervalues coastal and expensive districts and overvalues inland ones. Its errors are largest for districts at the $500,000 cap. Adding distance-to-city and other engineered features did not help.
- **Main surprise:** latitude and longitude barely correlate with house value, yet location drives Linear Regression's biggest errors. Random Forest can combine location with other features; Linear Regression cannot.

## Tools

Python, pandas, NumPy, scikit-learn and Matplotlib. Code was run in Google Colab.
