"""
rq2_analysis.py
Research Question 2: Where does Linear Regression make its largest errors,
and do new features reduce them?

It also creates the feature-relationship and error figures the lecturer asked for.

Run with:   python rq2_analysis.py

Figures saved in figures/:
  1. feature-correlation-heatmap.png   how features relate to each other and to price
  2. income-vs-value.png               the strongest relationship: income vs price
  3. linear-error-map.png              where Linear Regression is wrong, on the map
  4. error-by-price-range.png          average error for cheap to capped districts
  5. feature-engineering-comparison.png  Linear Regression before vs after new features
Tables saved in results/:
  error_by_price_range.csv, feature_engineering_results.csv
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split

from load import load_dataset
from evaluate import (
    split_data,
    evaluate_predictions,
    TEST_SIZE,
    RANDOM_STATE,
    RESULTS_DIR,
    FIGURES_DIR,
)

# Locations of the two biggest cities (latitude, longitude)
SAN_FRANCISCO = (37.77, -122.42)
LOS_ANGELES = (34.05, -118.24)


# ---------------------------------------------------------------------------
# Figure 1: correlation heatmap
# ---------------------------------------------------------------------------
def plot_correlation_heatmap(df):
    """
    Colour-coded table of correlations between every pair of columns.
    Red = move together, blue = move in opposite directions, white = no link.
    """
    corr = df.corr()
    plt.figure(figsize=(8, 7))
    plt.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    plt.colorbar(label="Correlation")
    plt.xticks(range(len(corr.columns)), corr.columns, rotation=45, ha="right")
    plt.yticks(range(len(corr.columns)), corr.columns)
    # Write the number inside each square
    for i in range(len(corr.columns)):
        for j in range(len(corr.columns)):
            plt.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=8)
    plt.title("Correlation Between Features and House Value")
    plt.savefig(FIGURES_DIR / "feature-correlation-heatmap.png", dpi=150, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# Figure 2: income vs house value
# ---------------------------------------------------------------------------
def plot_income_vs_value(df):
    """
    Scatter plot of median income against median house value.
    """
    plt.figure(figsize=(7, 5))
    plt.scatter(df["MedInc"], df["MedHouseVal"], s=4, alpha=0.2)
    plt.axhline(5.0, color="red", linestyle="--", label="$500,000 cap")
    plt.xlabel("Median income ($10,000)")
    plt.ylabel("Median house value ($100,000)")
    plt.title("Median Income vs. Median House Value")
    plt.legend()
    plt.savefig(FIGURES_DIR / "income-vs-value.png", dpi=150, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# Figure 3: where Linear Regression is wrong, on the map
# ---------------------------------------------------------------------------
def plot_error_map(X_test, errors):
    """
    Each test district on the map, coloured by its error (real minus predicted).
    Red = model guessed too LOW, blue = model guessed too HIGH.
    """
    plt.figure(figsize=(7, 5.5))
    plt.scatter(X_test["Longitude"], X_test["Latitude"], c=errors,
                cmap="coolwarm", vmin=-2, vmax=2, s=10, alpha=0.6)
    plt.colorbar(label="Error: real minus predicted ($100,000)")
    plt.xlabel("Longitude")
    plt.ylabel("Latitude")
    plt.title("Linear Regression Errors Across California (Test Set)")
    plt.savefig(FIGURES_DIR / "linear-error-map.png", dpi=150, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# Figure 4: average error by price range
# ---------------------------------------------------------------------------
def price_group(value):
    """
    Put a house value (in $100,000s) into one of four groups.
    """
    if value < 1.5:
        return "Cheap"          # under $150,000
    elif value < 3.0:
        return "Middle"         # $150,000 to $300,000
    elif value < 5.0:
        return "Expensive"      # $300,000 to $500,000
    else:
        return "Capped"         # recorded at the $500,000 cap


def error_by_price_range(y_test, lr_pred, rf_pred):
    """
    Average error (MAE) of each model inside each price group.
    Saves a table and a bar chart, and returns the table.
    """
    table = pd.DataFrame({
        "group": [price_group(v) for v in y_test],
        "lr_error": abs(y_test - lr_pred),
        "rf_error": abs(y_test - rf_pred),
    })
    # Average error per group, in a fixed order from cheap to capped
    order = ["Cheap", "Middle", "Expensive", "Capped"]
    summary = table.groupby("group").agg(
        districts=("lr_error", "count"),
        linear_regression_MAE=("lr_error", "mean"),
        random_forest_MAE=("rf_error", "mean"),
    ).reindex(order)
    summary.to_csv(RESULTS_DIR / "error_by_price_range.csv")

    # Side-by-side bars: Linear Regression and Random Forest in each group
    positions = np.arange(len(order))
    plt.figure(figsize=(8, 5))
    plt.bar(positions - 0.2, summary["linear_regression_MAE"], width=0.4, label="Linear Regression", color="#1F7A8C")
    plt.bar(positions + 0.2, summary["random_forest_MAE"], width=0.4, label="Random Forest", color="#E8772E")
    # Labels under each pair of bars (written without "$" signs, which matplotlib treats as maths)
    plt.xticks(positions, ["Cheap\nunder 150K", "Middle\n150K to 300K", "Expensive\n300K to 500K", "Capped\nat 500K"])
    plt.ylabel("Average error, MAE ($100,000)")
    plt.title("Prediction Error by Price Range (Test Set)")
    plt.legend()
    plt.savefig(FIGURES_DIR / "error-by-price-range.png", dpi=150, bbox_inches="tight")
    plt.close()
    return summary


# ---------------------------------------------------------------------------
# New features for Linear Regression
# ---------------------------------------------------------------------------
def distance(lat, lon, city):
    """
    Straight-line distance from each district to a city, measured in degrees
    of latitude/longitude (simple and good enough to compare near vs far).
    """
    city_lat, city_lon = city
    return np.sqrt((lat - city_lat) ** 2 + (lon - city_lon) ** 2)


def add_features(X):
    """
    Return a copy of the features with 5 new columns added.
    """
    X_new = X.copy()
    # Location: how close each district is to the two biggest cities
    X_new["DistSF"] = distance(X["Latitude"], X["Longitude"], SAN_FRANCISCO)
    X_new["DistLA"] = distance(X["Latitude"], X["Longitude"], LOS_ANGELES)
    # Logs shrink very large values (some districts have huge populations or room counts)
    X_new["LogPopulation"] = np.log(X["Population"])
    X_new["LogAveRooms"] = np.log(X["AveRooms"])
    # Income squared lets a straight-line model bend with income
    X_new["MedIncSquared"] = X["MedInc"] ** 2
    return X_new


# ---------------------------------------------------------------------------
# Figure 5: does Linear Regression improve with the new features?
# ---------------------------------------------------------------------------
def compare_feature_engineering(rows):
    """
    Save the comparison table and draw a bar chart of R² for each model.
    """
    table = pd.DataFrame(rows)
    table.to_csv(RESULTS_DIR / "feature_engineering_results.csv", index=False)

    plt.figure(figsize=(7, 5))
    # Put "+ new features" on its own line so the labels don't overlap
    labels = [name.replace(" + ", "\n+ ") for name in table["Model"]]
    bars = plt.bar(labels, table["R2"], color=["#1F7A8C", "#5FA8B8", "#E8772E"])
    for bar, value in zip(bars, table["R2"]):
        plt.text(bar.get_x() + bar.get_width() / 2, value + 0.01, f"{value:.2f}", ha="center")
    plt.ylim(0, 1)
    plt.ylabel("R² on test set (higher is better)")
    plt.title("Do New Features Close the Gap?")
    plt.savefig(FIGURES_DIR / "feature-engineering-comparison.png", dpi=150, bbox_inches="tight")
    plt.close()
    return table


# ---------------------------------------------------------------------------
# Run everything
# ---------------------------------------------------------------------------
def run_rq2(dataset):
    FIGURES_DIR.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)
    df = dataset.frame

    # Figures 1 and 2: feature relationships
    plot_correlation_heatmap(df)
    plot_income_vs_value(df)

    # Same 80/20 split as every other model
    X_train, X_test, y_train, y_test = split_data(dataset)

    # Model A: Linear Regression with the original 8 features
    lr = LinearRegression()
    lr.fit(X_train, y_train)
    lr_pred = lr.predict(X_test)

    # Model B: Random Forest, for comparison (100 trees, default settings)
    rf = RandomForestRegressor(n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1)
    rf.fit(X_train, y_train)
    rf_pred = rf.predict(X_test)

    # Figures 3 and 4: where the errors are
    plot_error_map(X_test, y_test - lr_pred)
    by_price = error_by_price_range(y_test, lr_pred, rf_pred)

    # Model C: Linear Regression with the new features.
    # Same test_size and random_state, so it is the SAME 80/20 split of districts.
    X_new = add_features(dataset.data)
    Xn_train, Xn_test, yn_train, yn_test = train_test_split(
        X_new, dataset.target, test_size=TEST_SIZE, random_state=RANDOM_STATE)
    lr_new = LinearRegression()
    lr_new.fit(Xn_train, yn_train)
    lr_new_pred = lr_new.predict(Xn_test)

    # Figure 5: compare all three
    rows = [
        {"Model": "Linear Regression", **evaluate_predictions(y_test, lr_pred)},
        {"Model": "Linear Regression + new features", **evaluate_predictions(yn_test, lr_new_pred)},
        {"Model": "Random Forest", **evaluate_predictions(y_test, rf_pred)},
    ]
    comparison = compare_feature_engineering(rows)
    return by_price, comparison, lr_new_pred


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    dataset = load_dataset()
    by_price, comparison, lr_new_pred = run_rq2(dataset)

    print("===== Error by price range (MAE, $100,000s) =====")
    print(by_price.round(3).to_string())
    print("\n===== Does feature engineering help Linear Regression? =====")
    print(comparison.round(3).to_string(index=False))
    print("\nNegative predictions, Linear Regression + new features:", int((lr_new_pred < 0).sum()))
    print("\nSaved 5 figures in figures/ and 2 tables in results/")
