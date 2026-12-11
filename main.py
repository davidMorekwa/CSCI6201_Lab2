from load import load_dataset,verify_load
from visualize import plot_scatter_plot, plot_histogram
from model import train_model
from explore import explore_dataset
from linear_models import run_linear_models
from evaluate_random_forest import evaluate_random_forest, plot_evaluation
from rq2_analysis import run_rq2

if __name__ == "__main__":
    # load dataset
    print(f"\n=============1. LOAD DATASET==================")
    dataset = load_dataset()
    verify_load()
    print(f"\n=============2. EXPLORE==================")
    explore_dataset(dataset)
    print(f"\n=============3. VISUALIZE==================")
    #visualize the dataset
    plot_scatter_plot(dataset.frame)
    plot_histogram(dataset.frame)
    print(f"\n=============4. MODELS==================")
    print("Train, Test, and evaluate the Machine Learning Models")
    print(f"\n=============4.1 BASELINE MODELS==================")
    #train and test model
    train_model(dataset)
    print(f"\n=============4.2 LINEAR REGRESSION MODEL==================")
    table, model = run_linear_models(dataset)
    print("\n===== Results =====")
    print(table.round(3).to_string(index=False))
    print("\nSaved: results/linear_results.csv, results/linear_coefficients.csv,")
    print("       figures/linear-actual-vs-predicted.png")
    print(f"\n=============4.3 RANDOM FOREST MODEL==================")
    evaluate_random_forest()
    plot_evaluation()
    print(f"\n=============4.4 RESEARCH QUESTION 2 ANALYSIS==================")
    by_price, comparison, lr_new_pred = run_rq2(dataset)
    print("===== Error by price range (MAE, $100,000s) =====")
    print(by_price.round(3).to_string())
    print("\n===== Does feature engineering help Linear Regression? =====")
    print(comparison.round(3).to_string(index=False))
    print("\nNegative predictions, Linear Regression + new features:", int((lr_new_pred < 0).sum()))
    print("\nSaved 5 figures in figures/ and 2 tables in results/")


