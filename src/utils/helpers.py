import src.explanations.piXp as pi
import src.explanations.robustness as rs
import src.data.loader as dt
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import re
from sklearn.linear_model import LogisticRegression

# np.random.seed(42)

def compute_max_epsilon_for_all_PIs(sample_instance, w, x_bounds):
    # Find all prime implicants for the sample.
    PIs = pi.find_all_PIs_in_log_linear_time_delay_general_bounds(sample_instance, w, x_bounds)
    if not PIs:
        return 0.0
    epsilons = []
    for PI in PIs:
        epsilon = rs.find_exact_max_epsilon_general_bounds(sample_instance, w, PI, x_bounds)
        epsilons.append(epsilon)
    return max(epsilons) if epsilons else 0.0


def compute_mean_epsilon_for_all_PIs(sample_instance, w, x_bounds):
    # Find all prime implicants for the sample.
    PIs = pi.find_all_PIs_in_log_linear_time_delay_general_bounds(sample_instance, w, x_bounds)
    if not PIs:
        return 0.0
    epsilons = []
    for PI in PIs:
        epsilon = rs.find_exact_max_epsilon_general_bounds(sample_instance, w, PI, x_bounds)
        epsilons.append(epsilon)
    return np.mean(epsilons) if epsilons else 0.0


def generate_csv_2D_output(output_file, output_data, column_names):
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    df = pd.DataFrame(output_data, columns=column_names)
    df.to_csv(output_file, index=False)
    print(f"Data saved to {output_file}")


def combine_csv_2D_output(repo_path, output_file, x_label, y_label, title):
    """
    Combines multiple 2D CSV outputs into a single plot.
    
    Parameters:
      input_files: list of CSV file paths. Each CSV should contain at least 2 columns.
      output_file: Path to the output image file.
    """
    plt.figure(figsize=(8, 6))
    input_files = []
    for root, dirs, files in os.walk(repo_path):
        for file in files:
            file_path = os.path.join(root, file)
            input_files.append(file_path)
    # Loop over each input file and plot its data.
    for idx, file in enumerate(input_files, start=1):
        df = pd.read_csv(file)
        color_map = {"robustness_level": "tab:orange", "softmax": "tab:blue"}
        label = re.search(r"classification_with_rejection_(.*?)_results", file).group(1)
        color = color_map.get(label, "black")  # Default to black if unknown label
        plt.plot(df.iloc[:, 0], df.iloc[:, 1], marker="o", linestyle="-", label=label, markersize=3, color=color)
    
    plt.xlabel(x_label)
    plt.ylabel(y_label)
    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.savefig(output_file)
    print(f"Plot saved as '{output_file}'")


def determine_epsilon(x1, x2, y1, y2):
    x1 = pd.DataFrame(x1)
    x2 = pd.DataFrame(x2)
    y1 = pd.DataFrame(y1)
    y2 = pd.DataFrame(y2)
    # Train the model for train1
    model = LogisticRegression(penalty='l2', solver='saga', max_iter=200, random_state=42)
    model.fit(x1, y1.values.ravel())
    w = np.hstack((model.intercept_, model.coef_.flatten()))
    bounds = [(0,1)] * x1.shape[1]
    epsilons = []
    optimal_epsilons = []
    for i in range(len(x1)):
        sample_instance = x1.iloc[i]
        mean_epsilon = compute_mean_epsilon_for_all_PIs(sample_instance, w, bounds)
        epsilons.append(mean_epsilon)
    # Take one epsilon which would satisfy at least 95% of the samples for optimal_epsilons
    epsilons.sort(reverse=True)
    threshold_index = int(0.5 * len(epsilons))
    optimal_epsilons.append(epsilons[threshold_index-1])

    # Retrain the model using x1 + 0.1*k percentage of x2 for k = 1, 2, ..., 10
    for k in range(1, 11):
        x_train = pd.concat([x1, x2.sample(frac=0.1 * k)], ignore_index=True)
        y_train = pd.concat([y1, y2.sample(frac=0.1 * k)], ignore_index=True)
        model.fit(x_train, y_train.values.ravel())
        w = np.hstack((model.intercept_, model.coef_.flatten()))
        bounds = [(0,1)] * x_train.shape[1]
        epsilons = []
        for i in range(len(x_train)):
            sample_instance = x_train.iloc[i]
            mean_epsilon = compute_max_epsilon_for_all_PIs(sample_instance, w, bounds)
            epsilons.append(mean_epsilon)
        # Take one epsilon which would satisfy at least 95% of the samples for optimal_epsilons
        epsilons.sort(reverse=True)
        threshold_index = int(0.5 * len(epsilons))
        optimal_epsilons.append(epsilons[threshold_index-1])

    return np.mean(optimal_epsilons)
