import time
from joblib import cpu_count

import src.models.logistic_regression as md


DATASET_NAMES = [
    "banknote",
    # "diabetes",
    # "rice",
    # "gamma",
    # "climate",
    # "parkinsons",
    # "breast_cancer",
    # "ionosphere",
    # "spambase",
    # "iris",
]


def run_selected_experiments(analyser, dataset_name, n_jobs):
    """Run the experiment for a dataset.
    (* If using n_jobs > 1, the experiment will be run in parallel using joblib. 
        Try to run only one experiment at a time to avoid overloading the system. *)
    """

    # Retrain / Robustness / Length / Neighborhood analysis
    # analyser.run1_combined(dataset_name=dataset_name, objective="length", n_jobs=n_jobs)
    # analyser.run1_combined(dataset_name=dataset_name, objective="robustness", n_jobs=n_jobs)
    # analyser.run1_combined(dataset_name=dataset_name, objective="neighborhood", n_jobs=n_jobs)
    # analyser.run1_combined(dataset_name=dataset_name, objective="length", n_jobs=n_jobs, b_type="cond")
    # analyser.run1_combined(dataset_name=dataset_name, objective="robustness", n_jobs=n_jobs, b_type="cond")
    # analyser.run1_combined(dataset_name=dataset_name, objective="neighborhood", n_jobs=n_jobs, b_type="cond")

    # Robustness vs. length analysis
    # analyser.run2(dataset_name=dataset_name)
    analyser.run2(dataset_name=dataset_name, b_type="cond")

    # PI number and length analysis
    # analyser.run3(dataset_name=dataset_name)
    # analyser.run3(dataset_name=dataset_name, b_type="cond")

    # 2D visualization
    # analyser.run4(dataset_name=dataset_name)


def main():
    n_jobs = 1
    # n_jobs = max(1, cpu_count()-5)
    analyser = md.RobustnessAnalysis()

    for dataset_name in DATASET_NAMES:
        start_time = time.time()
        run_selected_experiments(analyser, dataset_name, n_jobs)
        elapsed_time = time.time() - start_time
        print(f"Total time for {dataset_name}: {elapsed_time:.2f} seconds")

    print("Done")


if __name__ == "__main__":
    main()
