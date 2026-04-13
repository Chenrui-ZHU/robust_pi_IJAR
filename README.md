# Robust Prime Implicants

Code for computing and analyzing prime implicants and robustness for linear classifiers on tabular datasets.

## Structure

```text
.
├── data/                    # local datasets
├── main.py                  # experiment entry point
├── requirements.txt         # dependencies
└── src/
    ├── data/loader.py       # dataset loading
    ├── explanations/piXp.py # PI algorithms
    ├── explanations/robustness.py
    ├── models/logistic_regression.py
    └── utils/helpers.py
```

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Data

Some datasets are stored locally in `data/`, for example:

- `data/diabetes/diabetes.csv`
- `data/parkinsons/parkinsons.data`
- `data/climate/pop_failures.dat`

Other datasets are loaded through `ucimlrepo` or `scikit-learn` inside [`src/data/loader.py`](/home/chenruizhu/robust_pi_IJAR/src/data/loader.py).

## Main Files

[`main.py`](/home/chenruizhu/robust_pi_IJAR/main.py) selects datasets and runs experiments through `RobustnessAnalysis`.

[`src/models/logistic_regression.py`](/home/chenruizhu/robust_pi_IJAR/src/models/logistic_regression.py) contains:

- `ModelTrainer` for scaling, splitting, and logistic regression training
- `RobustnessEvaluator` for PI computation and robustness evaluation
- `RobustnessAnalysis` for running experiments

[`src/explanations/piXp.py`](/home/chenruizhu/robust_pi_IJAR/src/explanations/piXp.py) implements PI-related algorithms.

[`src/explanations/robustness.py`](/home/chenruizhu/robust_pi_IJAR/src/explanations/robustness.py) implements robustness computations.

## Run

Edit the dataset list and uncomment the experiment you want in [`main.py`](/home/chenruizhu/robust_pi_IJAR/main.py), then run:

```bash
python main.py
```

Example dataset names already used in the code:

- `banknote`
- `diabetes`
- `rice`
- `gamma`
- `climate`
- `parkinsons`
- `breast_cancer`
- `ionosphere`
- `spambase`

## Notes

This repository accompanies an extended journal version of ["Robust Explanations: The Case of Prime Implicants"](https://link.springer.com/chapter/10.1007/978-3-032-05134-9_12), currently under revision for IJAR. The codebase is still being updated as the revision progresses. 
