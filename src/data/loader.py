import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from ucimlrepo import fetch_ucirepo 
from sklearn.datasets import load_breast_cancer, load_iris


def load_dataset(dataset_name):
    if dataset_name == "breast_cancer":
        X, y = load_breast_cancer(return_X_y=True, as_frame=True)

    elif dataset_name == "parkinsons":
        X = pd.read_csv("data/parkinsons/parkinsons.data", sep=',')
        X.pop('name')
        y = X.pop('status')

    elif dataset_name == "diabetes":
        X = pd.read_csv("data/diabetes/diabetes.csv", sep=',')
        y = X.pop('Outcome')

    elif dataset_name == "banknote":
        banknote = pd.read_csv(
            "data/banknote/banknote_authentication.txt",
            header=None,
        )
        X = banknote.iloc[:, :-1]
        y = pd.Series(banknote.iloc[:, -1], name="target")

    elif dataset_name == "iris":
        iris = load_iris(as_frame=True)
        X = pd.DataFrame(iris.data)
        y = pd.Series(iris.target, name="target")

    elif dataset_name == "spambase":
        spambase = fetch_ucirepo(id=94)
        X = pd.DataFrame(spambase.data.features)
        y = pd.Series(spambase.data.targets.values.ravel(), name="target")

    elif dataset_name == "ionosphere":
        ionosphere = fetch_ucirepo(id=52)
        X = pd.DataFrame(ionosphere.data.features)
        y = pd.Series(ionosphere.data.targets.values.ravel(), name="target")

    elif dataset_name == "rice":
        rice = fetch_ucirepo(id=545)
        X = pd.DataFrame(rice.data.features)
        y = pd.Series(rice.data.targets.values.ravel(), name="target")

    elif dataset_name == "gamma":
        gamma = fetch_ucirepo(id=159)
        X = pd.DataFrame(gamma.data.features)
        y = pd.Series(gamma.data.targets.values.ravel(), name="target")

    elif dataset_name == "phishing_websites":
        data = fetch_ucirepo(id=327)
        X = pd.DataFrame(data.data)
        y = pd.Series(data.target.values.ravel(), name="target")

    elif dataset_name == "kidney":
        kidney = fetch_ucirepo(id=857)
        X = pd.DataFrame(kidney.data.features)
        y = pd.Series(kidney.data.targets.values.ravel(), name="target")

    elif dataset_name == "bank_marketing":
        bank = fetch_ucirepo(id=222)
        X = pd.get_dummies(pd.DataFrame(bank.data.features), drop_first=True)
        y = pd.Series(LabelEncoder().fit_transform(bank.data.targets.values.ravel()), name="target")

    elif dataset_name == "climate":
        data = np.loadtxt("data/climate/pop_failures.dat", delimiter=None, skiprows=1)
        df = pd.DataFrame(data)
        X = df.iloc[:, 2:-1]
        y = df.iloc[:, -1].astype(int)
        y = pd.Series(y, name="target")

    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}")

    return X.reset_index(drop=True), y.reset_index(drop=True)


def load_parkinsons():
    return load_dataset("parkinsons")


def load_banknote():
    return load_dataset("banknote")


def load_bankmarketing():
    bank_marketing = fetch_ucirepo(id=222) 

    X = bank_marketing.data.features 
    y = bank_marketing.data.targets 

    return X, y


def load_diabetes():
    return load_dataset("diabetes")


def load_madelon():
    train_data_path = "datasets/madelon/madelon_train.data"
    train_labels_path = "datasets/madelon/madelon_train.labels"
    test_data_path = "datasets/madelon/madelon_test.data"

    X_train = load_dataset(train_data_path)
    y_train = load_dataset(train_labels_path)
    X_test = load_dataset(test_data_path)

    return X_train, y_train, X_test


def load_spambase():
    spambase = fetch_ucirepo(id=94) 
    X = spambase.data.features
    y = spambase.data.targets

    return X, y
