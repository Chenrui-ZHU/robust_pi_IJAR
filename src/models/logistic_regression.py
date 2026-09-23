import numpy as np
import os
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import LogisticRegression
import matplotlib.cm as cm
from matplotlib.ticker import FormatStrFormatter
from joblib import Parallel, delayed
from heapq import nlargest, nsmallest
import random

import src.explanations.piXp as pi
import src.explanations.robustness as rs
import src.data.loader as dt

# np.random.seed(42)

class ModelTrainer:
    def __init__(self, penalty='l2', solver='saga', max_iter=200, random_state=42):
        self.dataset_loader = dt.load_dataset
        self.penalty = penalty
        self.solver = solver
        self.max_iter = max_iter
        self.random_state = random_state

    def load_data(self, dataset_name):
        X, y = self.dataset_loader(dataset_name)
        return X, y, None

    def split_data(self, X, y, n_splits):
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=self.random_state)
        return skf.split(X, y)

    def select_rows(self, X, idx):
        if hasattr(X, "iloc"):
            return X.iloc[idx]
        return X[idx]

    def inner_split(self, X, y, test_size=0.3):
        return train_test_split(X, y, test_size=test_size, random_state=self.random_state, stratify=y)

    def scale_train_test(self, X_train, X_test):
        scaler = MinMaxScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        return X_train_scaled, X_test_scaled, scaler

    def load_cv_data(self, dataset_name):
        X, y, _ = self.load_data(dataset_name)
        scaler = MinMaxScaler()
        return scaler.fit_transform(X), y, scaler

    def train_model(self, X, y):
        model = LogisticRegression(
            penalty=self.penalty,
            solver=self.solver,
            max_iter=self.max_iter,
            random_state=self.random_state
        )
        model.fit(X, np.asarray(y).ravel())
        return model

    def get_weights(self, model):
        return np.hstack((model.intercept_, model.coef_.flatten()))


class RobustnessEvaluator:
    def __init__(self):
        self.find_all_PIs = pi.find_all_PIs_in_log_linear_time_delay_general_bounds
        self.find_all_Is = pi.find_all_Is_in_log_linear_time_delay_general_bounds
        self.find_max_epsilon = rs.find_exact_max_epsilon_general_bounds
        self.verify_PI = pi.verify_PI_general_bounds
        self.verify_robust_PI = rs.verify_robust_PI_general_bounds

######## Main Function for PI computation #########

    def compute_bounds_scalar(self, X_subset):
        """
        Return per-instance identical scalar bounds [0, 1] for each feature.
        Output: list of length n_instances, each containing Q pairs.
        """
        n, Q = X_subset.shape
        return [[(0, 1)] * Q for _ in range(n)]

    def compute_bounds_conditional(self, X_train, y_train, y_pred):
        """
        Estimate class ranges from training features and true training labels.
        """
        X_train = np.asarray(X_train)
        y_train = np.asarray(y_train).ravel()
        y_pred = np.asarray(y_pred).ravel()
        if X_train.ndim != 2 or len(X_train) != len(y_train) or not len(y_train):
            raise ValueError('Expected nonempty training features and matching labels.')
        class_bounds = {}
        for label in np.unique(y_pred):
            subset = X_train[y_train == label]
            if len(subset) == 0:
                raise ValueError(f'No training rows for predicted class {label!r}.')
            class_bounds[label] = list(zip(subset.min(axis=0), subset.max(axis=0)))
        return [list(class_bounds[label]) for label in y_pred]

    def compute_PIs_per_instance(self, X_test, w, bounds, n_jobs=1, verbose=0):
        """
        Compute all prime implicants (PIs) for each test instance in parallel.

        Parameters
        
        X_test : array-like of shape (n_samples, n_features)
        w1 : array-like
            Model weights.
        bounds : list or tuple
            Feature bounds.
        n_jobs : int, default=1
            Number of parallel jobs (use -1 for all cores, or "auto").
        verbose : int, default=0
            Verbosity level (0 = silent, 1 = progress messages).
        """
        def compute_single(x, bounds_per_instance):
            PIs = self.find_all_PIs(x, w, bounds_per_instance)
            return [[PI, self.find_max_epsilon(x, w, PI, bounds_per_instance), len(PI)] for PI in PIs]

        rpis_all = Parallel(n_jobs=n_jobs, verbose=verbose)(
                delayed(compute_single)(x, bounds[i]) for i, x in enumerate(X_test)
        )

        return rpis_all

######## Main Functions for Analysis #########

    def validity_per_instance(self, X_test, w2, rpis_all, bounds, n_jobs=1, verbose=0):
        thresholds = np.arange(0, 101, 10)
        validity = {'rpi': [], 'lpi': [], 'upi': []}

        # pre-handle bounds
        if isinstance(bounds, np.ndarray):
            per_instance_bounds = [bounds] * len(X_test)
        else:
            per_instance_bounds = bounds

        verify = self.verify_PI  # local alias

        def compute_for_instance(i, x, pis, local_bounds):
            if not pis:
                return np.ones((len(thresholds), 3))
            rng = np.random.default_rng(i)  # seed per worker

            sorted_by_robust = sorted(pis, key=lambda t: t[1], reverse=True)
            sorted_by_len = sorted(pis, key=lambda t: t[2])
            vals = np.zeros((len(thresholds), 3))
            n = len(pis)

            for j, t in enumerate(thresholds):
                k = max(1, int(n * t / 100))
                robust_PIs   = [sorted_by_robust[m][0] for m in range(k)]
                shortest_PIs = [sorted_by_len[m][0] for m in range(k)]
                unsorted_PIs = [pis[m][0] for m in rng.choice(n, k, replace=False)]

                vals[j, 0] = np.mean([verify(x, w2, pi, local_bounds)[1] for pi in robust_PIs])
                vals[j, 1] = np.mean([verify(x, w2, pi, local_bounds)[1] for pi in shortest_PIs])
                vals[j, 2] = np.mean([verify(x, w2, pi, local_bounds)[1] for pi in unsorted_PIs])

            return vals

        tasks = [(i, X_test[i], rpis_all[i], per_instance_bounds[i]) for i in range(len(X_test))]
        effective_n_jobs = self._resolve_n_jobs(n_jobs, len(tasks))

        if effective_n_jobs == 1:
            results = [compute_for_instance(i, x, pis, bnd) for i, x, pis, bnd in tasks]
        else:
            results = Parallel(n_jobs=effective_n_jobs, verbose=verbose, prefer="threads")(
                delayed(compute_for_instance)(i, x, pis, bnd) for i, x, pis, bnd in tasks
            )

        results = np.stack(results, axis=1)  # shape: (len(thresholds), n_instances, 3)

        validity['rpi'] = results[:, :, 0].mean(axis=1).tolist()
        validity['lpi'] = results[:, :, 1].mean(axis=1).tolist()
        validity['upi'] = results[:, :, 2].mean(axis=1).tolist()

        return validity

    def neighborhood_per_instance(self, X_test, w, rpis_all, bounds, min_epsilon,
                              n_jobs=1, verbose=0):
        results = {'epsilon': [], 'rpi': [], 'lpi': [], 'upi': []}
        epsilons = np.linspace(0, 1, 11) / 10 * min_epsilon

        if isinstance(bounds, np.ndarray):
            per_instance_bounds = [bounds] * len(X_test)
        else:
            per_instance_bounds = bounds

        verify = self.verify_robust_PI  # shorthand, already defined in class

        def compute_for_instance(i, x, pis, local_bounds):
            if not pis:
                return np.ones((len(epsilons), 3))

            sorted_by_robust = sorted(pis, key=lambda t: t[1], reverse=True)
            sorted_by_len = sorted(pis, key=lambda t: t[2])
            randomly_sorted = pis.copy()
            random.shuffle(randomly_sorted)

            vals = np.zeros((len(epsilons), 3))
            n = len(pis)
            # top_k = max(1, n // 2)
            top_k = 1

            for j, eps_val in enumerate(epsilons):
                vals[j, 2] = np.mean([verify(x, w, pi[0], local_bounds, eps_val, 1e-6)[1] for pi in randomly_sorted[:top_k]])
                vals[j, 0] = np.mean([verify(x, w, pi[0], local_bounds, eps_val, 1e-6)[1] for pi in sorted_by_robust[:top_k]])
                vals[j, 1] = np.mean([verify(x, w, pi[0], local_bounds, eps_val, 1e-6)[1] for pi in sorted_by_len[:top_k]])

            return vals

        tasks = [(i, X_test[i], rpis_all[i], per_instance_bounds[i]) for i in range(len(X_test))]

        per_instance_results = Parallel(n_jobs=n_jobs, verbose=verbose)(
            delayed(compute_for_instance)(i, x, pis, bnd) for i, x, pis, bnd in tasks
        )

        per_instance_results = np.array(per_instance_results)
        mean_results = per_instance_results.mean(axis=0)

        results['epsilon'] = epsilons.tolist()
        results['rpi'] = mean_results[:, 0].tolist()
        results['lpi'] = mean_results[:, 1].tolist()
        results['upi'] = mean_results[:, 2].tolist()
        return results

    def average_length(self, X_test, exps_all):
        avg_lengths = {'rpi': [], 'lpi': [], 'upi': []}
        for thresh in range(0, 101, 10):
            rlength, llength, ulength = [], [], []
            for i in range(len(X_test)):
                pis = exps_all[i]
                if not pis:
                    rlength.append(1.0); llength.append(1.0); ulength.append(1.0)
                    continue
                top_k = max(1, int(len(pis) * thresh / 100))
                rlength.append(np.mean([len(PI[0]) for PI in sorted(pis, key=lambda x: x[1], reverse=True)[:top_k]]))
                llength.append(np.mean([len(PI[0]) for PI in sorted(pis, key=lambda x: x[2])[:top_k]]))
                ulength.append(np.mean([len(PI[0]) for PI in sorted(pis, key=lambda x: np.random.rand())[:top_k]]))
            avg_lengths['rpi'].append(np.mean(rlength))
            avg_lengths['lpi'].append(np.mean(llength))
            avg_lengths['upi'].append(np.mean(ulength))

        return avg_lengths
    
    def average_robustness(self, X_test, exps_all):
        avg_robustness = {'rpi': [], 'lpi': [], 'upi': []}
        for thresh in range(0, 101, 10):
            rrobust, lrobust, urobust = [], [], []
            for i in range(len(X_test)):
                pis = exps_all[i]
                if not pis:
                    rrobust.append(1.0); lrobust.append(1.0); urobust.append(1.0)
                    continue
                top_k = max(1, int(len(pis) * thresh / 100))
                rrobust.append(np.mean([PI[1] for PI in sorted(pis, key=lambda x: x[1], reverse=True)[:top_k]]))
                lrobust.append(np.mean([PI[1] for PI in sorted(pis, key=lambda x: x[2])[:top_k]]))
                urobust.append(np.mean([PI[1] for PI in sorted(pis, key=lambda x: np.random.rand())[:top_k]]))
            avg_robustness['rpi'].append(np.mean(rrobust))
            avg_robustness['lpi'].append(np.mean(lrobust))
            avg_robustness['upi'].append(np.mean(urobust))

        return avg_robustness

######## Functions unused currently #########

    def compute_PIs(self, X_test, w1, bounds):
            rpis_all = []
            for x in X_test:
                PIs = self.find_all_PIs(x, w1, bounds)
                rpi = [[PI, self.find_max_epsilon(x, w1, PI, bounds), len(PI)] for PI in PIs]
                rpis_all.append(rpi)
            return rpis_all
    
    def compute_PIs_fast(self, X_test, w1, bounds):
        rpis_all = []
        for x in X_test:
            PIs = pi.find_all_PIs_in_log_linear_time_delay_bounded_fast(x, w1, bounds)
            rpi = [[PI, self.find_max_epsilon(x, w1, PI, bounds), len(PI)] for PI in PIs]
            rpis_all.append(rpi)
        return rpis_all
    
    def compute_PIs_fast(self, X_test, w1, bounds,n_jobs=1,verbose=0):
        def compute_single(x):
            PIs = pi.find_all_PIs_in_log_linear_time_delay_bounded_fast(x, w1, bounds)
            return [[PI, self.find_max_epsilon(x, w1, PI, bounds), len(PI)] for PI in PIs]

        effective_n_jobs = self._resolve_n_jobs(n_jobs, len(X_test))

        if effective_n_jobs == 1:
            rpis_all = [compute_single(x) for x in X_test]
        else:
            rpis_all = Parallel(n_jobs=effective_n_jobs, verbose=verbose, prefer="threads")(
                delayed(compute_single)(x) for x in X_test
            )

        return rpis_all
    
    def compute_cPIs(self, X_test, w1, bounds):
        cpis_all = []
        for i in range(X_test.shape[0]):
            sample = X_test[i]
            cPIs = self.find_all_PIs(sample, w1, bounds[i])
            cpi = [[cPI, self.find_max_epsilon(sample, w1, cPI, bounds[i]), len(cPI)] for cPI in cPIs]
            cpis_all.append(cpi)
        return cpis_all
    
    def compute_Is(self, X_test, w1, bounds):
        ris_all = []
        for x in X_test:
            Is = self.find_all_Is(x, w1, bounds)
            ri = [[I, self.find_max_epsilon(x, w1, I, bounds), len(I)] for I in Is]
            ris_all.append(ri)
        return ris_all
    
    def compute_shortest_PI(self, x, w1, bounds):
        return pi.find_shortest_PI_in_log_linear_time_general_bounded(x, w1, bounds)
    
    def compute_shortest_robust_PI(self, x, w1, bounds, epsilon):
        return pi.find_prime_robust_I_in_log_linear_time_general_bounds(x, w1, bounds, epsilon)

    def validity_per_PI(self, X_test, w2, rpis_all, bounds, n_jobs=1, verbose=0):
        """
        Compute the validity of the PIs under retraining model, parallelized over PIs (not instances).

        Parameters
        ----------
        X_test : array-like of shape (n_samples, n_features)
        w2 : array-like
            Weights of the retrained model.
        rpis_all : list
            List of RPI structures for each test instance (output of compute_PIs).
        bounds : np.ndarray or list
            Bounds (either common array or list of per-instance bounds).
        n_jobs : int, default=1
            Number of parallel workers for PI-level parallelization.
        verbose : int, default=0
            Verbosity level for joblib.

        Returns
        -------
        dict
            Dictionary with keys 'rpi', 'lpi', 'upi', each a list of mean validities
            for thresholds 0,10,...,100.
        """
        thresholds = np.arange(0, 101, 10)
        validity = {'rpi': [], 'lpi': [], 'upi': []}

        # handle bounds type
        if isinstance(bounds, np.ndarray):
            per_instance_bounds = [bounds] * len(X_test)
        else:
            per_instance_bounds = bounds

        verify = self.verify_PI
        rng = np.random.default_rng(0)

        def mean_validity_for_PIs(x, PIs, local_bounds):
            """Compute mean validity of several PIs in parallel."""
            if not PIs:
                return 1.0
            effective_n_jobs = self._resolve_n_jobs(n_jobs, len(PIs))
            if effective_n_jobs == 1:
                vals = [verify(x, w2, PI, local_bounds) for PI in PIs]
            else:
                vals = Parallel(n_jobs=effective_n_jobs, verbose=verbose, prefer="threads")(
                    delayed(verify)(x, w2, PI, local_bounds) for PI in PIs
                )
            # verify_PI returns (flag, value, ...); we use the second item
            return float(np.mean([v[1] for v in vals]))

        # main loop: still over instances & thresholds, but heavy work is PI-parallel
        for thresh in thresholds:
            r_means, l_means, u_means = [], [], []

            for i, x in enumerate(X_test):
                rpi = rpis_all[i]
                if not rpi:
                    r_means.append(1.0)
                    l_means.append(1.0)
                    u_means.append(1.0)
                    continue

                local_bounds = per_instance_bounds[i]
                top_k = max(1, int(len(rpi) * thresh / 100))

                # preselect PIs
                robust_PIs   = [pi[0] for pi in nlargest(top_k, rpi, key=lambda x: x[1])]
                shortest_PIs = [pi[0] for pi in nsmallest(top_k, rpi, key=lambda x: x[2])]
                random_idx   = rng.choice(len(rpi), top_k, replace=False)
                unsorted_PIs = [rpi[j][0] for j in random_idx]

                # parallelize within instance (over PIs)
                r_means.append(mean_validity_for_PIs(x, robust_PIs, local_bounds))
                l_means.append(mean_validity_for_PIs(x, shortest_PIs, local_bounds))
                u_means.append(mean_validity_for_PIs(x, unsorted_PIs, local_bounds))

            validity['rpi'].append(float(np.mean(r_means)))
            validity['lpi'].append(float(np.mean(l_means)))
            validity['upi'].append(float(np.mean(u_means)))

        return validity
        
    def validity(self, X_test, w2, rpis_all, bounds):
        '''
        Compute the validity of the PIs under retraining model.
        '''
        validity = {'rpi': [], 'lpi': [], 'upi': []}
        for thresh in range(0, 101, 10):
            rper, lper, uper = [], [], []
            for i, x in enumerate(X_test):
                rpi = rpis_all[i]
                if not rpi:
                    rper.append(1.0); lper.append(1.0); uper.append(1.0)
                    continue

                top_k = max(1, int(len(rpi) * thresh / 100))
                robust_PIs = [x[0] for x in sorted(rpi, key=lambda x: x[1], reverse=True)[:top_k]]
                shortest_PIs = [x[0] for x in sorted(rpi, key=lambda x: x[2])[:top_k]]
                unsorted_PIs = [x[0] for x in sorted(rpi, key=lambda x: np.random.rand())[:top_k]]

                if isinstance(bounds, np.ndarray):
                    rper.append(np.mean([self.verify_PI(x, w2, PI, bounds)[1] for PI in robust_PIs]))
                    lper.append(np.mean([self.verify_PI(x, w2, PI, bounds)[1] for PI in shortest_PIs]))
                    uper.append(np.mean([self.verify_PI(x, w2, PI, bounds)[1] for PI in unsorted_PIs]))
                else:
                    rper.append(np.mean([self.verify_PI(x, w2, PI, bounds[i])[1] for PI in robust_PIs]))
                    lper.append(np.mean([self.verify_PI(x, w2, PI, bounds[i])[1] for PI in shortest_PIs]))
                    uper.append(np.mean([self.verify_PI(x, w2, PI, bounds[i])[1] for PI in unsorted_PIs]))

            validity['rpi'].append(np.mean(rper))
            validity['lpi'].append(np.mean(lper))
            validity['upi'].append(np.mean(uper))

        return validity
    
    def neighborhood(self, X_test, w, rpis_all, bounds, min_epsilon):
        """
        Compute the proportion of robust PIs under increasing ε-neighborhoods.
        """
        results = {'epsilon': [], 'rpi': [], 'lpi': [], 'upi': []}

        for k_val in np.linspace(0, 1, 11): 
            epsilon_threshold = k_val / 10 * min_epsilon
            results['epsilon'].append(epsilon_threshold)

            per, rper, lper = [], [], []

            for i, x in enumerate(X_test):
                PIs = rpis_all[i]
                if not PIs:
                    per.append(1.0); rper.append(1.0); lper.append(1.0)
                    continue

                noted_PIs = []
                for PI, e, l in PIs:
                    if isinstance(bounds, np.ndarray):
                        _, robust = self.verify_robust_PI(x, w, PI, bounds, epsilon_threshold, 1e-6)
                    else:
                        _, robust = self.verify_robust_PI(x, w, PI, bounds[i], epsilon_threshold, 1e-6)
                    noted_PIs.append((PI, e, l, robust))

                # All PIs
                per.append(np.mean([x[3] for x in noted_PIs]))
                # Top robust PIs (by ε)
                top_k = max(1, len(noted_PIs) // 2)
                noted_PIs_sorted_by_robust = sorted(noted_PIs, key=lambda x: x[1], reverse=True)[:top_k]
                rper.append(np.mean([x[3] for x in noted_PIs_sorted_by_robust]))
                # Shortest PIs
                noted_PIs_sorted_by_length = sorted(noted_PIs, key=lambda x: x[2])[:top_k]
                lper.append(np.mean([x[3] for x in noted_PIs_sorted_by_length]))

            results['rpi'].append(np.mean(rper))
            results['lpi'].append(np.mean(lper))
            results['upi'].append(np.mean(per))

        return results


class RobustnessAnalysis:
    def __init__(self):
        self.trainer = ModelTrainer()
        self.evaluator = RobustnessEvaluator()

######## Test Function #########

    def test(self):
        x = np.array([1.5, -1.3, -0.3, 1.4, 0.9])
        w = np.array([0.3, -0.3, 0.2, 0.4, 0.3, 0.7])
        bounds = [(-1, 2)] * len(x)
        f_x = w[0] + np.dot(w[1:], x)
        epsilon = 0.08
        rpi = self.evaluator.compute_shortest_robust_PI(x, w, bounds, epsilon)
        pi_ = self.evaluator.compute_shortest_PI(x, w, bounds)
        level = rs.find_approx_max_epsilon_general_bounds(x, w, pi_, bounds, 0.05)
        # level2 = self.evaluator.find_max_epsilon(x, w, [np.int64(5), np.int64(2)], bounds)
        level2 = rs.find_approx_max_epsilon_general_bounds(x, w, rpi, bounds, 0.05)
        _, robust = pi.verify_robust_PI_bounded(x, w, [np.int64(5), np.int64(4), np.int64(3), np.int64(1)], bounds, epsilon, 0.05)
        print(f"f: {f_x}, PI: {np.array(pi_)}, RPI: {np.array(rpi)}, Level: {level}, Level2: {level2} Robust: {robust}")

######## Main Function for Running Experiments #########

    def run1_combined(self, dataset_name, n_splits=5, objective='robustness', n_jobs=1, b_type='scalar'):
        '''
        Combined evaluation with division based on prediction correctness.
        Args: 
            objective: 
                'neighborhood': validity under ε-neighborhood
                'retrain': validity under retraining
                'length': average length of PIs
                'robustness': average robustness of PIs
        '''
        # === 1. Initialize results containers ===
        results_overall = {'epsilon': [], 'rpi': [], 'lpi': [], 'upi': []}
        results_correct = {'epsilon': [], 'rpi': [], 'lpi': [], 'upi': []}
        results_wrong   = {'epsilon': [], 'rpi': [], 'lpi': [], 'upi': []}

        # === 2. Load data ===
        X, y, _ = self.trainer.load_cv_data(dataset_name)

        # === 3. Cross-validation loop ===
        for train_idx, test_idx in self.trainer.split_data(X, y, n_splits):
            X_train = self.trainer.select_rows(X, train_idx)
            X_test = self.trainer.select_rows(X, test_idx)
            y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
            X_train1, X_train2, y_train1, y_train2 = self.trainer.inner_split(X_train, y_train, test_size=0.5)

            # Train two models: base and full
            base_model = self.trainer.train_model(X_train1, y_train1)
            full_model = self.trainer.train_model(X_train, y_train)
            w_base = self.trainer.get_weights(base_model)
            y_pred_base = base_model.predict(X_test)
            w_full = self.trainer.get_weights(full_model)
            y_pred_full = full_model.predict(X_test)

            if objective == 'retrain':
                # Keep only instances with same predictions across models
                mask_same = (y_pred_base == y_pred_full)
                X_test = X_test[mask_same]
                y_test = y_test[mask_same]
                y_pred_base = y_pred_base[mask_same]
                y_pred_full = y_pred_full[mask_same]

            # === 5. Compute epsilon for neighborhood objective ===
            if objective == 'neighborhood':
                k = 10
                interpolated_weights = []
                for i in range(k + 1):
                    alpha = int(i * len(X_train2) / k)
                    X_interp = np.concatenate((X_train1, X_train2[:alpha]))
                    y_interp = np.concatenate((y_train1, y_train2[:alpha]))

                    model = LogisticRegression(penalty='l2', solver='saga', max_iter=200, random_state=42)
                    model.fit(X_interp, y_interp.ravel())
                    w = np.hstack((model.intercept_, model.coef_.flatten()))
                    interpolated_weights.append(w)

                # Compute L∞ distances
                dist = np.linalg.norm(interpolated_weights[0] - interpolated_weights[-1], ord=np.inf)
                min_epsilon = dist / 5.0

                invariant_mask = []  # store whether prediction remains stable  
                for i, x in enumerate(X_test):
                    f = np.dot(w_base[1:], x) + w_base[0]           # model score
                    bound = min_epsilon * np.sum(np.abs(x))  # epsilon * ||x||₁
                    margin = np.abs(f)

                    # If margin > bound → prediction invariant under ε-perturbation
                    stable = margin > bound
                    invariant_mask.append(stable)
                invariant_mask = np.array(invariant_mask)
                variant_mask = ~invariant_mask
                print(f"Stable samples: {np.sum(invariant_mask)}, Variant samples: {np.sum(variant_mask)}")
                X_test = X_test[invariant_mask]
                y_test = y_test[invariant_mask]
                y_pred_full = y_pred_full[invariant_mask]
                y_pred_base = y_pred_base[invariant_mask]
            
            # Split test samples by prediction correctness
            mask_correct = (y_pred_base == y_test.values)
            mask_wrong = ~mask_correct
            print(f"Correct samples: {np.sum(mask_correct)}, Wrong samples: {np.sum(mask_wrong)}")

            # === 4. Compute bounds ===
            if b_type == 'cond':
                # Use the base model's training data; keep this domain fixed
                # when evaluating perturbations or the retrained model.
                bounds = self.evaluator.compute_bounds_conditional(X_train1, y_train1, y_pred_base)
            else:
                bounds = self.evaluator.compute_bounds_scalar(X_test)

            subsets = {
                'overall': (X_test, y_test, np.arange(len(X_test))),
                'correct': (X_test[mask_correct], y_test[mask_correct], np.flatnonzero(mask_correct)),
                'wrong':   (X_test[mask_wrong], y_test[mask_wrong], np.flatnonzero(mask_wrong))
            }

            # === 6. Evaluation for each subset ===
            for label, (X_sub, y_sub, subset_idx) in subsets.items():
                if len(X_sub) == 0:
                    continue

                subset_bounds = [bounds[i] for i in subset_idx]

                # Compute standard prime implicants
                # rpis = self.evaluator.compute_PIs(X_sub, w_base, subset_bounds)
                rpis = self.evaluator.compute_PIs_per_instance(X_sub, w_base, subset_bounds, n_jobs=n_jobs)

                # Select evaluation based on objective
                if objective == 'neighborhood':
                    # res = self.evaluator.neighborhood(X_sub, w1, rpis, bounds, min_epsilon)
                    res = self.evaluator.neighborhood_per_instance(X_sub, w_base, rpis, subset_bounds, min_epsilon, n_jobs=n_jobs)
                elif objective == 'retrain':
                    # res = self.evaluator.validity(X_sub, w2, rpis, bounds)
                    res = self.evaluator.validity_per_instance(X_sub, w_full, rpis, subset_bounds, n_jobs=n_jobs)
                elif objective == 'length':
                    res = self.evaluator.average_length(X_sub, rpis)
                elif objective == 'robustness':
                    res = self.evaluator.average_robustness(X_sub, rpis)
                else:
                    raise ValueError(f"Unknown objective: {objective}")

                # Append results to the corresponding dict
                target_dict = (
                    results_overall if label == 'overall'
                    else results_correct if label == 'correct'
                    else results_wrong
                )
                for key in res:
                    if key in target_dict:
                        target_dict[key].append(res[key])

        # === 7. Plot and save results ===
        title_map = {
            'neighborhood': 'L-inf Neighborhoods',
            'retrain': 'Retraining',
            'length': 'Average Length',
            'robustness': 'Average Robustness'
        }
        title = title_map.get(objective, objective.title())

        path_suffix = "cond" if b_type == 'cond' else None
        self.plot_and_save(dataset_name, results_overall, "overall", f"Overall {title}", path_suffix)
        self.plot_and_save_2(dataset_name, results_correct, results_wrong, "pred_based", f"Prediction-based {title}", path_suffix)


    def run2(self, dataset_name, n_splits=5, b_type='scalar'):
        '''
        Analyze maximal robustness vs length of PIs over n_splits cross-validation.
        '''
        X, y, _ = self.trainer.load_cv_data(dataset_name)

        # Initialize dictionaries to collect robustness values across folds
        pi_dict = {}

        for train_idx, test_idx in self.trainer.split_data(X, y, n_splits):
            X_train = self.trainer.select_rows(X, train_idx)
            X_test = self.trainer.select_rows(X, test_idx)
            y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

            model = self.trainer.train_model(X_train, y_train)
            w = self.trainer.get_weights(model)
            pred = model.predict(X_test)
            if b_type == 'cond':
                bounds = self.evaluator.compute_bounds_conditional(X_train, y_train, pred)
            else:
                bounds = self.evaluator.compute_bounds_scalar(X_test)
            pis_all = self.evaluator.compute_PIs_per_instance(X_test, w, bounds)

            # Collect robustness and lengths for PIs
            max_per_length = {}
            for PIs in pis_all:
                for robustness, length in [(PI[1], PI[2]) for PI in PIs]:
                    if length == 0:
                        continue
                    if length not in max_per_length:
                        max_per_length[length] = robustness
                    else:
                        max_per_length[length] = max(max_per_length[length], robustness)
            # Update pi_dict with max robustness per length
            for length, robustness in max_per_length.items():
                if length not in pi_dict:
                    pi_dict[length] = [robustness]
                else:
                    pi_dict[length].append(robustness)

        # Average robustness over folds
        pi_avg_robustness = {length: np.mean(robustness) for length, robustness in pi_dict.items()}
        # STD of robustness over folds
        pi_std_robustness = {length: np.std(robustness) for length, robustness in pi_dict.items()}
        print(f"PI Lengths: {list(pi_avg_robustness.keys())}")
        print(f"PI Avg Robustness: {list(pi_avg_robustness.values())}")
        print(f"PI Std Robustness: {list(pi_std_robustness.values())}")
        # Sort for plotting
        pi_avg_lengths_sorted = sorted(pi_avg_robustness.keys())

        if b_type == 'cond':
            path_suffix = "cond"
        else:
            path_suffix = None

        os.makedirs("figures/PI/l_vs_r", exist_ok=True)
        plt.figure(figsize=(4, 3), dpi=300)
        plt.plot(
            pi_avg_lengths_sorted, 
            [pi_avg_robustness[k] for k in pi_avg_lengths_sorted],
            marker='o',
            markersize=6,
            linewidth=2,
            color='tab:orange',
            label='Robustness'
        )
        x_vals = np.array(pi_avg_lengths_sorted).astype(int)
        plt.xticks(
            x_vals,
            [str(x) for x in x_vals],
            fontsize=10,
            rotation=45,
        )
        ax = plt.gca()
        ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
        plt.yticks(fontsize=10)
        plt.title(f"{dataset_name.capitalize()}", fontsize=14, fontweight='bold')
        plt.grid(True, linestyle='--', alpha=0.5)
        plt.tight_layout()
        plt.savefig(
            f"figures/PI/l_vs_r/length_robust_{dataset_name}{'_' + path_suffix if path_suffix else ''}.png",
            dpi=300,
            bbox_inches='tight'
        )
        plt.close()
        os.makedirs(f"output/PI/l_vs_r", exist_ok=True)
        np.savez(
            f"output/PI/l_vs_r/length_robust_{dataset_name}{'_' + path_suffix if path_suffix else ''}.npz",
            lengths=np.array(pi_avg_lengths_sorted),
            robustness=np.array([pi_avg_robustness[k] for k in pi_avg_lengths_sorted])
        )


    def run3(self, dataset_name, n_splits=5, b_type='scalar'):
        '''
        Compute average number and length of PIs per sample over n_splits cross-validation.
        '''
        X, y, _ = self.trainer.load_cv_data(dataset_name)
        nb_pis = []
        len_pis = []
        for train_idx, test_idx in self.trainer.split_data(X, y, n_splits):
            X_train = self.trainer.select_rows(X, train_idx)
            X_test = self.trainer.select_rows(X, test_idx)
            y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

            model = self.trainer.train_model(X_train, y_train)
            w = self.trainer.get_weights(model)
            pred = model.predict(X_test)
            if b_type == 'cond':
                bounds = self.evaluator.compute_bounds_conditional(X_train, y_train, pred)
            else:
                bounds = self.evaluator.compute_bounds_scalar(X_test)
            pis_all = self.evaluator.compute_PIs_per_instance(X_test, w, bounds)
            nb_pis.append(np.mean([len(pis) for pis in pis_all if pis]))
            len_pis.append(np.mean([np.mean([pi[2] for pi in pis]) for pis in pis_all if pis]))
        avg_nb_pis = np.mean(nb_pis)
        avg_len_pis = np.mean(len_pis)
        print(f"Average number of PIs over {n_splits} folds: {avg_nb_pis}")
        print(f"Average length of PIs over {n_splits} folds: {avg_len_pis}")


    def run4(self, dataset_name):
        """
        Visualize classifier neighborhoods with decision boundary (2D).
        """
        X, y, _ = self.trainer.load_data(dataset_name)
        X_train_raw, X_test_raw, y_train, y_test = self.trainer.inner_split(X, y)
        X_train, X_test, _ = self.trainer.scale_train_test(X_train_raw, X_test_raw)
        X_train_2d = X_train[:, 1:3]
        X_test_2d = X_test[:, 1:3]
        model_2d = self.trainer.train_model(X_train_2d, y_train)
        w = self.trainer.get_weights(model_2d) 
        w0, w1, w2 = w[0], w[1], w[2]

        # ---- Build 2D grid ----
        X_all_2d = np.vstack([X_train_2d, X_test_2d])
        x_min, x_max = X_all_2d[:, 0].min() - 0.1, X_all_2d[:, 0].max() + 0.1
        y_min, y_max = X_all_2d[:, 1].min() - 0.1, X_all_2d[:, 1].max() + 0.1
        xs = np.linspace(x_min, x_max, 400)

        def boundary_line(x, w_vec, b_):
            """Return y(x) for line (w · x + b = 0) in 2D."""
            # w_vec = [w1, w2]
            return -(w_vec[0] * x + b_) / w_vec[1]

        # Original decision boundary
        y_boundary = boundary_line(xs, np.array([w1, w2]), w0)

        # ---- Neighborhood in parameter space (L∞ ball) ----
        eps = 0.5  # you can make this an argument if you like

        corners = []
        for db in (-eps, eps):
            for dw1 in (-eps, eps):
                for dw2 in (-eps, eps):
                    corners.append((w0 + db, w1 + dw1, w2 + dw2))

        # For each corner, compute the corresponding boundary line
        all_ys = []
        for b_c, w1_c, w2_c in corners:
            # Avoid division by 0 if a perturbed w2 is (almost) zero
            if np.isclose(w2_c, 0.0):
                continue
            all_ys.append(boundary_line(xs, np.array([w1_c, w2_c]), b_c))

        all_ys = np.array(all_ys)
        y_min_tube = all_ys.min(axis=0)
        y_max_tube = all_ys.max(axis=0)

        # Compute robustness levels (already done)
        bounds = self.evaluator.compute_bounds_scalar(X_test_2d)
        pis_all = self.evaluator.compute_PIs_per_instance(X_test_2d, w, bounds)

        # Pick for each instance the highest robustness among all its PIs
        robustness_levels = np.array([
            max(PI[1] for PI in PIs)
            for PIs in pis_all
        ])

        norm = plt.Normalize(vmin=np.min(robustness_levels), vmax=np.max(robustness_levels))
        cmap = cm.get_cmap('rainbow')

         # ---- Plot ----
        plt.figure(figsize=(5, 4))
        plt.fill_between(xs, y_min_tube, y_max_tube, alpha=0.2)
        plt.plot(xs, y_boundary, linewidth=2, color='black')
        idx0 = (y_test == 0)
        idx1 = (y_test == 1)
        sc0 = plt.scatter(
            X_test_2d[idx0, 0],
            X_test_2d[idx0, 1],
            s=40,
            c=robustness_levels[idx0],
            cmap=cmap,
            norm=norm,
            alpha=0.8,
            marker='o',
            label='Class 0'
        )
        plt.scatter(
            X_test_2d[idx1, 0],
            X_test_2d[idx1, 1],
            s=40,
            c=robustness_levels[idx1],
            cmap=cmap,
            norm=norm,
            alpha=0.5,
            marker='^',
            label='Class 1'
        )
        cbar = plt.colorbar(sc0)
        # cbar.set_label("Robustness level (ε*)")
        plt.xlim(x_min, x_max)
        plt.ylim(y_min, y_max)
        plt.xticks([])
        plt.yticks([])
        plt.xlabel("Feature 1", fontsize=14)
        plt.ylabel("Feature 2", fontsize=14)
        plt.legend(loc="best", fontsize=10)
        plt.tight_layout()
        plt.savefig(f"figures/CLASSIFICATION/{dataset_name}_decision_boundary.png",
                    dpi=300)
        plt.close()


    def sample_analysis(self, dataset_name, sample_id=0):
        X, y, _ = self.trainer.load_data(dataset_name)
        valid_mask = (X.iloc[:, [1, 2, 5]] != 0).all(axis=1)
        X = X[valid_mask]
        y = y[valid_mask]
        print(X.shape[0])
        X_train_raw, X_test_raw, y_train, y_test = self.trainer.inner_split(X, y)
        X_train, X_test, scaler = self.trainer.scale_train_test(X_train_raw, X_test_raw)
        model1 = self.trainer.train_model(X_train, y_train)  # For PIs
        w1 = self.trainer.get_weights(model1)
        y_pred = model1.predict(X_test)

        # Get selected sample
        x_sample = X_test[sample_id].reshape(1, -1)
        x_sample_orig = scaler.inverse_transform(x_sample)
        x_limit_scaled = np.ones((1, scaler.n_features_in_))
        x_limit_original = scaler.inverse_transform(x_limit_scaled)

        # Compute bounds
        bounds = self.evaluator.compute_bounds_scalar(X_test)
        # bounds = self.evaluator.compute_bounds(X_test)
        bounds_cond = self.evaluator.compute_bounds_conditional(X_train, y_train, y_pred)

        # Compute PIs for the sample
        pis = self.evaluator.compute_PIs(x_sample, w1, bounds[sample_id])
        cpis = self.evaluator.compute_cPIs(x_sample, w1, [bounds_cond[sample_id]])

        # Convert bounds to original scale
        # bounds_sample = np.array(bounds).T  # Shape: (2, n_features)
        # bounds_original = scaler.inverse_transform(bounds_sample)
        # bounds_original = bounds_original.T  # Shape: (n_features, 2)

        # Convert to shape (2, n_features): rows are [lower_bounds, upper_bounds]
        bounds_cond_sample = np.array(bounds_cond[sample_id]).T  # Shape: (2, n_features)
        bounds_cond_original = scaler.inverse_transform(bounds_cond_sample)  # Shape: (2, n_features)
        bounds_cond_original = bounds_cond_original.T  # Shape: (n_features, 2)

        print("=== Sample Analysis ===")
        print(f"y_pred: {y_pred[sample_id]}")
        print(f"y_true: {y_test.iloc[sample_id]}")
        print(f"y_score:{w1[0] + np.dot(w1[1:], X_test[sample_id])}")
        print(f"bounds: {np.float64(bounds[sample_id])}")
        # print(f"bounds_original: {bounds_original}")
        print(f"bounds_cond: {np.float64(bounds_cond[sample_id])}")
        print(f"bounds_cond_original: {bounds_cond_original}")
        print(f"sample: {X_test[sample_id]}")
        print(f"sample_orig: {x_sample_orig}")
        print(f"upper_bound: {x_limit_original}")
        print(f"w1: {w1[1:]}")
        print(f"PIs: {pis}")
        print(f"cPIs: {cpis}")

        # for i, x in enumerate(X_test[:]):
        #     if y_pred[i] == 0 and y_test.iloc[i] == 1:
        #         # Get selected sample
        #         x_sample = X_test[i].reshape(1, -1)

        #         # Compute bounds
        #         bounds = self.evaluator.compute_scalar_bounds(X_test)
        #         bounds_cond = self.evaluator.compute_bounds_conditional(X_train, y_train, y_pred)

        #         # Compute PIs for the sample
        #         pis = self.evaluator.compute_PIs(x_sample, w1, bounds[i])
        #         cpis = self.evaluator.compute_cPIs(x_sample, w1, [bounds_cond[i]])
        #         print("=== Sample Analysis ===")
        #         print(f"y_pred: {y_pred[i]}")
        #         print(f"y_true: {y_test.iloc[i]}")
        #         print(f"Index : {i}")
        #         print(f"bounds: {bounds[i]}")
        #         print(f"bounds_cond: {np.float64(bounds_cond[i])}")
        #         print(f"sample: {X_test[i]}")
        #         print(f"PIs: {pis}")
        #         print(f"cPIs: {cpis}")


    def plot_and_save(self, dataset_name, results, folder, ylabel, path_suffix):
        if results.get('epsilon'):
            x_vals = np.mean(results['epsilon'], axis=0)
        else:
            x_vals = list(range(0, 101, 10))
        os.makedirs(f"figures/PI/{folder}", exist_ok=True)
        plt.figure(figsize=(4, 3), dpi=300)

        plt.plot(x_vals, np.mean(results['rpi'], axis=0), marker='o', markersize=4, linewidth=2, c='tab:orange')
        plt.plot(x_vals, np.mean(results['lpi'], axis=0), marker='o', markersize=4, linewidth=2, c='tab:green')
        plt.plot(x_vals, np.mean(results['upi'], axis=0), marker='o', markersize=4, linewidth=2, c='tab:blue')

        plt.title(f"{dataset_name.capitalize()}", fontsize=14, fontweight='bold')
        if not results.get('epsilon'):
            plt.xticks(
                x_vals,
                ["Top-1"] + [f"{x}%" for x in x_vals[1:]],
                fontsize=10,
                rotation=45
            )
        ax = plt.gca()
        ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
        plt.yticks(fontsize=10)
        plt.grid(True, linestyle='--', alpha=0.5)
        plt.tight_layout()
        plt.savefig(
            f"figures/PI/{folder}/{ylabel.lower().replace(' ', '_')}_{dataset_name}{('_' + path_suffix) if path_suffix else ''}.png",
            dpi=300,
            bbox_inches='tight'
        )
        plt.close()
        os.makedirs(f"output/PI/{folder}", exist_ok=True)
        np.savez(
                f"output/PI/{folder}/{ylabel.lower().replace(' ', '_')}_{dataset_name}{('_' + path_suffix) if path_suffix else ''}.npz",
                results=results
            )
        

    def plot_and_save_2(self, dataset_name, results1, results2, folder, ylabel, path_suffix):
        if results1.get('epsilon'):
            x_vals = np.mean(results1['epsilon'], axis=0)
        else:
            x_vals = list(range(0, 101, 10))
        
        os.makedirs(f"figures/PI/{folder}", exist_ok=True)
        plt.figure(figsize=(4, 3), dpi=300)
        plt.plot(x_vals, np.mean(results1['rpi'], axis=0), marker='o', markersize=4, linewidth=2, c='tab:orange')
        plt.plot(x_vals, np.mean(results1['lpi'], axis=0), marker='o', markersize=4, linewidth=2, c='tab:green')
        plt.plot(x_vals, np.mean(results1['upi'], axis=0), marker='o', markersize=4, linewidth=2, c='tab:blue')
        if results2.get('rpi') != []:
            plt.plot(x_vals, np.mean(results2['rpi'], axis=0), marker='o', markersize=4, linewidth=2, c='tab:orange', linestyle='--')
        if results2.get('lpi') != []:
            plt.plot(x_vals, np.mean(results2['lpi'], axis=0), marker='o', markersize=4, linewidth=2, c='tab:green', linestyle='--')
        if results2.get('upi') != []:
            plt.plot(x_vals, np.mean(results2['upi'], axis=0), marker='o', markersize=4, linewidth=2, c='tab:blue', linestyle='--')
        plt.title(f"{dataset_name.capitalize()}", fontsize=14, fontweight='bold')
        if not results1.get('epsilon'):
            plt.xticks(
                x_vals,
                ["Top-1"] + [f"{x}%" for x in x_vals[1:]],
                fontsize=10,
                rotation=45
            )
        ax = plt.gca()
        ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
        plt.yticks(fontsize=10)
        plt.grid(True, linestyle='--', alpha=0.5)
        plt.tight_layout()
        plt.savefig(f"figures/PI/{folder}/{ylabel.lower().replace(' ', '_')}_{dataset_name}{('_' + path_suffix) if path_suffix else ''}.png", dpi=300, bbox_inches='tight')
        plt.close()

        os.makedirs(f"output/PI/{folder}", exist_ok=True)
        # Save the parameter results
        np.savez(
            f"output/PI/{folder}/{ylabel.lower().replace(' ', '_')}_{dataset_name}{('_' + path_suffix) if path_suffix else ''}.npz",
            correct=results1,
            wrong=results2
        )   
