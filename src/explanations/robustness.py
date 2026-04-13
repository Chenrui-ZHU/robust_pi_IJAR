import src.explanations.piXp as pi
import src.explanations.robustness as rs

import numpy as np
import math


# --------------
# Helper functions
# --------------
def compute_bounds(x, x_bounds):
    # Process x_bounds: if a tuple is provided, use it for all features;
    # otherwise, assume x_bounds is a list with one (lb, ub) per feature.
    if isinstance(x_bounds, tuple) or (isinstance(x_bounds, list) and len(x_bounds) == 2 and not isinstance(x_bounds[0], tuple)):
        lb, ub = x_bounds
        bounds = [(lb, ub)] * len(x)
    else:
        bounds = x_bounds
    return bounds


def compute_A_and_B(x, w, Ex, optimal_x):
    Q = len(x)

    free_indices = [q for q in range(1, Q + 1) if q not in Ex]
    
    A_fixed = sum(w[q] * x[q - 1] for q in Ex)
    B_fixed = sum(abs(x[q - 1]) for q in Ex)
    A_free = sum(w[q] * optimal_x[q - 1] for q in free_indices)
    B_free = sum(abs(optimal_x[q - 1]) for q in free_indices)
    
    A_total = w[0] + A_fixed + A_free
    B_total = 1 + B_fixed + B_free
    return A_total, B_total


def compute_g_x(f_x, epsilon, A, B):
    if f_x >= 0: return A - B * epsilon
    return A + B * epsilon


def compute_worst_score(x, w, Ex, bounds, epsilon, f_x):
    Q = len(x)
    if(f_x >= 0):
        f1 = w[0] - epsilon
        f2 = 0
        for q in range(1, Q + 1): 
            if q not in Ex:
                lb_q, ub_q = bounds[q - 1]
                f2 += min(ub_q * (w[q]-epsilon), lb_q * (w[q]+epsilon), ub_q * (w[q]+epsilon), lb_q * (w[q]-epsilon))
            else:
                f1 += min((w[q]-epsilon) * x[q - 1], (w[q]+epsilon) * x[q - 1])
    else:
        f1 = w[0] + epsilon
        f2 = 0
        for q in range(1, Q + 1): 
            if q not in Ex:
                lb_q, ub_q = bounds[q - 1]
                f2 += max(ub_q * (w[q]-epsilon), lb_q * (w[q]+epsilon), ub_q * (w[q]+epsilon), lb_q * (w[q]-epsilon))
            else:
                f1 += max((w[q]-epsilon) * x[q - 1], (w[q]+epsilon) * x[q - 1])
    return round(f1 + f2, 8)


# --------------
# Main functions to find maximal epsilon for a given instance, weights, PI, and bounds.
# --------------
def find_approx_max_epsilon_unit_bounds(x, w, Ex, tol=1e-6):
    """
    Find the maximal epsilon for a given instance x, weights w, prime implicant Ex, and target value g_x.

    Args:
        x (np.array): Input feature vector.
        w (np.array): Weights vector (including bias term w0 at index 0).
        Ex (list): Prime implicant indices (1-based indexing for features).
        tol (float): Tolerance for convergence.

    Returns:
        float: The maximal epsilon.
    """
    Q = len(x)  # Number of features
    w0 = w[0]   # Bias term
    wp = w[1:]  # Weights for features

    f_x = w0 + sum(w_q * x_q for w_q, x_q in zip(wp, x))
    prime_contribution = w0 + sum(w[q] * x[q - 1] for q in Ex)
    sum_x_prime = sum(x[q - 1] for q in Ex)

    non_prime_indices = [q for q in range(1, Q + 1) if q not in Ex]
    non_prime_weights = [w[q] for q in non_prime_indices]

    if not non_prime_weights:
        return 0.0

    def compute_A_and_B(epsilon_):
        """Compute A and B for a given epsilon."""
        A = prime_contribution
        B = sum_x_prime + 1

        if f_x >= 0:
            A += sum(w[q] for q in non_prime_indices if epsilon_ > w[q])
            B += sum(1 for q in non_prime_indices if epsilon_ > w[q])
        else:
            A += sum(w[q] for q in non_prime_indices if epsilon_ > -w[q])
            B += sum(1 for q in non_prime_indices if epsilon_ > -w[q])

        return A, B

    # Initialize epsilon
    epsilon = 0.0
    for _ in range(100):  # Limit iterations to ensure no infinite loop
        A, B = compute_A_and_B(epsilon)
        new_epsilon = A / B if f_x >= 0 else -A / B

        # Check for convergence
        if abs(new_epsilon - epsilon) < tol and new_epsilon > epsilon:
            return round(new_epsilon, 8)
        
        epsilon = new_epsilon

    return round(epsilon, 8)  # Return the maximal epsilon rounded to 8 decimals


def find_approx_max_epsilon_general_bounds(x, w, Ex, x_bounds, tol=1e-6):
    """
    Find the maximal epsilon approximately for a given instance x, weights w, prime implicant Ex, and feature bounds x_bounds.

    Args:
        x (np.array): Input feature vector.
        w (np.array): Weights vector (including bias term w0 at index 0).
        Ex (list): Prime implicant indices (1-based indexing for features).
        x_bounds (tuple or list of tuples): Feature bounds for each feature. If a tuple is provided,
            it is used for all features; otherwise, it is assumed to be a list with one (lb, ub) per feature.
        tol (float): Tolerance for convergence.

    Returns:
        float: The approximate value of maximal epsilon.
    """
    Q = len(x)
    w0 = w[0]
    wp = w[1:]
    f_x = w0 + sum(w_q * x_q for w_q, x_q in zip(wp, x))
  
    bounds = compute_bounds(x, x_bounds)
    free_indices = [q for q in range(1, Q + 1) if q not in Ex]
    if not free_indices:
        return 0.0

    # Compute contributions from free features and collect candidate epsilon intervals.
    def compute_intervals():
        eps_intervals = []
        for q in free_indices:
            lower, upper = bounds[q - 1]
            if lower + upper != 0:
                # Compute candidate epsilon threshold.
                eps_mid = (w[q] * (lower - upper) / (abs(lower) - abs(upper))) if f_x >= 0 else (-w[q] * (lower - upper) / (abs(lower) - abs(upper)))
                if eps_mid > 0:
                    eps_intervals.append(eps_mid)
        return eps_intervals

    # epsilons = compute_epsilons_lemma_2(w, Ex, bounds)
    epsilons = compute_intervals()
    if not epsilons:
        epsilon_max = 5
    else:
        epsilon_max = max(epsilons)
    epsilon_min = 0.0
    # find a possible interval to search
    while(True):
        g_x = compute_worst_score(x, w, Ex, bounds, epsilon_max,f_x)
        if (f_x >=0 and g_x < 0) or (f_x <= 0 and g_x > 0):
            break
        epsilon_max += epsilon_max
        epsilon_min = epsilon_max
    epsilon_star = epsilon_min + (epsilon_max - epsilon_min) / 2.0

    step_size = int(math.log2(epsilon_max/tol)) + 3

    for i in range(step_size):
        g_x = compute_worst_score(x, w, Ex, bounds, epsilon_star,f_x)
        if f_x >= 0:
            if g_x < 0:
                epsilon_max = epsilon_star
            else:
                epsilon_min = epsilon_star
        else:
            if g_x < 0:
                epsilon_min = epsilon_star
            else:
                epsilon_max = epsilon_star
        epsilon_star = epsilon_min + (epsilon_max - epsilon_min) / 2.0

    return round(epsilon_star, 8) 


def find_exact_max_epsilon_unit_bounds(x, w, Ex):
    """
    Find the maximal epsilon for a given instance x, weights w, and prime implicant Ex.

    Args:
        x (np.array): Input feature vector.
        w (np.array): Weights vector (including bias term w0 at index 0).
        Ex (list): Prime implicant indices (1-based indexing for features).

    Returns:
        float: The maximal epsilon.
    """
    Q = len(x)  # Number of features
    w0 = w[0]   # Bias term
    wp = w[1:]  # Weights for features

    # Calculate the initial contributions from prime implicant features
    prime_contribution = w0 + sum(w[q] * x[q - 1] for q in Ex)
    sum_x_prime = sum(x[q - 1] for q in Ex)
    f_x = w0 + sum(w_q * x_q for w_q, x_q in zip(wp, x))

    # Separate non-prime implicant weights and indices
    non_prime_indices = [q for q in range(1, Q + 1) if q not in Ex]
    non_prime_weights = [w[q] for q in non_prime_indices]

    def compute_A_and_B(epsilon_):
        A = prime_contribution
        B = sum_x_prime + 1

        if f_x >= 0:
            A += sum(w[q] for q in non_prime_indices if epsilon_ > w[q])
            B += sum(1 for q in non_prime_indices if epsilon_ > w[q])
        else:
            A += sum(w[q] for q in non_prime_indices if epsilon_ > -w[q])
            B += sum(1 for q in non_prime_indices if epsilon_ > -w[q])

        return A, B

    # Sort non-prime implicant weights
    sorted_weights = sorted(
        [(i, weight) for i, weight in enumerate(non_prime_weights) if weight > 0],
        key=lambda x: x[1]
    )
    # Initialize epsilon
    # epsilon = min((w for w in non_prime_weights if w > 0), default=math.inf)
    epsilon = 0.0
    true_epsilon = 0.0

    if not non_prime_indices:
        return 0.0
    
    if not sorted_weights:
        A_, B_ = compute_A_and_B(epsilon)
        return round(A_ / B_,8) if f_x >= 0 else round(-A_ / B_, 8)
    
    for idx, weight in sorted_weights:
        A, B = compute_A_and_B(weight)
        g_x = A - B * weight if f_x >= 0 else A + B * weight

        if (f_x >= 0 and g_x < 0) or (f_x < 0 and g_x > 0):
            true_epsilon = A / B if f_x >= 0 else -A / B
            break

        epsilon = weight

        # Handle the case where only one weight is present
        if len(sorted_weights) == 1:
            A, B = compute_A_and_B(epsilon + 0.1 if f_x >= 0 else epsilon)
            true_epsilon = A / B if f_x >= 0 else -A / B

    return round(true_epsilon, 8)  # Return epsilon rounded to 8 decimals


def find_exact_max_epsilon_general_bounds(x, w, Ex, x_bounds, tol=1e-12):
    """
    Compute the exact maximal epsilon* for a given implicant Ex under L_infinity
    perturbations of the linear model parameters, with bounded feature domains.

    This implementation follows the paper's piecewise-linear formulation:
        F_eps(x_E) = A(eps) - eps * B(eps)
    after reducing both classes to the same "margin-preservation" problem.

    Parameters
    ----------
    x : array-like of shape (Q,)
        Input instance.
    w : array-like of shape (Q+1,)
        Weight vector, with bias/intercept at index 0.
    Ex : iterable of int
        Implicant feature indices, using 1-based indexing.
    x_bounds : tuple(lb, ub) or list of tuples
        If a single tuple is provided, it is used for all features.
        Otherwise, x_bounds[q] = (lb_q, ub_q) for feature q (0-based).
    tol : float
        Numerical tolerance.

    Returns
    -------
    float
        Exact maximal epsilon*, rounded to 8 decimals.
        Returns 0.0 if Ex is not even nominally valid.
    """
    x = np.asarray(x, dtype=float)
    w = np.asarray(w, dtype=float)

    Q = len(x)
    if len(w) != Q + 1:
        raise ValueError("w must have length Q+1 (bias + Q feature weights).")

    Ex = set(Ex)
    if any(q < 1 or q > Q for q in Ex):
        raise ValueError("Ex must contain 1-based feature indices in {1, ..., Q}.")

    bounds = compute_bounds(x, x_bounds)

    # ------------------------------------------------------------------
    # Reduce both classes to the same robust-margin condition.
    #
    # If f_x >= 0, we need:
    #     inf_{w', x_free} f_{w'}(x_E, x_free) >= 0
    #
    # If f_x < 0, we need:
    #     sup_{w', x_free} f_{w'}(x_E, x_free) <= 0
    # which is equivalent to
    #     inf_{w', x_free} (-f_{w'}(x_E, x_free)) >= 0
    #
    # So we work with s * f, where s = +1 for class 1 and s = -1 for class 0.
    # ------------------------------------------------------------------
    f_x = w[0] + np.dot(w[1:], x)
    s = 1.0 if f_x >= 0 else -1.0

    # Fixed part: bias + implicant features
    A = s * w[0]
    B = 1.0  # contribution of the bias perturbation

    for q in Ex:
        q0 = q - 1
        A += s * w[q] * x[q0]
        B += abs(x[q0])

    # Free features
    free_features = [q for q in range(1, Q + 1) if q not in Ex]

    # For each free feature, we choose between the two affine functions
    #   L_lb(eps) = s*w_q*lb - eps*|lb|
    #   L_ub(eps) = s*w_q*ub - eps*|ub|
    # The active endpoint can switch only once, at the breakpoint where they are equal.
    current_choice = {}   # q0 -> current endpoint value at the current interval
    switch_events = []    # list of (breakpoint, q0, old_value, new_value)

    for q in free_features:
        q0 = q - 1
        lb, ub = bounds[q0]
        w_eff = s * w[q]

        # Endpoint active at epsilon = 0
        v_lb_0 = w_eff * lb
        v_ub_0 = w_eff * ub

        if v_lb_0 <= v_ub_0:
            cur = lb
            oth = ub
        else:
            cur = ub
            oth = lb

        current_choice[q0] = cur
        A += w_eff * cur
        B += abs(cur)

        # Breakpoint where:
        #   w_eff * lb - eps * |lb| = w_eff * ub - eps * |ub|
        # hence
        #   eps = w_eff * (lb - ub) / (|lb| - |ub|)
        denom = abs(lb) - abs(ub)
        if abs(denom) > tol:
            bp = w_eff * (lb - ub) / denom
            if bp > tol:
                switch_events.append((bp, q0, cur, oth))

    # If Ex is not even nominally an implicant, robustness is 0.
    if A <= tol:
        return 0.0

    # No switch at all: single linear segment
    if not switch_events:
        eps_star = A / B
        return round(max(0.0, eps_star), 8)

    # ------------------------------------------------------------------
    # Merge equal/near-equal breakpoints, since all features with the same
    # breakpoint must switch together.
    # ------------------------------------------------------------------
    switch_events.sort(key=lambda t: t[0])

    grouped_events = []
    current_bp = switch_events[0][0]
    current_group = [switch_events[0]]

    for ev in switch_events[1:]:
        bp = ev[0]
        if abs(bp - current_bp) <= tol:
            current_group.append(ev)
        else:
            grouped_events.append((current_bp, current_group))
            current_bp = bp
            current_group = [ev]

    grouped_events.append((current_bp, current_group))

    # ------------------------------------------------------------------
    # Scan intervals:
    # on each interval [prev_bp, bp], F_eps = A - eps*B is linear.
    # The root on that interval is eps = A / B.
    # ------------------------------------------------------------------
    prev_bp = 0.0

    for bp, group in grouped_events:
        eps_root = A / B

        # Root occurs before the next breakpoint
        if eps_root <= bp + tol:
            eps_star = max(prev_bp, eps_root)
            return round(max(0.0, eps_star), 8)

        # Otherwise cross this breakpoint and update only the delta
        for _, q0, old_val, new_val in group:
            # Skip if already numerically switched
            if abs(current_choice[q0] - old_val) <= tol:
                w_eff = s * w[q0 + 1]
                A += w_eff * (new_val - old_val)
                B += abs(new_val) - abs(old_val)
                current_choice[q0] = new_val

        prev_bp = bp

    # Last interval [prev_bp, +inf)
    eps_root = A / B
    eps_star = max(prev_bp, eps_root)
    return round(max(0.0, eps_star), 8)


# --------------
# Main functions to find robust PIs of existing candidates given an epsilon.
# --------------
def find_robust_PI_given_epsilon(x, w, x_bounds, epsilon):
    """
    Find a prime robust implicant (PI) for the given sample such that the candidate's
    maximum robustness (ε*) exceeds the given threshold, while the parent candidate's
    ε* is below the threshold. This is done by traversing the PI tree generated by the
    log-linear time delay algorithm.

    Args:
        sample (list or np.array): The input instance (e.g. normalized to [-1,1]).
        w (list or np.array): The weight vector (first element is the intercept).
        x_bounds (list): A list of tuples [(lb1, ub1), (lb2, ub2), ...] for each feature.
        epsilon_threshold (float): The target robustness threshold.

    Returns:
        list: A candidate prime robust implicant (as a list of 1-based feature indices) 
              such that its computed ε* is greater than epsilon_threshold while its parent's
              ε* is below epsilon_threshold, or None if no such candidate is found.
    """
    # Number of features (excluding intercept)
    Q = len(x)
    w0 = w[0]
    wp = w[1:]
    et = 1e-6  # Error tolerance for convergence
    
    f_x = w[0] + sum(w_q * x_q for w_q, x_q in zip(wp, x))
    # First, compute improvement values "r" as in the bounded log-linear delay algorithm.
    if f_x >= 0:
        # For positive branch: worst-case assignment is: if weight < 0 use upper bound; else use lower bound.
        r = [abs(wq * (x - (ub if wq < 0 else lb)))
             for wq, x, (lb, ub) in zip(wp, x, x_bounds)]
    else:
        # For negative branch: worst-case assignment is: if weight >= 0 use upper bound; else use lower bound.
        r = [abs(wq * ((ub if wq >= 0 else lb) - x))
             for wq, x, (lb, ub) in zip(wp, x, x_bounds)]
    
    # Order features by improvement (largest first)
    sorted_indices = list(np.argsort(r)[::-1])

    if isinstance(x_bounds, tuple) or (isinstance(x_bounds, list) and len(x_bounds) == 2 and not isinstance(x_bounds[0], tuple)):
        lower, upper = x_bounds
        bounds = [(lower, upper)] * len(x)
    else:
        bounds = x_bounds

    if f_x >= 0:
        initial_f_E = w0 + sum(w_q * (ub if w_q < 0 else lb) for w_q, (lb, ub) in zip(wp, bounds))
    else:
        initial_f_E = w0 + sum(w_q * (ub if w_q >= 0 else lb) for w_q, (lb, ub) in zip(wp, bounds))
    
    def search(current_set, current_f_E, index):
        """
        Recursive search function that properly propagates results.
        Returns: list of indices if a valid PI is found, None otherwise
        """
        # Check if current set is a valid robust PI
        if (f_x >= 0 and current_f_E >= 0) or (f_x <= 0 and current_f_E <= 0):
            if current_set and pi.verify_robust_PI_bounded(x, w, current_set, x_bounds, epsilon)[1]:
                return current_set[:]  # Return a copy of the current set
          
        # Base case: if we've exhausted all features
        if index >= len(sorted_indices):
            return None
            
        # Compute the upper bound for this branch
        remaining_features = sorted_indices[index:]
        remaining_f_E = sum(r[i] for i in remaining_features) if f_x >= 0 else sum(-r[i] for i in remaining_features)
        branch_upper_bound = current_f_E + remaining_f_E
        
        # Prune if branch can't lead to valid implicant
        if (f_x >= 0 and branch_upper_bound < 0) or (f_x <= 0 and branch_upper_bound > 0):
            return None

        # Try including the current feature
        feature_idx = sorted_indices[index]
        new_f_E = current_f_E + (r[feature_idx] if f_x >= 0 else -r[feature_idx])
        current_set.append(int(feature_idx) + 1)  # Convert to 1-based indexing
        
        # Check the include branch
        result = search(current_set, new_f_E, index + 1)
        if result is not None:
            return result
            
        # Backtrack and try excluding the current feature
        current_set.pop()
        result = search(current_set, current_f_E, index + 1)
        return result
    
    # Start the recursion from an empty candidate
    return search([], initial_f_E, 0)


def find_all_robust_PIs_given_epsilon(x, w, x_bounds, epsilon):
    """
    Find all prime robust implicants (PIs) for the given sample such that each candidate's
    maximum robustness (ε*) exceeds the given threshold.

    Args:
        sample (list or np.array): The input instance (e.g. normalized to [-1,1]).
        w (list or np.array): The weight vector (first element is the intercept).
        x_bounds (list): A list of tuples [(lb1, ub1), (lb2, ub2), ...] for each feature.
        epsilon_threshold (float): The target robustness threshold.

    Returns:
        list: A list of prime robust implicants (each as a list of 1-based feature indices) 
              such that their computed ε* is greater than epsilon_threshold.
    """
    # Number of features (excluding intercept)
    Q = len(x)
    w0 = w[0]
    wp = w[1:]
    et = 1e-6  # Error tolerance for convergence
    
    f_x = w[0] + sum(w_q * x_q for w_q, x_q in zip(wp, x))
    # First, compute improvement values "r" as in the bounded log-linear delay algorithm.
    if f_x >= 0:
        # For positive branch: worst-case assignment is: if weight < 0 use upper bound; else use lower bound.
        r = [abs(wq * (x - (ub if wq < 0 else lb)))
             for wq, x, (lb, ub) in zip(wp, x, x_bounds)]
    else:
        # For negative branch: worst-case assignment is: if weight >= 0 use upper bound; else use lower bound.
        r = [abs(wq * ((ub if wq >= 0 else lb) - x))
             for wq, x, (lb, ub) in zip(wp, x, x_bounds)]
    
    # Order features by improvement (largest first)
    sorted_indices = list(np.argsort(r)[::-1])

    if isinstance(x_bounds, tuple) or (isinstance(x_bounds, list) and len(x_bounds) == 2 and not isinstance(x_bounds[0], tuple)):
        lower, upper = x_bounds
        bounds = [(lower, upper)] * len(x)
    else:
        bounds = x_bounds

    if f_x >= 0:
        initial_f_E = w0 + sum(w_q * (ub if w_q < 0 else lb) for w_q, (lb, ub) in zip(wp, bounds))
    else:
        initial_f_E = w0 + sum(w_q * (ub if w_q >= 0 else lb) for w_q, (lb, ub) in zip(wp, bounds))
    
    # List to store all found robust PIs
    robust_PIs = []
    
    def search(current_set, current_f_E, index):
        """
        Recursive search function that finds all robust PIs.
        Stores results in robust_PIs list.
        """
        # Check if current set is a valid robust PI
        if (f_x >= 0 and current_f_E >= 0) or (f_x <= 0 and current_f_E <= 0):
            if current_set and pi.verify_robust_PI_bounded(x, w, current_set, x_bounds, epsilon)[1]:
                robust_PIs.append(current_set[:])  # Add a copy of the current set
                return  # Continue searching for other PIs
          
        # Base case: if we've exhausted all features
        if index >= len(sorted_indices):
            return
            
        # Compute the upper bound for this branch
        remaining_features = sorted_indices[index:]
        remaining_f_E = sum(r[i] for i in remaining_features) if f_x >= 0 else sum(-r[i] for i in remaining_features)
        branch_upper_bound = current_f_E + remaining_f_E
        
        # Prune if branch can't lead to valid implicant
        if (f_x >= 0 and branch_upper_bound < 0) or (f_x <= 0 and branch_upper_bound > 0):
            return

        # Try including the current feature
        feature_idx = sorted_indices[index]
        new_f_E = current_f_E + (r[feature_idx] if f_x >= 0 else -r[feature_idx])
        current_set.append(feature_idx + 1)  # Convert to 1-based indexing
        
        # Explore include branch
        search(current_set, new_f_E, index + 1)
            
        # Backtrack and try excluding the current feature
        current_set.pop()
        search(current_set, current_f_E, index + 1)
    
    # Start the recursion from an empty candidate
    search([], initial_f_E, 0)
    
    # Return all found robust PIs
    return robust_PIs


# --------------
# Main function to find a prime robust I given an epsilon.
# --------------
def find_prime_robust_I_in_log_linear_time_general_bounds(x, w, x_bounds, epsilon):
    """
    Log-linear time algorithm to find a robust prime implicant for a linear model 
    under weight perturbation bounded by epsilon and interval-bounded features.

    Args:
        x (list or array): The input instance vector.
        w (list or array): The weights vector for the linear model, where w[0] is the intercept.
        x_bounds: Either a tuple (l, u) representing shared feature bounds, or a list 
                  of tuples [(l1, u1), (l2, u2), ...] specifying bounds per feature.
        epsilon (float): The maximum allowed weight perturbation (L∞-ball).
    
    Returns:
        E (list): Robust prime implicant as a list of 1-based feature indices.
    """
    w0 = w[0]      # Intercept term
    wp = w[1:]     # Feature weights
    E = []         # Robust prime implicant (1-based indices)
    Q = len(x)

    # Handle bounds: apply to all if single tuple, or element-wise if list
    if isinstance(x_bounds, tuple) or (isinstance(x_bounds, list) and len(x_bounds) == 2 and not isinstance(x_bounds[0], tuple)):
        bounds = [x_bounds] * Q
    else:
        bounds = x_bounds

    # Compute nominal score f(x)
    f_x = w0 + sum(w_q * x_q for w_q, x_q in zip(wp, x))

    def r_q_epsilon(wq, xq, lb, ub, eps):
        # Explore four extreme cases of (w_q ± ε)(x_q or lb/ub)
        candidates = []
        for sgn in [-1, 1]:
            wq_prime = wq + sgn * eps
            if f_x >= 0:
                xq_worst = ub if wq_prime < 0 else lb
                val = wq_prime * xq - wq_prime * xq_worst
            else:
                xq_worst = lb if wq_prime < 0 else ub
                val = wq_prime * xq_worst - wq_prime * xq
            candidates.append(val)
        if f_x >= 0:
            return min(candidates)
        else:
            return max(candidates)

    r_eps = []
    for q in range(Q):
        wq, xq = wp[q], x[q]
        lb, ub = bounds[q]
        r = r_q_epsilon(wq, xq, lb, ub, epsilon)
        r_eps.append(r)

    # Compute worst-case robust score: use same perturbation logic
    g_eps = w0
    for q in range(Q):
        lb, ub = bounds[q]
        wq = wp[q]
        # w_q' ∈ [w_q - ε, w_q + ε]
        if f_x >= 0:
            wq_prime = wq - epsilon
            xq_prime = ub if wq_prime < 0 else lb
        else:
            wq_prime = wq + epsilon
            xq_prime = lb if wq_prime < 0 else ub
        g_eps += wq_prime * xq_prime

    # Sort indices by decreasing r_q^ε
    sorted_indices = np.argsort(r_eps)[::-1]

    # Add features incrementally until threshold is crossed
    for q in sorted_indices:
        E.append(q + 1)  # Convert to 1-based index
        if f_x >= 0:
            g_eps += r_eps[q]
        else:
            g_eps -= r_eps[q]
        if (f_x >= 0 and g_eps >= 0) or (f_x < 0 and g_eps <= 0):
            return E

    return E


# --------------
# Main function to verify if a PI is epsilon-robust.
# --------------
def verify_robust_PI_general_bounds(x, w, Ex, x_bounds, epsilon, tol=1e-6):
    """
    Verify if a prime implicant is correct for features bounded in a general interval.

    Args:
        x (list): The input instance vector.
        w (list): The weights vector for the linear model (w[0] is the bias).
        Ex (list): The prime implicant to verify (features given as 1-based indices).
        positive (bool): If True, verifies the positive branch (f(x) should be >= 0);
                         if False, verifies the negative branch (f(x) should be <= 0).
        x_bounds: Either a tuple (lb, ub) for a common bound for all features, or a list of tuples 
                  [(l1, u1), (l2, u2), ...] for individual feature bounds.
        epsilon (float): The maximum allowed weight perturbation (L∞-ball).
        tol (float): The error tolerance for robust verification.
    
    Returns:
        (float, bool): A tuple containing the computed value and True if the implicant is verified, False otherwise.
    """
    if epsilon == 0.0:
        return 0.0, True

    Q = len(x)      # Number of features
    w0 = w[0]       # Bias term
    wp = w[1:]      # Weights for features
    f_x = w0 + sum(w_q * x_q for w_q, x_q in zip(wp, x))
 
    bounds = rs.compute_bounds(x, x_bounds)

    total = rs.compute_worst_score(x, w, Ex, bounds, epsilon, f_x)

    if f_x >= 0:
        if(abs(total) <= tol):
            return total, True
        return total, total >= 0
    else:
        if(abs(total) <= tol):
            return total, True
        return total, total <= 0
