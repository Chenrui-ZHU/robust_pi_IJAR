import numpy as np


# --------------
# Main functions to find one PI/I.
# --------------
def find_shortest_PI_in_log_linear_time_unit_bounds(x, w):
    """
    A log-linear time algorithm to find a prime implicant E.

    Args:
        x (list): The input instance vector.
        w (list): The weights vector for the linear model.
    
    Returns:
        E (list): The prime implicant found.
    """
    w0 = w[0]   # Intercept term
    wp = w[1:]   # Feature weights
    E = []      # Prime implicant set
    epsilon = 1e-6 # Error tolerance

    # Compute the linear model output
    f_x = w0 + sum(w_q * x_q for w_q, x_q in zip(wp, x))
    
    if f_x >= 0:
        # Initialize f_E(x) for the worst case
        f_E = w0 + sum(w_q for w_q in wp if w_q < 0)
        # Compute the reductions
        r = [abs(w_q * (x_q - int(w_q < 0))) for w_q, x_q in zip(wp, x)]
        # Sort r in descending order
        sorted_indices = np.argsort(r)[::-1]

        # Update f_E
        for q in sorted_indices:
            E.append(int(q)+1) # Convert to 1-based index
            f_E += r[q]
            if f_E >= -epsilon: 
                return E
    else:
        # Initialize f_E(x) for the best case
        f_E = w0 + sum(w_q for w_q in wp if w_q > 0)
        # Compute the reductions
        r = [round(abs(w_q * (int(w_q >= 0) - x_q)), 2) for w_q, x_q in zip(wp, x)]
        # Sort r in descending order
        sorted_indices = np.argsort(r)[::-1]

        # Update f_E
        for q in sorted_indices:
            E.append(int(q)+1) # Convert to 1-based index
            f_E -= r[q]
            if f_E <= epsilon: 
                return E

    return E


def find_shortest_PI_in_log_linear_time_general_bounded(x, w, x_bounds):
    """
    A log-linear time algorithm to find a prime implicant E for a linear model 
    with features bounded in a general interval.

    Args:
        x (list or array): The input instance vector.
        w (list or array): The weights vector for the linear model, where w[0] is 
                           the intercept.
        x_bounds: Either a tuple (l, u) representing the common lower and upper 
                  bounds for all features, or a list of tuples [(l1, u1), (l2, u2), ...]
                  for each feature.
    
    Returns:
        E (list): The prime implicant (as a list of 1-based feature indices).
    """
    w0 = w[0]      # Intercept term
    wp = w[1:]     # Feature weights (one per feature)
    E = []         # Prime implicant set
    epsilon = 1e-6 # Error tolerance

    # Process bounds: if a tuple is provided, use it for all features;
    # otherwise, assume x_bounds is a list with one (lb, ub) per feature.
    if isinstance(x_bounds, tuple) or (isinstance(x_bounds, list) and len(x_bounds) == 2 and not isinstance(x_bounds[0], tuple)):
        lower, upper = x_bounds
        bounds = [(lower, upper)] * len(x)
    else:
        bounds = x_bounds

    # Compute the linear model output: f(x) = w0 + sum(w_p * x)
    f_x = w0 + sum(w_q * x_q for w_q, x_q in zip(wp, x))

    if f_x >= 0:
        # For f(x) >= 0, the worst-case assignment is:
        #   - for features with negative weight: assign the upper bound,
        #   - for features with nonnegative weight: assign the lower bound.
        f_E = w0 + sum(w_q * (ub if w_q < 0 else lb) 
                       for w_q, (lb, ub) in zip(wp, bounds))
        # Compute the "improvements" (i.e. how much f_E increases) when switching 
        # from the worst-case to the observed x:
        r = [abs(w_q * (x_q - (ub if w_q < 0 else lb))) 
             for w_q, x_q, (lb, ub) in zip(wp, x, bounds)]
        sorted_indices = np.argsort(r)[::-1]
        print(sorted_indices)
        for q in sorted_indices:
            # Record the feature index (convert to 1-based indexing)
            E.append(int(q) + 1)
            f_E += r[q]
            if f_E >= -epsilon:
                return E
    else:
        # For f(x) < 0, choose the worst-case assignment as:
        #   - for features with positive weight: assign the upper bound,
        #   - for features with negative weight: assign the lower bound.
        f_E = w0 + sum(w_q * (ub if w_q >= 0 else lb)
                       for w_q, (lb, ub) in zip(wp, bounds))
        # Compute the "improvements" (i.e. how much f_E decreases) when switching 
        # from the worst-case to the observed x:
        r = [abs(w_q * ((ub if w_q >= 0 else lb) - x_q))
             for w_q, x_q, (lb, ub) in zip(wp, x, bounds)]
        sorted_indices = np.argsort(r)[::-1]
        print(sorted_indices)
        for q in sorted_indices:
            E.append(int(q) + 1)
            f_E -= r[q]
            if f_E <= epsilon:
                return E

    return E


def find_PI_in_linear_time_unit_bounds(x, w):
    """
    A linear time algorithm to find the prime implicant.

    Args:
        x (np.ndarray): Input instance (features vector).
        w (np.ndarray): Linear model weights (including intercept).

    Returns:
        set: The set E representing the prime implicant.
    """
    Q = len(x)  # Number of features
    E = set(range(1, Q + 1))  # Initial set of features (1-based indexing)
    w0 = w[0]
    wp = w[1:]
    epsilon = 1e-6 # Error tolerance

    # Calculate the initial value of the model
    f_x = w0 + sum(w_q * x_q for w_q, x_q in zip(wp, x))  

    if f_x >= 0:
        f_E = f_x
        # Case when the model output is non-negative
        for q in range(1, Q + 1):  # Iterate over features (1-based indexing)
            contribution = w[q] * x[q - 1] - ((w[q]) if w[q] < 0 else 0)
            v = f_E - contribution
            if v >= -epsilon:
                E.discard(q)  # Remove feature q from E
                f_E = v  # Update the current score
    else:
        f_E = f_x
        # Case when the model output is negative
        for q in range(1, Q + 1):  # Iterate over features (1-based indexing)
            contribution = w[q] * x[q - 1] - (w[q] if w[q] > 0 else 0)
            v = f_E - contribution
            if v <= epsilon:
                E.discard(q)  # Remove feature q from E
                f_E = v  # Update the current score

    return E


def find_PI_in_linear_time_general_bounds(x, w, x_bounds):
    """
    A linear time algorithm to find the prime implicant for a linear model
    with features bounded in a general interval.

    Args:
        x (np.ndarray): Input instance (features vector).
        w (np.ndarray): Linear model weights (including intercept).
        x_bounds: Either a tuple (lb, ub) representing the common lower and upper
                  bounds for all features, or a list of tuples [(l1, u1), (l2, u2), ...]
                  for each feature.
    
    Returns:
        set: The set E representing the prime implicant (1-based feature indices).
    """
    Q = len(x)
    E = set(range(1, Q + 1))  # initial set of features (1-based indexing)
    w0 = w[0]
    epsilon = 1e-6

    # Process bounds: if a tuple is provided, use it for all features;
    # otherwise, assume x_bounds is a list with one (lb, ub) per feature.
    if isinstance(x_bounds, tuple) or (isinstance(x_bounds, list) and len(x_bounds) == 2 and not isinstance(x_bounds[0], tuple)):
        lower, upper = x_bounds
        bounds = [(lower, upper)] * Q
    else:
        bounds = x_bounds

    # Calculate the model output: f(x) = w0 + sum(w_i * x_i)
    f_x = w0 + sum(w_q * x_q for w_q, x_q in zip(w[1:], x))

    if f_x >= 0:
        f_E = f_x
        # For f(x) >= 0, remove features whose worst-case change does not flip the sign.
        for q in range(1, Q + 1):
            lb, ub = bounds[q - 1]
            # Worst-case assignment: if weight is negative, worst-case x is ub; else, it is lb.
            worst_case = ub if w[q] < 0 else lb
            # Improvement: difference in contribution when switching from worst-case to observed value.
            improvement = w[q] * (x[q - 1] - worst_case)
            new_f_E = f_E - improvement
            if new_f_E >= -epsilon:
                E.discard(q)
                f_E = new_f_E
    else:
        f_E = f_x
        # For f(x) < 0, use the reverse worst-case:
        for q in range(1, Q + 1):
            lb, ub = bounds[q - 1]
            # Worst-case assignment: if weight is positive, worst-case x is ub; else, it is lb.
            worst_case = ub if w[q] > 0 else lb
            # Here the improvement is computed as the change if we switch from x to worst-case.
            improvement = w[q] * (worst_case - x[q - 1])
            new_f_E = f_E - improvement
            if new_f_E <= epsilon:
                E.discard(q)
                f_E = new_f_E

    return E


# --------------
# Main function to find all PIs/Is.
# --------------
def find_all_PIs_in_log_linear_time_delay_unit_bounds(x, w):
    """
    A log-linear time delay algorithm to find all prime implicants Es.

    Args:
        x (list): The input instance vector.
        w (list): The weights vector for the linear model.
    
    Returns:
        Es (list): The prime implicants found.
    """
    w0 = w[0]   # Intercept term
    wp = w[1:]   # Feature weights
    epsilon = 1e-6 # Error tolerance
    prime_implicants = []  # List to store all prime implicants

    # Compute the linear model output
    f_x = w0 + sum(w_q * x_q for w_q, x_q in zip(wp, x))
    
    if f_x >= 0:
        # Compute the reductions
        r = [abs(w_q * (x_q - int(w_q < 0))) for w_q, x_q in zip(wp, x)]
        # Sort r in descending order
        sorted_indices = np.argsort(r)[::-1]
    else:
        # Compute the reductions
        r = [round(abs(w_q * (int(w_q >= 0) - x_q)), 2) for w_q, x_q in zip(wp, x)]
        # Sort r in descending order
        sorted_indices = np.argsort(r)[::-1]

    def backtrack(current_set, current_f_E, index):
        """
        Recursive function to explore the implicant tree.
        
        Args:
            current_set (list): The current subset of features being considered.
            current_f_E (float): The current value of f_E for the subset.
            index (int): The current feature index being explored.
        """
        # Base case: Stop if f_E satisfies the condition
        if (f_x >= 0 and current_f_E >= 0) or (f_x <= 0 and current_f_E <= 0):
            prime_implicants.append(current_set[:])
            return

        # Stop if all features have been explored
        if index >= len(sorted_indices):
            return
        
        # **************************************
        # Compute the upper bound for this branch
        remaining_features = sorted_indices[index:]
        remaining_f_E = sum(r[i] for i in remaining_features) if f_x >= 0 else sum(-r[i] for i in remaining_features)
        branch_upper_bound = current_f_E + remaining_f_E
        # Check if this branch can possibly lead to a valid implicant
        if (f_x >= 0 and branch_upper_bound < 0) or (f_x <= 0 and branch_upper_bound > 0):
            return  # Prune this branch as it can never satisfy the condition
        # **************************************

        # Include the current feature
        feature_idx = sorted_indices[index]
        new_f_E = current_f_E + (r[feature_idx] if f_x >= 0 else -r[feature_idx])
        current_set.append(feature_idx + 1) 
        backtrack(current_set, new_f_E, index + 1)
        
        # Backtrack: Exclude the current feature
        current_set.pop()
        backtrack(current_set, current_f_E, index + 1)

    initial_F_E = w0 + sum(w_q for w_q in wp if (w_q < 0 and f_x >= 0) or (w_q > 0 and f_x < 0))
    backtrack([], initial_F_E, 0)

    prime_implicants = [[int(i) for i in implicant] for implicant in prime_implicants]

    return prime_implicants


def find_all_PIs_in_log_linear_time_delay_general_bounds(x, w, x_bounds):
    """
    A log-linear time delay algorithm to find all prime implicants for a linear model
    with features bounded in a general interval. Includes branch upper bound pruning.

    Args:
        x (list): The input instance vector.
        w (list): The weights vector for the linear model (w[0] is the intercept).
        x_bounds: Either a tuple (lb, ub) representing a common lower and upper bound 
                  for all features, or a list of tuples [(l1, u1), (l2, u2), ...] for each feature.
    
    Returns:
        list: A list of prime implicants, where each implicant is a list of 1-based feature indices.
    """
    w0 = w[0]    # Intercept term
    wp = w[1:]   # Feature weights
    prime_implicants = []  # List to store all prime implicants

    Q = len(x)  # Number of features
    # Process bounds: if x_bounds is a tuple, use it for all features; otherwise, assume it is a list.
    if isinstance(x_bounds, tuple) or (isinstance(x_bounds, list) and len(x_bounds) == 2 and not isinstance(x_bounds[0], tuple)):
        lb, ub = x_bounds
        bounds = [(lb, ub)] * Q
    else:
        bounds = x_bounds

    # Compute the linear model output: f(x) = w0 + sum(w_q * x_q)
    f_x = w0 + sum(w_q * x_q for w_q, x_q in zip(wp, x))

    # Compute the reductions for each feature based on the branch:
    if f_x >= 0:
        # For f(x) >= 0, worst-case for feature q:
        #   if weight is negative -> worst-case = upper bound,
        #   else -> worst-case = lower bound.
        r = [abs(w_q * (x_q - (ub if w_q < 0 else lb)))
             for w_q, x_q, (lb, ub) in zip(wp, x, bounds)]
        sorted_indices = np.argsort(r)[::-1]
        # Compute initial f_E using the worst-case assignment:
        initial_F_E = w0 + sum(w_q * (ub if w_q < 0 else lb)
                                for w_q, (lb, ub) in zip(wp, bounds))
    else:
        # For f(x) < 0, worst-case for feature q:
        #   if weight is nonnegative -> worst-case = upper bound,
        #   else -> worst-case = lower bound.
        r = [abs(w_q * ((ub if w_q >= 0 else lb) - x_q))
             for w_q, x_q, (lb, ub) in zip(wp, x, bounds)]
        sorted_indices = np.argsort(r)[::-1]
        # Compute initial f_E using the worst-case assignment:
        initial_F_E = w0 + sum(w_q * (ub if w_q > 0 else lb)
                                for w_q, (lb, ub) in zip(wp, bounds))
    
    def backtrack(current_set, current_f_E, index):
        """
        Recursive function to explore the implicant tree.
        
        Args:
            current_set (list): The current subset of features (1-based indices) being considered.
            current_f_E (float): The current value of f_E for the subset.
            index (int): The current index in sorted_indices being explored.
        """
        
        # Base case: if the current worst-case score satisfies the condition.
        if (f_x >= 0 and current_f_E >= 0) or (f_x < 0 and current_f_E < 0):
            prime_implicants.append(current_set[:])
            # print(time.time(), current_set)
            return

        # If all features have been explored, stop.
        if index >= len(sorted_indices):
            return

        # **************************************
        # Compute the upper bound for this branch
        remaining_features = sorted_indices[index:]
        remaining_f_E = sum(r[i] for i in remaining_features) if f_x >= 0 else sum(-r[i] for i in remaining_features)
        branch_upper_bound = current_f_E + remaining_f_E
        # Check if this branch can possibly lead to a valid implicant
        if (f_x >= 0 and branch_upper_bound < 0) or (f_x < 0 and branch_upper_bound > 0):
            return  # Prune this branch as it can never satisfy the condition
        # **************************************

        # Include the current feature.
        feature_idx = sorted_indices[index]
        # In the positive branch, including a feature improves f_E by r[feature_idx];
        # in the negative branch, it changes f_E by -r[feature_idx].
        new_f_E = current_f_E + (r[feature_idx] if f_x >= 0 else -r[feature_idx])
        current_set.append(feature_idx + 1)  # Convert to 1-based indexing.
        backtrack(current_set, new_f_E, index + 1)
        
        # Backtrack: exclude the current feature.
        current_set.pop()
        backtrack(current_set, current_f_E, index + 1)
    
    backtrack([], initial_F_E, 0)

    # Ensure all feature indices are integers.
    prime_implicants = [[int(i) for i in implicant] for implicant in prime_implicants]
    return prime_implicants


def find_all_Is_in_log_linear_time_delay_unit_bounds(x, w):
    """
    A log-linear time delay algorithm to find all implicants Es.

    Args:
        x (list): The input instance vector.
        w (list): The weights vector for the linear model.
    
    Returns:
        Es (list): The implicants found.
    """
    w0 = w[0]   # Intercept term
    wp = w[1:]   # Feature weights
    implicants = []  # List to store all implicants

    # Compute the linear model output
    f_x = w0 + sum(w_q * x_q for w_q, x_q in zip(wp, x))
    
    if f_x >= 0:
        # Compute the reductions
        r = [abs(w_q * (x_q - int(w_q < 0))) for w_q, x_q in zip(wp, x)]
        # Sort r in descending order
        sorted_indices = np.argsort(r)[::-1]
    else:
        # Compute the reductions
        r = [abs(w_q * (int(w_q >= 0) - x_q)) for w_q, x_q in zip(wp, x)]
        # Sort r in descending order
        sorted_indices = np.argsort(r)[::-1]

    def backtrack(current_set, current_f_E, index):
        """
        Recursive function to explore the implicant tree.
        
        Args:
            current_set (list): The current subset of features being considered.
            current_f_E (float): The current value of f_E for the subset.
            index (int): The current feature index being explored.
        """
        # Base case: Stop if f_E satisfies the condition
        if (f_x >= 0 and current_f_E >= 0) or (f_x <= 0 and current_f_E <= 0):
            sorted_implicant = sorted(current_set)
            if sorted_implicant not in implicants:
                implicants.append(sorted_implicant)

        # Stop if all features have been explored
        if index >= len(sorted_indices):
            return

        # Include the current feature
        feature_idx = sorted_indices[index]
        new_f_E = current_f_E + (r[feature_idx] if f_x >= 0 else -r[feature_idx])
        current_set.append(feature_idx + 1) 
        backtrack(current_set, new_f_E, index + 1)
        
        # Backtrack: Exclude the current feature
        current_set.pop()
        backtrack(current_set, current_f_E, index + 1)

    initial_F_E = w0 + sum(w_q for w_q in wp if (w_q < 0 and f_x >= 0) or (w_q >= 0 and f_x < 0))
    backtrack([], initial_F_E, 0)

    unique_implicants = []
    for implicant in implicants:
        if implicant not in unique_implicants:
            unique_implicants.append(implicant)
    
    implicants = [[int(i) for i in implicant] for implicant in unique_implicants]

    return implicants


def find_all_Is_in_log_linear_time_delay_general_bounds(x, w, x_bounds):
    """
    A log-linear time delay algorithm to find all implicants Es.

    Args:
        x (list): The input instance vector.
        w (list): The weights vector for the linear model.
    
    Returns:
        Es (list): The implicants found.
    """
    w0 = w[0]   # Intercept term
    wp = w[1:]   # Feature weights
    prime_implicants = []  # List to store all prime implicants

    Q = len(x)  # Number of features
    # Process bounds: if x_bounds is a tuple, use it for all features; otherwise, assume it is a list.
    if isinstance(x_bounds, tuple) or (isinstance(x_bounds, list) and len(x_bounds) == 2 and not isinstance(x_bounds[0], tuple)):
        lb, ub = x_bounds
        bounds = [(lb, ub)] * Q
    else:
        bounds = x_bounds

    # Compute the linear model output: f(x) = w0 + sum(w_q * x_q)
    f_x = w0 + sum(w_q * x_q for w_q, x_q in zip(wp, x))

    # Compute the reductions for each feature based on the branch:
    if f_x >= 0:
        # For f(x) >= 0, worst-case for feature q:
        #   if weight is negative -> worst-case = upper bound,
        #   else -> worst-case = lower bound.
        r = [abs(w_q * (x_q - (ub if w_q < 0 else lb)))
             for w_q, x_q, (lb, ub) in zip(wp, x, bounds)]
        sorted_indices = np.argsort(r)[::-1]
        # Compute initial f_E using the worst-case assignment:
        initial_F_E = w0 + sum(w_q * (ub if w_q < 0 else lb)
                                for w_q, (lb, ub) in zip(wp, bounds))
    else:
        # For f(x) < 0, worst-case for feature q:
        #   if weight is nonnegative -> worst-case = upper bound,
        #   else -> worst-case = lower bound.
        r = [abs(w_q * ((ub if w_q >= 0 else lb) - x_q))
             for w_q, x_q, (lb, ub) in zip(wp, x, bounds)]
        sorted_indices = np.argsort(r)[::-1]
        # Compute initial f_E using the worst-case assignment:
        initial_F_E = w0 + sum(w_q * (ub if w_q > 0 else lb)
                                for w_q, (lb, ub) in zip(wp, bounds))

    def backtrack(current_set, current_f_E, index):
        """
        Recursive function to explore the implicant tree.
        
        Args:
            current_set (list): The current subset of features being considered.
            current_f_E (float): The current value of f_E for the subset.
            index (int): The current feature index being explored.
        """
        # Base case: Stop if f_E satisfies the condition
        if (f_x >= 0 and current_f_E >= 0) or (f_x <= 0 and current_f_E <= 0):
            sorted_implicant = sorted(current_set)
            if sorted_implicant not in prime_implicants:
                prime_implicants.append(sorted_implicant)

        # Stop if all features have been explored
        if index >= len(sorted_indices):
            return

        # Include the current feature
        feature_idx = sorted_indices[index]
        new_f_E = current_f_E + (r[feature_idx] if f_x >= 0 else -r[feature_idx])
        current_set.append(feature_idx + 1) 
        backtrack(current_set, new_f_E, index + 1)
        
        # Backtrack: Exclude the current feature
        current_set.pop()
        backtrack(current_set, current_f_E, index + 1)

    backtrack([], initial_F_E, 0)

    unique_implicants = []
    for implicant in prime_implicants:
        if implicant not in unique_implicants:
            unique_implicants.append(implicant)
    
    implicants = [[int(i) for i in implicant] for implicant in unique_implicants]

    return implicants


# --------------
# Functions to verify the correctness of a PI/I.
# --------------
def verify_PI_unit_bounds(x, w, Ex, positive):
    """
    Verify if a prime implicant is correct.
    Args:
        x (list): The input instance vector.
        w (list): The weights vector for the linear model.
        Ex (list): The prime implicant to verify.
    
    Returns:
        bool: True if the prime implicant is correct, False otherwise.
    """
    Q = len(x)  # Number of features
    w0 = w[0]   # Bias term
    wp = w[1:]  # Weights for features
    et = 1e-6   # Error tolerance

    # f_x = w0 + np.dot(wp, x)
    # print(f_x)

    if positive:
        f1 = w0 + sum(w[q] * x[q-1] for q in Ex)  # Sum of weights for the implicant features
        f2 = sum(w[q] if w[q] < 0 else 0 for q in range(1, Q + 1) if q not in Ex)  # Sum of negative weights for other features
        if(abs(f1+f2) < et):
            return (f1+f2), True
        return (f1+f2), f1 + f2 >= 0
    else:
        f1 = w0 + sum(w[q] * x[q-1] for q in Ex)  # Sum of weights for the implicant features
        f2 = sum(w[q] if w[q] > 0 else 0 for q in range(1, Q + 1) if q not in Ex)  # Sum of positive weights for other features
        if(abs(f1+f2) < et):
            return (f1+f2), True
        return (f1+f2), f1 + f2 <= 0


def verify_PI_general_bounds(x, w, Ex, x_bounds):
    """
    Verify if a prime implicant is correct for features bounded in a general interval.

    Args:
        x (list): The input instance vector.
        w (list): The weights vector for the linear model (w[0] is the bias).
        Ex (list): The prime implicant to verify (features given as 1-based indices).
        x_bounds: Either a tuple (lb, ub) for a common bound for all features, or a list of tuples 
                  [(l1, u1), (l2, u2), ...] for individual feature bounds.
    
    Returns:
        (float, bool): A tuple containing the computed value and True if the implicant is verified, False otherwise.
    """
    Q = len(x)      # Number of features
    w0 = w[0]       # Bias term
    wp = w[1:]      # Weights for features
    et = 1e-6  # Error tolerance
    f_x = w0 + sum(w_q * x_q for w_q, x_q in zip(wp, x))
 
    # Process bounds: if a tuple is provided, use it for all features;
    # otherwise, assume x_bounds is a list with one (lb, ub) per feature.
    if isinstance(x_bounds, tuple) or (isinstance(x_bounds, list) and len(x_bounds) == 2 and not isinstance(x_bounds[0], tuple)):
        lb, ub = x_bounds
        bounds = [(lb, ub)] * Q
    else:
        bounds = x_bounds

    # Sum contributions for features in the implicant using observed values.
    f1 = w0 + sum(w[q] * x[q - 1] for q in Ex)
    f2 = 0.0

    if f_x >= 0:
        # For features not in the implicant, use worst-case values:
        # if weight is negative, use upper bound; otherwise, use lower bound.
        for q in range(1, Q + 1):
            if q not in Ex:
                lb_q, ub_q = bounds[q - 1]
                worst_val = ub_q if w[q] < 0 else lb_q
                f2 += w[q] * worst_val
        total = f1 + f2
        if abs(total) < et:
            return total, True
        return total, total >= 0
    else:
        # For the negative branch, reverse the worst-case assignment:
        # if weight is positive, use upper bound; otherwise, use lower bound.
        for q in range(1, Q + 1):
            if q not in Ex:
                lb_q, ub_q = bounds[q - 1]
                worst_val = ub_q if w[q] > 0 else lb_q
                f2 += w[q] * worst_val
        total = f1 + f2
        if abs(total) < et:
            return total, True
        return total, total <= 0

