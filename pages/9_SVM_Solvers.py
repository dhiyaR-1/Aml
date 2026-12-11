
"""
SVM Solvers for MoneyTrace

Includes:
1. Stratified sampling
2. Data standardisation
3. Custom squared-hinge SVM using Newton-CG
4. CVXOPT primal linear SVM
5. sklearn LinearSVC baseline
6. Evaluation and objective functions
"""

import time
import warnings
import numpy as np

from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

warnings.filterwarnings("ignore", category=RuntimeWarning)


# ============================================================
# 1. STRATIFIED SAMPLING
# ============================================================

def stratified_sample_indices(
    y,
    max_samples,
    seed=42,
    random_state=None,
):
    """
    Select a reproducible, class-stratified sample.

    Returns sorted indices so chronological ordering is retained.
    """

    y = np.asarray(y).ravel()
    n = len(y)

    if n == 0:
        return np.array([], dtype=np.int64)

    if max_samples is None or int(max_samples) >= n:
        return np.arange(n, dtype=np.int64)

    max_samples = int(max_samples)

    if max_samples <= 0:
        raise ValueError("max_samples must be greater than zero.")

    if random_state is not None:
        seed = random_state

    rng = np.random.default_rng(seed)

    classes, counts = np.unique(y, return_counts=True)

    if len(classes) == 1:
        return np.sort(
            rng.choice(n, size=max_samples, replace=False)
        ).astype(np.int64)

    if max_samples < len(classes):
        raise ValueError(
            "max_samples must be at least the number of classes."
        )

    proportions = counts / counts.sum()

    allocations = np.floor(
        proportions * max_samples
    ).astype(int)

    allocations = np.maximum(allocations, 1)

    while allocations.sum() > max_samples:
        candidates = np.where(allocations > 1)[0]

        if len(candidates) == 0:
            break

        i = candidates[
            np.argmax(
                allocations[candidates]
                - proportions[candidates] * max_samples
            )
        ]

        allocations[i] -= 1

    while allocations.sum() < max_samples:
        remaining = counts - allocations
        candidates = np.where(remaining > 0)[0]

        if len(candidates) == 0:
            break

        i = candidates[np.argmax(remaining[candidates])]
        allocations[i] += 1

    selected = []

    for cls, take in zip(classes, allocations):
        class_indices = np.flatnonzero(y == cls)

        take = min(int(take), len(class_indices))

        chosen = rng.choice(
            class_indices,
            size=take,
            replace=False,
        )

        selected.extend(chosen)

    return np.sort(
        np.asarray(selected, dtype=np.int64)
    )


# ============================================================
# 2. STANDARDISATION
# ============================================================

def standardise(Xtr, Xte):
    """
    Fit StandardScaler on training data only.

    Removes invalid columns and handles NaN/inf values.
    Returns:
        Xtr_scaled, Xte_scaled, bad_columns
    """

    Xtr = np.asarray(Xtr, dtype=np.float32)
    Xte = np.asarray(Xte, dtype=np.float32)

    if Xtr.ndim != 2 or Xte.ndim != 2:
        raise ValueError("Training and test features must be 2D.")

    if Xtr.shape[1] != Xte.shape[1]:
        raise ValueError("Training and test feature counts differ.")

    if Xtr.shape[0] == 0:
        raise ValueError("Training dataset is empty.")

    # Identify columns that are entirely non-finite.
    finite_train = np.isfinite(Xtr)

    valid_columns = finite_train.any(axis=0)

    bad_columns = np.flatnonzero(~valid_columns).tolist()

    if not np.any(valid_columns):
        raise ValueError("No valid feature columns remain.")

    Xtr = Xtr[:, valid_columns]
    Xte = Xte[:, valid_columns]

    # Replace invalid values using training-column medians.
    medians = np.zeros(Xtr.shape[1], dtype=np.float64)

    for j in range(Xtr.shape[1]):
        valid = np.isfinite(Xtr[:, j])

        if np.any(valid):
            medians[j] = np.median(Xtr[valid, j])

    for j in range(Xtr.shape[1]):
        invalid = ~np.isfinite(Xtr[:, j])
        Xtr[invalid, j] = medians[j]

        invalid_test = ~np.isfinite(Xte[:, j])
        Xte[invalid_test, j] = medians[j]

    # Remove constant columns.
    variances = np.var(Xtr, axis=0)

    nonconstant = variances > 1e-12

    if not np.any(nonconstant):
        raise ValueError("All features are constant.")

    Xtr = Xtr[:, nonconstant]
    Xte = Xte[:, nonconstant]

    scaler = StandardScaler()

    Xtr_scaled = scaler.fit_transform(Xtr)
    Xte_scaled = scaler.transform(Xte)

    Xtr_scaled = np.asarray(Xtr_scaled, dtype=np.float64)
    Xte_scaled = np.asarray(Xte_scaled, dtype=np.float64)

    Xtr_scaled = np.nan_to_num(
        Xtr_scaled,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )

    Xte_scaled = np.nan_to_num(
        Xte_scaled,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )

    return Xtr_scaled, Xte_scaled, bad_columns


# ============================================================
# 3. CLASS WEIGHTS
# ============================================================

def _class_weights(y, class_weight="balanced"):
    """Return per-row weights."""

    y = np.asarray(y).ravel()

    n = len(y)

    if class_weight is None:
        return np.ones(n, dtype=np.float64)

    if class_weight == "balanced":
        classes, counts = np.unique(y, return_counts=True)

        weights = {}

        for cls, count in zip(classes, counts):
            weights[cls] = n / (len(classes) * count)

        return np.asarray(
            [weights[value] for value in y],
            dtype=np.float64,
        )

    if isinstance(class_weight, dict):
        return np.asarray(
            [class_weight.get(value, 1.0) for value in y],
            dtype=np.float64,
        )

    raise ValueError("Unsupported class_weight value.")


# ============================================================
# 4. SQUARED-HINGE OBJECTIVE
# ============================================================

def full_train_objective(w, b, X, y, C):
    """
    Squared-hinge SVM objective:

        J(w,b) = 0.5 * ||w||^2
                 + C * sum_i weight_i * max(0, 1-y_i f(x_i))^2
    """

    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64).ravel()
    w = np.asarray(w, dtype=np.float64).ravel()

    weights = _class_weights(y, "balanced")

    scores = X @ w + float(b)

    margins = np.maximum(0.0, 1.0 - y * scores)

    regularisation = 0.5 * np.dot(w, w)

    loss = float(C) * np.sum(weights * margins ** 2)

    return float(regularisation + loss)


def _objective_gradient(w, b, X, y, C, weights):
    """Calculate objective and gradient."""

    scores = X @ w + b

    margins = np.maximum(0.0, 1.0 - y * scores)

    active = margins > 0

    weighted_margin = (
        weights[active] * y[active] * margins[active]
    )

    grad_w = (
        w - 2.0 * C * (X[active].T @ weighted_margin)
    )

    grad_b = (
        -2.0 * C * np.sum(weighted_margin)
    )

    objective = (
        0.5 * np.dot(w, w)
        + C * np.sum(weights * margins ** 2)
    )

    gradient = np.concatenate(
        [grad_w, np.array([grad_b])]
    )

    return float(objective), gradient


# ============================================================
# 5. CONJUGATE GRADIENT SOLVER
# ============================================================

def _conjugate_gradient(
    hvp,
    rhs,
    max_iter=100,
    tolerance=1e-5,
):
    """
    Solve Hx = rhs using conjugate gradients.

    H is never explicitly constructed.
    """

    x = np.zeros_like(rhs)

    r = rhs.copy()
    p = r.copy()

    rr = float(np.dot(r, r))

    initial_norm = np.sqrt(rr)

    if initial_norm == 0:
        return x, 0, 0.0

    target = tolerance * max(initial_norm, 1.0)

    iterations = 0

    for iteration in range(max_iter):

        Hp = hvp(p)

        denominator = float(np.dot(p, Hp))

        if denominator <= 1e-20:
            break

        alpha = rr / denominator

        x += alpha * p
        r -= alpha * Hp

        new_rr = float(np.dot(r, r))

        iterations = iteration + 1

        if np.sqrt(new_rr) <= target:
            rr = new_rr
            break

        beta = new_rr / max(rr, 1e-30)

        p = r + beta * p

        rr = new_rr

    residual = float(np.sqrt(rr))

    return x, iterations, residual


# ============================================================
# 6. CUSTOM NEWTON-CG SVM
# ============================================================

def train_newton_cg(
    Xtr,
    ytr,
    C=1.0,
    class_weight="balanced",
    max_outer=30,
    max_cg=100,
    gtol=1e-5,
    n_tl=300,
):
    """
    Train a linear squared-hinge SVM using Newton-CG.

    The Hessian is represented through Hessian-vector products.
    This avoids constructing a large dense Hessian matrix.
    """

    start_time = time.perf_counter()

    X = np.asarray(Xtr, dtype=np.float64)
    y = np.asarray(ytr, dtype=np.float64).ravel()

    if X.ndim != 2:
        raise ValueError("Xtr must be a 2D array.")

    if len(y) != X.shape[0]:
        raise ValueError("Xtr and ytr have different row counts.")

    if len(np.unique(y)) != 2:
        raise ValueError("Newton-CG requires exactly two classes.")

    if not np.all(np.isin(np.unique(y), [-1, 1])):
        raise ValueError("Labels must be encoded as -1 and +1.")

    if C <= 0:
        raise ValueError("C must be positive.")

    weights = _class_weights(y, class_weight)

    n_features = X.shape[1]

    # Initialise parameters.
    w = np.zeros(n_features, dtype=np.float64)
    b = 0.0

    history = []

    initial_grad_norm = None
    descent_fallbacks = 0

    status = "maximum_iterations"
    message = "Maximum outer iterations reached."

    for outer in range(int(max_outer)):

        iteration_start = time.perf_counter()

        objective, gradient = _objective_gradient(
            w, b, X, y, C, weights
        )

        grad_norm = float(np.linalg.norm(gradient))

        if initial_grad_norm is None:
            initial_grad_norm = grad_norm

        if grad_norm <= gtol:
            status = "converged"
            message = "Gradient tolerance reached."
            break

        # Hessian-vector product.
        scores = X @ w + b

        margins = 1.0 - y * scores

        active = margins > 0

        Xa = X[active]
        wa = weights[active]

        def hvp(vector):

            vw = vector[:-1]
            vb = vector[-1]

            projection = Xa @ vw + vb

            weighted_projection = wa * projection

            result_w = (
                vw
                + 2.0 * C * (
                    Xa.T @ weighted_projection
                )
            )

            result_b = (
                2.0 * C * np.sum(weighted_projection)
            )

            result = np.concatenate(
                [result_w, np.array([result_b])]
            )

            return result

        # Damping improves numerical stability.
        damping = 1e-6

        def damped_hvp(vector):
            return hvp(vector) + damping * vector

        # Solve H * direction = -gradient.
        direction, cg_iterations, cg_residual = (
            _conjugate_gradient(
                damped_hvp,
                -gradient,
                max_iter=max_cg,
                tolerance=1e-5,
            )
        )

        directional_derivative = float(
            np.dot(gradient, direction)
        )

        # Fall back to steepest descent if needed.
        if (
            not np.all(np.isfinite(direction))
            or directional_derivative >= 0
        ):
            direction = -gradient
            descent_fallbacks += 1

        # Armijo backtracking line search.
        step = 1.0

        accepted = False

        for _ in range(25):

            candidate_w = w + step * direction[:-1]
            candidate_b = b + step * direction[-1]

            candidate_objective, _ = _objective_gradient(
                candidate_w,
                candidate_b,
                X,
                y,
                C,
                weights,
            )

            if candidate_objective <= (
                objective
                + 1e-4 * step * np.dot(gradient, direction)
            ):
                accepted = True
                break

            step *= 0.5

        if not accepted:
            status = "line_search_failed"
            message = "Armijo line search could not find a valid step."
            break

        w = candidate_w
        b = float(candidate_b)

        new_objective, new_gradient = _objective_gradient(
            w, b, X, y, C, weights
        )

        new_grad_norm = float(np.linalg.norm(new_gradient))

        history.append({
            "iteration": outer + 1,
            "objective": float(new_objective),
            "grad_norm": new_grad_norm,
            "cg_iterations": int(cg_iterations),
            "cg_residual": float(cg_residual),
            "step": float(step),
            "time_s": float(
                time.perf_counter() - iteration_start
            ),
        })

        if new_grad_norm <= gtol:
            status = "converged"
            message = "Gradient tolerance reached."
            break

        if time.perf_counter() - start_time > n_tl:
            status = "time_limit"
            message = "Newton-CG time limit reached."
            break

    total_time = time.perf_counter() - start_time

    final_objective, final_gradient = _objective_gradient(
        w, b, X, y, C, weights
    )

    final_grad_norm = float(np.linalg.norm(final_gradient))

    return {
        "w": w,
        "b": float(b),
        "status": status,
        "message": message,
        "time": float(total_time),
        "history": history,
        "outer_iterations": len(history),
        "grad_norm": final_grad_norm,
        "grad_norm0": float(
            initial_grad_norm if initial_grad_norm is not None else 0
        ),
        "descent_fallbacks": descent_fallbacks,
        "objective": float(final_objective),
    }


# ============================================================
# 7. CVXOPT PRIMAL LINEAR SVM
# ============================================================

def train_cvxopt(
    Xtr,
    ytr,
    C=1.0,
    n_sub=2000,
    seed=42,
    c_tl=120,
):
    """
    Train a primal linear SVM using CVXOPT.

    Uses a stratified subset to control memory usage.

    Objective:

        0.5 * ||w||^2 + C * sum_i weight_i * xi_i

    Subject to:

        y_i(w.x_i + b) >= 1 - xi_i
        xi_i >= 0

    Note:
        CVXOPT must be installed:
            pip install cvxopt
    """

    start_time = time.perf_counter()

    try:
        from cvxopt import matrix, solvers, spmatrix
    except ImportError as exc:
        raise ImportError(
            "CVXOPT is not installed. Run: pip install cvxopt"
        ) from exc

    X = np.asarray(Xtr, dtype=np.float64)
    y = np.asarray(ytr, dtype=np.float64).ravel()

    if X.ndim != 2 or len(y) != X.shape[0]:
        raise ValueError("Invalid training data dimensions.")

    if not np.all(np.isin(np.unique(y), [-1, 1])):
        raise ValueError("CVXOPT labels must be -1 and +1.")

    n_total, d = X.shape

    # Select a reproducible stratified subset.
    idx = stratified_sample_indices(
        y,
        max_samples=n_sub,
        seed=seed,
    )

    Xs = X[idx]
    ys = y[idx]

    n_used = len(ys)

    if n_used == 0:
        raise ValueError("CVXOPT subset is empty.")

    if len(np.unique(ys)) != 2:
        raise ValueError(
            "CVXOPT subset must contain both classes."
        )

    # Correct for sampling: retain the approximate total
    # contribution of the full training dataset.
    weights = _class_weights(ys, "balanced")

    sample_scale = n_total / n_used

    slack_costs = C * sample_scale * weights

    # Variables are [w_1,...,w_d,b,xi_1,...,xi_n].
    n_variables = d + 1 + n_used

    # P: diagonal regularisation on w only.
    diagonal_indices = list(range(d))

    P = spmatrix(
        [1.0] * d,
        diagonal_indices,
        diagonal_indices,
        (n_variables, n_variables),
    )

    # q: linear slack penalty.
    q_values = (
        [0.0] * (d + 1)
        + slack_costs.tolist()
    )

    q = matrix(q_values, tc="d")

    # Build Gx <= h:
    #
    # -y_i * (w.x_i + b) - xi_i <= -1
    # -xi_i <= 0

    G_rows = []
    G_cols = []
    G_values = []

    h_values = []

    row = 0

    for i in range(n_used):

        yi = float(ys[i])

        for j in range(d):
            value = -yi * float(Xs[i, j])

            if value != 0:
                G_rows.append(row)
                G_cols.append(j)
                G_values.append(value)

        # Bias coefficient.
        G_rows.append(row)
        G_cols.append(d)
        G_values.append(-yi)

        # Slack coefficient.
        G_rows.append(row)
        G_cols.append(d + 1 + i)
        G_values.append(-1.0)

        h_values.append(-1.0)

        row += 1

    # Slack non-negativity constraints.
    for i in range(n_used):
        G_rows.append(row)
        G_cols.append(d + 1 + i)
        G_values.append(-1.0)

        h_values.append(0.0)

        row += 1

    G = spmatrix(
        G_values,
        G_rows,
        G_cols,
        (2 * n_used, n_variables),
        tc="d",
    )

    h = matrix(h_values, tc="d")

    # Configure CVXOPT.
    solvers.options["show_progress"] = False
    solvers.options["maxiters"] = 200
    solvers.options["abstol"] = 1e-7
    solvers.options["reltol"] = 1e-6
    solvers.options["feastol"] = 1e-7

    # CVXOPT does not expose a reliable per-solve hard timeout.
    solution = solvers.qp(P, q, G, h)

    if solution["x"] is None:
        raise RuntimeError(
            "CVXOPT did not return a solution."
        )

    solution_vector = np.asarray(
        solution["x"],
        dtype=np.float64,
    ).ravel()

    w = solution_vector[:d]
    b = float(solution_vector[d])

    primal_obj = float(solution["primal objective"])

    dual_obj = float(solution["dual objective"])

    gap = float(solution["gap"])

    elapsed = time.perf_counter() - start_time

    n_pos_used = int(np.sum(ys == 1))
    n_neg_used = int(np.sum(ys == -1))

    n_pos_total = int(np.sum(y == 1))
    n_neg_total = int(np.sum(y == -1))

    return {
        "w": w,
        "b": b,
        "status": str(solution["status"]),
        "message": str(solution["status"]),
        "time": float(elapsed),
        "subset": {
            "n_used": int(n_used),
            "n_train_total": int(n_total),
            "n_pos_used": n_pos_used,
            "n_neg_used": n_neg_used,
            "n_pos_total": n_pos_total,
            "n_neg_total": n_neg_total,
            "seed": int(seed),
        },
        "iterations": int(solution["iterations"]),
        "primal_obj": primal_obj,
        "dual_obj": dual_obj,
        "gap": gap,
    }


# ============================================================
# 8. SCIKIT-LEARN LINEAR SVM BASELINE
# ============================================================

def train_linearsvc(Xtr, ytr, C=1.0):
    """
    Train sklearn LinearSVC using squared hinge loss.

    Uses the same balanced class weighting as the custom solver.
    """

    start_time = time.perf_counter()

    X = np.asarray(Xtr, dtype=np.float64)
    y = np.asarray(ytr).ravel()

    if X.ndim != 2 or len(y) != X.shape[0]:
        raise ValueError("Invalid training data dimensions.")

    if len(np.unique(y)) != 2:
        raise ValueError("LinearSVC requires two classes.")

    model = LinearSVC(
        C=C,
        class_weight="balanced",
        loss="squared_hinge",
        penalty="l2",
        dual=False,
        fit_intercept=True,
        max_iter=5000,
        tol=1e-5,
        random_state=42,
    )

    model.fit(X, y)

    elapsed = time.perf_counter() - start_time

    w = np.asarray(
        model.coef_[0],
        dtype=np.float64,
    )

    b = float(model.intercept_[0])

    return {
        "w": w,
        "b": b,
        "status": (
            "converged"
            if model.n_iter_ < model.max_iter
            else "maximum_iterations"
        ),
        "message": "sklearn LinearSVC training completed.",
        "time": float(elapsed),
        "iterations": int(model.n_iter_),
        "model": model,
    }


# ============================================================
# 9. LINEAR SVM EVALUATION
# ============================================================

def evaluate_linear(w, b, Xte, yte):
    """
    Evaluate a trained linear SVM.

    Returns:
        accuracy, precision, recall, f1, confusion_matrix,
        number_of_predicted_positive_samples
    """

    Xte = np.asarray(Xte, dtype=np.float64)

    yte = np.asarray(yte).ravel()

    w = np.asarray(w, dtype=np.float64).ravel()

    scores = Xte @ w + float(b)

    predictions = np.where(scores >= 0, 1, -1)

    accuracy = accuracy_score(yte, predictions)

    precision = precision_score(
        yte,
        predictions,
        pos_label=1,
        zero_division=0,
    )

    recall = recall_score(
        yte,
        predictions,
        pos_label=1,
        zero_division=0,
    )

    f1 = f1_score(
        yte,
        predictions,
        pos_label=1,
        zero_division=0,
    )

    cm = confusion_matrix(
        yte,
        predictions,
        labels=[-1, 1],
    )

    n_pred_pos = int(np.sum(predictions == 1))

    return (
        float(accuracy),
        float(precision),
        float(recall),
        float(f1),
        cm,
        n_pred_pos,
    )


def stratified_sample_indices(y, max_samples, seed=42, random_state=None):
    import numpy as np

    y = np.asarray(y).ravel()
    n = len(y)

    if n == 0:
        return np.array([], dtype=np.int64)

    if max_samples is None or int(max_samples) >= n:
        return np.arange(n, dtype=np.int64)

    max_samples = int(max_samples)

    if max_samples <= 0:
        raise ValueError("max_samples must be greater than zero.")

    if random_state is not None:
        seed = random_state

    rng = np.random.default_rng(seed)
    classes, counts = np.unique(y, return_counts=True)

    if max_samples < len(classes):
        raise ValueError("Sample size is too small to include every class.")

    allocations = np.floor(
        counts / counts.sum() * max_samples
    ).astype(int)

    allocations = np.maximum(allocations, 1)

    while allocations.sum() > max_samples:
        candidates = np.where(allocations > 1)[0]
        if len(candidates) == 0:
            break
        i = candidates[np.argmax(allocations[candidates])]
        allocations[i] -= 1

    while allocations.sum() < max_samples:
        candidates = np.where(allocations < counts)[0]
        if len(candidates) == 0:
            break
        i = candidates[np.argmax(counts[candidates] - allocations[candidates])]
        allocations[i] += 1

    selected = []

    for cls, count in zip(classes, allocations):
        class_indices = np.flatnonzero(y == cls)
        selected.extend(
            rng.choice(class_indices, size=int(count), replace=False)
        )

    return np.sort(np.asarray(selected, dtype=np.int64))

def stratified_sample_indices(y, max_samples, seed=42, random_state=None):
    import numpy as np

    y = np.asarray(y).ravel()
    n = len(y)

    if n == 0:
        return np.array([], dtype=np.int64)

    if max_samples is None or int(max_samples) >= n:
        return np.arange(n, dtype=np.int64)

    max_samples = int(max_samples)

    if max_samples <= 0:
        raise ValueError("max_samples must be positive")

    if random_state is not None:
        seed = random_state

    rng = np.random.default_rng(seed)
    classes, counts = np.unique(y, return_counts=True)

    if max_samples < len(classes):
        raise ValueError("max_samples is too small for stratified sampling")

    proportions = counts / counts.sum()
    allocations = np.floor(proportions * max_samples).astype(int)
    allocations = np.maximum(allocations, 1)

    while allocations.sum() > max_samples:
        candidates = np.where(allocations > 1)[0]
        if len(candidates) == 0:
            break
        i = candidates[np.argmax(allocations[candidates])]
        allocations[i] -= 1

    while allocations.sum() < max_samples:
        candidates = np.where(allocations < counts)[0]
        if len(candidates) == 0:
            break
        i = candidates[np.argmax(counts[candidates] - allocations[candidates])]
        allocations[i] += 1

    selected = []

    for cls, count in zip(classes, allocations):
        class_indices = np.flatnonzero(y == cls)
        selected.extend(
            rng.choice(class_indices, size=int(count), replace=False)
        )

    return np.sort(np.asarray(selected, dtype=np.int64))
