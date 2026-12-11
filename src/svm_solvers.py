"""Three ways to train a linear SVM on the same chronological train/test split and the same standardised features:

  1. NewtonCGSVM  - written from scratch with NumPy: L2-regularised squared-hinge SVM, Newton method, matrix-free
                    Hessian-vector products, own Conjugate Gradient, Armijo backtracking line search.
  2. CVXOPT       - soft-margin primal QP (see cvx_qp.py), bounded reproducible training subset, runs in a subprocess.
  3. sklearn LinearSVC - library baseline.

Labels are -1 (Normal) / +1 (Suspicious) everywhere in this module.
Objective minimised by (1) and (3):
    J(w,b) = 1/2 ||w||^2 + 1/2 * sum_i C_i * max(0, 1 - y_i (w.x_i + b))^2 ,     C_i = C * class_weight[y_i]
(the bias b is not regularised; 'balanced' class_weight[c] = n / (2 n_c)).
"""
from __future__ import annotations
import os, subprocess, sys, tempfile, time, warnings
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# ============================================================== data preparation
def balanced_weights(y):
    n = len(y); npos = int((y > 0).sum()); nneg = n - npos
    return {-1: n / (2.0 * max(nneg, 1)), 1: n / (2.0 * max(npos, 1))}


def standardise(Xtr, Xte):
    """Fit mean/std on the TRAIN rows only; returns float64 train/test matrices (one copy each) and the number of
    non-finite entries that were replaced by 0."""
    mu = np.nanmean(Xtr, axis=0, dtype=np.float64); sd = np.nanstd(Xtr, axis=0, dtype=np.float64)
    mu = np.where(np.isfinite(mu), mu, 0.0); sd = np.where((sd > 1e-12) & np.isfinite(sd), sd, 1.0)
    A = (Xtr - mu) / sd; B = (Xte - mu) / sd
    bad = int((~np.isfinite(A)).sum() + (~np.isfinite(B)).sum())
    if bad:
        np.nan_to_num(A, copy=False, nan=0.0, posinf=0.0, neginf=0.0); np.nan_to_num(B, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    return A, B, bad


# ============================================================== A. squared-hinge problem (matrix-free)
class SquaredHingeProblem:
    """theta = [w (d) | b].  X is never augmented or copied; the bias is handled separately."""

    def __init__(self, X, y, Ci, reg_b=1e-6):
        self.X, self.y, self.c, self.reg_b = X, y.astype(np.float64), Ci.astype(np.float64), float(reg_b)
        self.d = X.shape[1]; self._cA = None

    @staticmethod
    def init_params(d, scheme="zeros", seed=0, scale=1e-3):
        """Weight/bias initialisation. 'zeros' (default, deterministic): w=0,b=0 -> every sample starts inside the margin."""
        if scheme == "zeros":
            return np.zeros(d + 1)
        if scheme == "small_random":
            th = np.random.RandomState(seed).normal(0.0, scale, d + 1); th[-1] = 0.0; return th
        raise ValueError(f"unknown init scheme {scheme!r}")

    def margins(self, th):                       # m_i = 1 - y_i (w.x_i + b)
        return 1.0 - self.y * (self.X @ th[:-1] + th[-1])

    def objective(self, th):
        m = self.margins(th); a = m > 0          # m_i == 0 contributes 0 either way
        return 0.5 * float(th[:-1] @ th[:-1]) + 0.5 * float(np.sum(self.c[a] * m[a] ** 2))

    def gradient(self, th):
        """grad J = [w ; 0] - sum_{i: m_i>0} C_i m_i y_i [x_i ; 1].  The squared hinge is C^1, so samples exactly on the
        margin (m_i = 0) have zero gradient contribution and the gradient is exact everywhere."""
        m = self.margins(th); a = m > 0
        r = np.where(a, self.c * m * self.y, 0.0)
        g = np.empty(self.d + 1); g[:-1] = th[:-1] - self.X.T @ r; g[-1] = -r.sum()
        self._cA = np.where(a, self.c, 0.0)      # generalised-Hessian weights, fixed during one CG solve
        return g

    def hvp(self, v):
        """Generalised Hessian-vector product  H v = [v_w ; reg_b v_b] + sum_{i in A} C_i [x_i;1] ([x_i;1].v),
        A = {i : m_i > 0} STRICT.  At m_i = 0 the Hessian of the squared hinge jumps from 0 to C_i; any value in [0, C_i]
        is a valid element of the generalised Hessian - we take 0 (same convention as LIBLINEAR's primal Newton).
        No d x d (or N x N) matrix is ever formed."""
        u = (self.X @ v[:-1] + v[-1]) * self._cA
        out = np.empty(self.d + 1); out[:-1] = v[:-1] + self.X.T @ u; out[-1] = self.reg_b * v[-1] + u.sum()
        return out

    @staticmethod
    def decision_function(X, th):
        return X @ th[:-1] + th[-1]

    @staticmethod
    def predict(X, th):
        return np.where(SquaredHingeProblem.decision_function(X, th) > 0, 1, -1)


# ============================================================== B. conjugate gradient (independent implementation)
def conjugate_gradient(hvp, rhs, tol, max_iter, deadline=None):
    """Solve H p = rhs for symmetric positive (semi)definite H given only the product hvp(v).
    Stops when ||r|| <= tol.  Returns (p, iterations, true_residual_norm, reason)."""
    x = np.zeros_like(rhs); r = rhs.copy(); p = r.copy(); rs = float(r @ r); reason = "max_cg_iterations"
    if np.sqrt(rs) <= tol:
        return x, 0, float(np.sqrt(rs)), "converged"
    it = 0
    for it in range(1, max_iter + 1):
        Hp = hvp(p); pHp = float(p @ Hp)
        if not np.isfinite(pHp):
            reason = "non_finite"; break
        if pHp <= 1e-300:                        # zero / negative curvature: cannot continue CG
            reason = "non_positive_curvature"; break
        a = rs / pHp; x += a * p; r -= a * Hp; rs_new = float(r @ r)
        if not np.isfinite(rs_new):
            reason = "non_finite"; break
        if np.sqrt(rs_new) <= tol:
            reason = "converged"; break
        p = r + (rs_new / rs) * p; rs = rs_new
        if deadline is not None and time.perf_counter() > deadline:
            reason = "time_limit"; break
    true_res = float(np.linalg.norm(hvp(x) - rhs)) if np.all(np.isfinite(x)) else float("nan")   # explicit residual
    return x, it, true_res, reason


# ============================================================== B. Newton-CG outer loop
def train_newton_cg(X, y, C=1.0, class_weight="balanced", max_outer=50, max_cg=200, gtol=1e-6, time_limit=120.0,
                    reg_b=1e-6, init="zeros", armijo=1e-4, max_backtracks=30):
    """Returns dict(w, b, history, status, message, time, ...). Never raises on numerical trouble."""
    t_start = time.perf_counter(); deadline = t_start + time_limit
    cw = balanced_weights(y) if class_weight == "balanced" else {-1: 1.0, 1: 1.0}
    Ci = C * np.where(y > 0, cw[1], cw[-1])
    prob = SquaredHingeProblem(X, y, Ci, reg_b)
    th = prob.init_params(X.shape[1], init)
    hist = []; status = "running"; msg = ""; fallbacks = 0
    J = prob.objective(th); g = prob.gradient(th)
    if not (np.isfinite(J) and np.all(np.isfinite(g))):
        return dict(status="numerical_failure", message="non-finite objective/gradient at the starting point", history=hist, time=0.0)
    g0 = float(np.linalg.norm(g)); gn = g0
    hist.append(dict(iteration=0, objective=J, grad_norm=gn, cg_iterations=0, cg_residual=np.nan, step=np.nan,
                     n_active=int((prob.margins(th) > 0).sum()), time_s=time.perf_counter() - t_start))
    for k in range(1, max_outer + 1):
        if gn <= gtol * g0 or gn <= 1e-12:
            status = "converged"; msg = f"gradient norm {gn:.3e} <= {gtol:g} x initial gradient norm ({g0:.3e})"; break
        if time.perf_counter() > deadline:
            status = "time_limit"; msg = f"time limit of {time_limit:.0f}s reached"; break
        eta = min(0.5, float(np.sqrt(gn / g0)))                       # inexact-Newton forcing term
        p, cg_it, cg_res, cg_reason = conjugate_gradient(prob.hvp, -g, eta * gn, max_cg, deadline)
        slope = float(g @ p) if np.all(np.isfinite(p)) else np.nan
        if not np.isfinite(slope) or slope >= 0:                      # not a descent direction -> steepest descent
            p = -g; slope = -float(g @ g); fallbacks += 1
        t = 1.0; accepted = False
        for bt in range(max_backtracks):                              # Armijo backtracking
            thn = th + t * p; Jn = prob.objective(thn)
            if np.isfinite(Jn) and Jn <= J + armijo * t * slope:
                accepted = True; break
            t *= 0.5
        if not accepted:
            status = "line_search_failed"; msg = (f"no Armijo-decreasing step found in {max_backtracks} halvings at iteration {k} "
                                                  "(numerical precision limit); stopped with the last accepted iterate"); break
        J_old = J; th, J = thn, Jn; g = prob.gradient(th); gn = float(np.linalg.norm(g))
        if not np.all(np.isfinite(g)):
            status = "numerical_failure"; msg = "non-finite gradient"; break
        hist.append(dict(iteration=k, objective=J, grad_norm=gn, cg_iterations=cg_it, cg_residual=cg_res, step=t,
                         n_active=int((prob.margins(th) > 0).sum()), time_s=time.perf_counter() - t_start, cg_reason=cg_reason))
        if abs(J_old - J) <= 1e-15 * max(1.0, abs(J)) and gn > gtol * g0:
            status = "stalled"; msg = f"objective no longer decreasing at machine precision while gradient norm is {gn:.3e}"; break
    else:
        if gn <= gtol * g0:
            status = "converged"; msg = f"gradient norm {gn:.3e} <= {gtol:g} x initial gradient norm ({g0:.3e})"
        else:
            status = "max_outer_iterations"; msg = f"stopped after {max_outer} outer iterations with gradient norm {gn:.3e} (> {gtol:g} x {g0:.3e})"
    return dict(w=th[:-1].copy(), b=float(th[-1]), history=hist, status=status, message=msg, time=time.perf_counter() - t_start,
                objective=J, grad_norm=gn, grad_norm0=g0, outer_iterations=len(hist) - 1, descent_fallbacks=fallbacks,
                class_weight=cw, params=dict(C=C, max_outer=max_outer, max_cg=max_cg, gtol=gtol, time_limit=time_limit, reg_b=reg_b, init=init))


# ============================================================== C. CVXOPT driver (subprocess, bounded sample)
def cvxopt_subset(y, n_sub, seed):
    """Reproducible subset: keep up to n_sub/2 positives (all if fewer) and fill with random negatives.  Returns the indices
    and per-sample importance weights 1/keep-fraction of the sample's class, so the weighted QP approximates the full-data objective."""
    rng = np.random.RandomState(seed); pos = np.flatnonzero(y > 0); neg = np.flatnonzero(y < 0)
    kp = min(len(pos), n_sub // 2); kn = min(len(neg), n_sub - kp)
    ip = np.sort(rng.choice(pos, kp, replace=False)) if kp else pos[:0]; ineg = np.sort(rng.choice(neg, kn, replace=False)) if kn else neg[:0]
    idx = np.r_[ip, ineg]; sw = np.r_[np.full(kp, len(pos) / max(kp, 1)), np.full(kn, len(neg) / max(kn, 1))]
    order = np.argsort(idx); return idx[order], sw[order], dict(n_pos_total=len(pos), n_neg_total=len(neg), n_pos_used=kp, n_neg_used=kn)


def train_cvxopt(X, y, C=1.0, n_sub=2000, seed=42, time_limit=120.0, max_iters=100, class_weight="balanced"):
    t_start = time.perf_counter()
    idx, sw, info = cvxopt_subset(y, n_sub, seed)
    cw = balanced_weights(y) if class_weight == "balanced" else {-1: 1.0, 1: 1.0}            # weights from the FULL training set
    Ci = C * np.where(y[idx] > 0, cw[1], cw[-1]) * sw
    base = dict(subset=info | dict(n_used=len(idx), n_train_total=len(y), seed=seed), class_weight=cw, params=dict(C=C, n_sub=n_sub, seed=seed, time_limit=time_limit, max_iters=max_iters))
    if info["n_pos_used"] == 0 or info["n_neg_used"] == 0:
        return base | dict(status="failed", message="training subset contains a single class", time=0.0)
    with tempfile.TemporaryDirectory() as tmp:
        fin, fout = os.path.join(tmp, "in.npz"), os.path.join(tmp, "out.npz")
        np.savez(fin, X=X[idx], y=y[idx].astype(float), Ci=Ci, max_iters=max_iters)
        try:
            proc = subprocess.run([sys.executable, "-m", "src.cvx_qp", fin, fout], cwd=BASE, capture_output=True, text=True, timeout=time_limit)
        except subprocess.TimeoutExpired:
            return base | dict(status="timeout", message=f"CVXOPT did not finish within {time_limit:.0f}s and was terminated; no model produced", time=time.perf_counter() - t_start)
        if not os.path.exists(fout):
            tail = (proc.stderr or "").strip().splitlines()[-1:] or [f"exit code {proc.returncode}"]
            return base | dict(status="failed", message=f"solver process died ({tail[0]})", time=time.perf_counter() - t_start)
        z = np.load(fout, allow_pickle=False)
        if not bool(z["ok"]):
            return base | dict(status="failed", message=str(z["error"]), time=time.perf_counter() - t_start)
        st = str(z["status"]); out = base | dict(solver_status=st, time=float(z["solve_time"]), wall_time=time.perf_counter() - t_start, iterations=int(z["iterations"]))
        if st != "optimal" or "w" not in z.files or not np.all(np.isfinite(z["w"])):
            return out | dict(status="failed", message=f"CVXOPT returned status '{st}' (not 'optimal'); the result is NOT used")
        return out | dict(status="optimal", message="CVXOPT status 'optimal'", w=z["w"].copy(), b=float(z["b"]), primal_obj=float(z["primal_obj"]),
                          dual_obj=float(z["dual_obj"]), gap=float(z["gap"]), pres=float(z["pres"]), dres=float(z["dres"]))


# ============================================================== D. sklearn LinearSVC baseline
def train_linearsvc(X, y, C=1.0, tol=1e-6, max_iter=5000, time_limit=None):
    """LinearSVC minimises 1/2||w||^2 + C_lib sum sw_i max(0,1-y f)^2 ; our J has (C/2) in front of the sum, so C_lib = C/2.
    class_weight='balanced' equals balanced_weights().  Difference we cannot remove: liblinear also penalises the intercept
    (intercept_scaling=1), ours does not."""
    from sklearn.svm import LinearSVC
    from sklearn.exceptions import ConvergenceWarning
    t0 = time.perf_counter()
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter("always")
        clf = LinearSVC(C=C / 2.0, loss="squared_hinge", penalty="l2", dual=False, class_weight="balanced", tol=tol, max_iter=max_iter, random_state=42).fit(X, y)
    dt = time.perf_counter() - t0
    w, b = clf.coef_[0].astype(np.float64), float(clf.intercept_[0]); n_it = int(np.max(clf.n_iter_))
    conv = not any(issubclass(x.category, ConvergenceWarning) for x in wl) and n_it < max_iter
    return dict(w=w, b=b, time=dt, n_iter=n_it, status="converged" if conv else "max_iterations",
                message=f"liblinear reported {n_it} iterations" + ("" if conv else f" (limit {max_iter}; ConvergenceWarning raised)"),
                class_weight=balanced_weights(y), params=dict(C=C, C_lib=C / 2.0, tol=tol, max_iter=max_iter))


# ============================================================== F. evaluation
def evaluate_linear(w, b, Xte, yte):
    f = Xte @ w + b; p = np.where(f > 0, 1, -1)
    cm = confusion_matrix(yte, p, labels=[-1, 1])
    return dict(accuracy=accuracy_score(yte, p), precision=precision_score(yte, p, pos_label=1, zero_division=0),
                recall=recall_score(yte, p, pos_label=1, zero_division=0), f1=f1_score(yte, p, pos_label=1, zero_division=0),
                cm=cm, n_pred_pos=int((p > 0).sum()))


def full_train_objective(w, b, Xtr, ytr, C, class_weight="balanced"):
    cw = balanced_weights(ytr) if class_weight == "balanced" else {-1: 1.0, 1: 1.0}
    prob = SquaredHingeProblem(Xtr, ytr, C * np.where(ytr > 0, cw[1], cw[-1]))
    return prob.objective(np.r_[w, b])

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
        raise ValueError("Sample size too small for all classes")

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

