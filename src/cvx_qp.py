"""CVXOPT soft-margin Linear SVM, PRIMAL quadratic program.  Runs in a separate process (see svm_solvers.train_cvxopt)
so a hard wall-clock limit can be enforced and a solver crash can never take Streamlit down.

Decision variables  z = [ w (d) | b (1) | xi (n) ]

    minimise    1/2 ||w||^2  +  sum_i C_i * xi_i                      (C_i = C * class_weight * sample_weight)
    subject to  y_i (w.x_i + b) >= 1 - xi_i      ->   -y_i x_i.w - y_i b - xi_i <= -1      (n rows)
                xi_i >= 0                        ->                      -xi_i <= 0        (n rows)

CVXOPT form:  min 1/2 z'Pz + q'z  s.t.  Gz <= h
    P = diag(1,...,1 [d times], eps, eps...)   (eps = 1e-8 on b and xi only keeps P strictly conditioned; it changes
                                                the optimum by O(eps) and is NOT part of the stated formulation)
    q = [0 (d+1) | C_i ...]
    G = sparse, h = [-1 (n) | 0 (n)]
Note: this is the standard L1-hinge (linear slack) SVM.  The Newton-CG model minimises the SQUARED hinge, so the two
objectives are different by design; their objective values must not be compared with each other.
"""
from __future__ import annotations
import sys, time
import numpy as np


def solve_primal_qp(X, y, Ci, max_iters=100, eps=1e-8):
    from cvxopt import matrix, spmatrix, solvers
    n, d = X.shape
    # ---- P (sparse diagonal) ----
    P = spmatrix([1.0] * d + [eps] * (1 + n), range(d + 1 + n), range(d + 1 + n), (d + 1 + n, d + 1 + n))
    q = matrix(np.r_[np.zeros(d + 1), Ci].astype(float))
    # ---- G (sparse):  rows 0..n-1 margin constraints, rows n..2n-1 slack non-negativity ----
    rows_i = np.repeat(np.arange(n), d); cols_i = np.tile(np.arange(d), n)
    vals = (-(y[:, None] * X)).ravel()                       # -y_i x_ij
    r_b = np.arange(n); v_b = -y.astype(float)               # -y_i for the bias column
    r_xi1 = np.arange(n); c_xi1 = d + 1 + np.arange(n); v_xi1 = -np.ones(n)          # -xi_i in margin rows
    r_xi2 = n + np.arange(n); c_xi2 = d + 1 + np.arange(n); v_xi2 = -np.ones(n)      # -xi_i <= 0
    I = np.r_[rows_i, r_b, r_xi1, r_xi2]; J = np.r_[cols_i, np.full(n, d), c_xi1, c_xi2]; V = np.r_[vals, v_b, v_xi1, v_xi2]
    G = spmatrix(matrix(V.astype(float)), matrix(I.astype(int)), matrix(J.astype(int)), (2 * n, d + 1 + n))
    h = matrix(np.r_[-np.ones(n), np.zeros(n)].astype(float))
    solvers.options.update({"show_progress": False, "maxiters": int(max_iters)})
    t0 = time.perf_counter(); sol = solvers.qp(P, q, G, h); dt = time.perf_counter() - t0
    out = dict(status=str(sol["status"]), solve_time=dt, iterations=int(sol.get("iterations", -1)) if "iterations" in sol else -1)
    if sol.get("x") is not None:
        z = np.array(sol["x"]).ravel(); w, b, xi = z[:d], float(z[d]), z[d + 1:]
        out.update(w=w, b=b, primal_obj=float(sol["primal objective"]) if sol.get("primal objective") is not None else np.nan,
                   dual_obj=float(sol["dual objective"]) if sol.get("dual objective") is not None else np.nan,
                   gap=float(sol["gap"]) if sol.get("gap") is not None else np.nan,
                   pres=float(sol["primal infeasibility"]) if sol.get("primal infeasibility") is not None else np.nan,
                   dres=float(sol["dual infeasibility"]) if sol.get("dual infeasibility") is not None else np.nan,
                   xi_sum_weighted=float(Ci @ xi))
    return out


def main(inp, outp):
    try:
        z = np.load(inp)
        res = solve_primal_qp(z["X"], z["y"], z["Ci"], int(z["max_iters"]))
        np.savez(outp, ok=True, **{k: v for k, v in res.items()})
    except BaseException as e:   # noqa  (ValueError 'Rank(A) < p', ArithmeticError, ImportError, ...)
        np.savez(outp, ok=False, error=f"{type(e).__name__}: {e}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
