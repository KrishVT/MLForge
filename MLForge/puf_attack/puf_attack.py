"""
puf_attack.py — PUF Modeling & SVM Optimization
=================================================

This module attacks an Arbiter Physical Unclonable Function (PUF) using
machine-learning techniques. It demonstrates:

  1. Domain-specific feature engineering (cumulative-product parity transform)
  2. Stochastic Dual Coordinate Maximization (SDCM) for C-SVM dual
  3. Four gradient descent variants on the C-SVM primal objective
  4. Comparison across SVM, k-NN, Nearest-Class-Mean, and Decision Trees

Dataset
-------
  APUF_CRP.txt — 100,000 rows × 33 columns.
  Columns 0–31: binary challenge bits.
  Column   32 : PUF response (±1).

Author : Krish Tiwari
Course : CS771 — Introduction to Machine Learning, CSE, IIT Kanpur
"""

import random
import time

import numpy as np
from numpy import linalg as la
from matplotlib import pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import classification_report, accuracy_score


# ═══════════════════════════════════════════════════════════════════════
# 1. FEATURE ENGINEERING
# ═══════════════════════════════════════════════════════════════════════

def identity_features(data):
    """
    Baseline: use raw binary challenge bits as features.

    Returns
    -------
    X : ndarray of shape (n, 32)
        Raw challenge vectors.
    y : ndarray of shape (n,)
        Labels ∈ {-1, +1}.
    """
    X = data[:, :-1]
    y = np.where(data[:, -1] > 0, -1, 1)
    return X, y


def puf_features(data):
    """
    Domain-specific parity feature transform for Arbiter PUFs.

    An Arbiter PUF's response is determined by the sign of a weighted sum
    of *parity products* of the challenge bits, not the raw bits themselves.
    This transform computes:

        φ_j = ∏_{k=j}^{n} (1 − 2·c_k)

    where c_k ∈ {0, 1} is the k-th challenge bit. The cumulative product is
    computed right-to-left via np.flip + np.cumprod.

    This maps the data into a linearly separable space, enabling a Linear SVM
    to achieve 98%+ accuracy (vs. ~50% with raw bits).

    Returns
    -------
    X : ndarray of shape (n, 32)
        Parity-encoded feature vectors.
    y : ndarray of shape (n,)
        Labels ∈ {-1, +1}.
    """
    X = data[:, :-1]
    # Transform: flip columns (right-to-left), map {0,1}→{+1,−1}, cumulative product
    X = np.cumprod(np.flip(1 - 2 * X, axis=1), axis=1)
    y = np.where(data[:, -1] > 0, -1, 1)
    return X, y


# ═══════════════════════════════════════════════════════════════════════
# 2. STOCHASTIC DUAL COORDINATE MAXIMIZATION (SDCM)
# ═══════════════════════════════════════════════════════════════════════

class SDCMSolver:
    """
    Solves the C-SVM dual problem using Stochastic Dual Coordinate Maximization.

    The C-SVM dual is:
        max_α  Σ α_i − ½ ‖Σ α_i y_i x_i‖²
        s.t.   0 ≤ α_i ≤ C  for all i

    Each coordinate update optimizes α_i while keeping all other α_j fixed.
    The unconstrained optimum is computed in O(d) time using bookkeeping of
    the primal model vector w = Σ α_i y_i x_i.

    Parameters
    ----------
    C : float
        SVM regularization parameter (box constraint on α).
    horizon : int
        Number of full passes (epochs) over the data.
    """

    def __init__(self, C=1.0, horizon=10):
        self.C = C
        self.horizon = horizon
        self.w = None          # Primal model weights
        self.b = None          # Primal bias term
        self.alpha = None      # Dual variables
        self.obj_history = []  # (primal_obj, dual_obj) per epoch
        self.time_history = [] # Wall-clock time per epoch

    def fit(self, X, y):
        """
        Train the C-SVM via SDCM.

        Parameters
        ----------
        X : ndarray of shape (n, d)
        y : ndarray of shape (n,), values in {-1, +1}
        """
        n, d = X.shape
        C = self.C

        # Pre-compute squared norms of each data point.
        # The +1 accounts for the implicit bias coordinate.
        norm_sq = np.square(la.norm(X, axis=1)) + 1.0

        # Initialize all dual variables at the upper bound C
        alpha = C * np.ones(n)

        # Initialize primal variables from the dual: w = X^T (α ⊙ y), b = α · y
        w = X.T.dot(alpha * y)
        b = alpha.dot(y)

        self.obj_history = []
        self.time_history = []
        start_time = time.perf_counter()

        for epoch in range(self.horizon):
            # Random permutation of coordinates per epoch
            perm = np.random.permutation(n)

            for i in perm:
                x_i = X[i, :]

                # Compute unconstrained optimum for α_i in O(d) time
                # using the current primal variables (w, b) as bookkeeping
                new_alpha_i = (1 - y[i] * (x_i.dot(w) + b) + alpha[i] * norm_sq[i]) / norm_sq[i]

                # Project onto the box constraint [0, C]
                new_alpha_i = np.clip(new_alpha_i, 0, C)

                # Update primal variables incrementally in O(d) time
                delta = new_alpha_i - alpha[i]
                w += delta * y[i] * x_i
                b += delta * y[i]

                alpha[i] = new_alpha_i

            # Record primal and dual objective values for convergence analysis
            elapsed = time.perf_counter() - start_time
            primal, dual = self._objectives(X, y, w, b, alpha)
            self.obj_history.append((primal, dual))
            self.time_history.append(elapsed)

        self.w = w
        self.b = b
        self.alpha = alpha

    def predict(self, X):
        """Predict labels for new data points."""
        scores = X.dot(self.w) + self.b
        return np.where(scores > 0, 1, -1)

    def _objectives(self, X, y, w, b, alpha):
        """
        Compute primal and dual C-SVM objective values.

        Primal: ½‖w‖² + ½b² + C·Σ max(0, 1 − y_i(w·x_i + b))
        Dual  : Σ α_i − ½‖w‖² − ½b²
        """
        hinge = np.maximum(1 - y * (X.dot(w) + b), 0)
        primal = 0.5 * w.dot(w) + 0.5 * b * b + self.C * np.sum(hinge)
        dual = np.sum(alpha) - 0.5 * w.dot(w) - 0.5 * b * b
        return primal, dual


# ═══════════════════════════════════════════════════════════════════════
# 3. GRADIENT DESCENT VARIANTS ON THE C-SVM PRIMAL
# ═══════════════════════════════════════════════════════════════════════

def csvm_gradient_vanilla(X, y, w, b, C):
    """
    Full-batch gradient of the C-SVM primal objective.

    The C-SVM primal (with hinge loss) has a sub-gradient:
        ∂L/∂w = w + C · Σ_{violated} (−y_i · x_i)
        ∂L/∂b = C · Σ_{violated} (−y_i)

    where the sum is over data points with y_i(w·x_i + b) < 1.
    """
    discriminant = y * (X.dot(w) + b)
    # Sub-gradient indicator: −1 for violated constraints, 0 otherwise
    g = np.zeros(y.size)
    g[discriminant < 1] = -1

    grad_b = C * g.dot(y)
    grad_w = w + C * (X.T * g).dot(y)
    return grad_w, grad_b


def csvm_gradient_sgd(X, y, w, b, C):
    """
    Stochastic gradient using a single randomly sampled data point.

    The gradient is scaled by n (dataset size) to be an unbiased estimator
    of the full-batch gradient.
    """
    n = y.size
    i = random.randint(0, n - 1)
    x_i = X[i, :]

    discriminant = (x_i.dot(w) + b) * y[i]
    g = -1 if discriminant < 1 else 0

    grad_b = C * n * g * y[i]
    grad_w = w + C * n * (x_i * g) * y[i]
    return grad_w, grad_b


def csvm_gradient_minibatch(X, y, w, b, C, batch_size=64):
    """
    Mini-batch stochastic gradient with a fixed batch size B.

    Samples B data points without replacement and computes a scaled gradient.
    """
    n = y.size
    B = min(batch_size, n)
    samples = random.sample(range(n), B)

    X_batch = X[samples, :]
    y_batch = y[samples]

    discriminant = y_batch * (X_batch.dot(w) + b)
    g = np.zeros(B)
    g[discriminant < 1] = -1

    # Scale by n/B to get an unbiased estimator of the full gradient
    grad_b = C * (n / B) * g.dot(y_batch)
    grad_w = w + C * (n / B) * (X_batch.T * g).dot(y_batch)
    return grad_w, grad_b


def csvm_gradient_variable_batch(X, y, w, b, C, batch_size=64, iteration=0):
    """
    Variable batch-size stochastic gradient.

    The batch size grows as B * 1.2^(t // 40) where t is the iteration count.
    This provides noisy but fast updates early on (coarse direction) and
    smoother updates later (fine-tuning near the optimum).
    """
    n = y.size
    B = min(int(batch_size * pow(1.2, iteration // 40)), n)
    samples = random.sample(range(n), B)

    X_batch = X[samples, :]
    y_batch = y[samples]

    discriminant = y_batch * (X_batch.dot(w) + b)
    g = np.zeros(B)
    g[discriminant < 1] = -1

    grad_b = C * (n / B) * g.dot(y_batch)
    grad_w = w + C * (n / B) * (X_batch.T * g).dot(y_batch)
    return grad_w, grad_b


def run_gradient_descent(X, y, grad_fn, C=1.0, eta=1.0, horizon=1000, **kwargs):
    """
    Generic gradient descent loop for the C-SVM primal.

    Uses the step-size schedule η_t = η / t, which is recommended for
    strongly convex (but non-differentiable) objectives like the hinge loss.

    Parameters
    ----------
    X, y       : Training data.
    grad_fn    : One of the four gradient functions above.
    C          : SVM regularization parameter.
    eta        : Initial step size.
    horizon    : Number of iterations.
    **kwargs   : Extra args forwarded to grad_fn (e.g., batch_size).

    Returns
    -------
    w, b       : Learned model parameters.
    obj_vals   : List of primal objective values.
    time_vals  : List of elapsed wall-clock times.
    """
    d = X.shape[1]
    w = np.zeros(d)
    b = 0.0

    obj_vals = []
    time_vals = []
    start = time.perf_counter()

    for t in range(1, horizon + 1):
        # Compute (stochastic) gradient
        grad_w, grad_b = grad_fn(X, y, w, b, C, **kwargs) if 'iteration' not in kwargs \
            else grad_fn(X, y, w, b, C, iteration=t, **kwargs)

        # Step-size schedule: η / t (optimal for strongly convex functions)
        lr = eta / t
        w -= lr * grad_w
        b -= lr * grad_b

        # Record objective value periodically to avoid excessive overhead
        if t % 50 == 0 or t == horizon:
            hinge = np.maximum(1 - y * (X.dot(w) + b), 0)
            obj = 0.5 * w.dot(w) + 0.5 * b * b + C * np.sum(hinge)
            obj_vals.append(obj)
            time_vals.append(time.perf_counter() - start)

    return w, b, obj_vals, time_vals


# ═══════════════════════════════════════════════════════════════════════
# 4. NEAREST-CLASS-MEAN (PROTOTYPE) CLASSIFIER
# ═══════════════════════════════════════════════════════════════════════

def nearest_class_mean(X_train, y_train, X_test):
    """
    Classify test points by distance to per-class mean (prototype).

    Simple but effective when features are well-designed (e.g., PUF features).
    Also known as "Learning with Prototypes" (LwP).

    Returns
    -------
    y_pred : ndarray of shape (n_test,)
    """
    proto_pos = np.mean(X_train[y_train > 0, :], axis=0)
    proto_neg = np.mean(X_train[y_train < 0, :], axis=0)

    d_pos = la.norm(X_test - proto_pos, axis=1)
    d_neg = la.norm(X_test - proto_neg, axis=1)

    y_pred = np.ones(X_test.shape[0])
    y_pred[d_pos > d_neg] = -1
    return y_pred


# ═══════════════════════════════════════════════════════════════════════
# 5. MAIN EXPERIMENT PIPELINE
# ═══════════════════════════════════════════════════════════════════════

def run_feature_comparison(data, train_size=10000):
    """
    Compare classifiers under identity features vs. PUF features.

    Demonstrates that proper feature engineering is more impactful
    than classifier complexity.
    """
    data_train, data_test = train_test_split(data, train_size=train_size)

    print("=" * 65)
    print("EXPERIMENT 1: Feature Engineering Impact")
    print("=" * 65)

    for feat_name, feat_fn in [("Identity Features", identity_features),
                                ("PUF Features", puf_features)]:
        X_tr, y_tr = feat_fn(data_train)
        X_ts, y_ts = feat_fn(data_test)

        print(f"\n--- {feat_name} ---")

        # Linear SVM (scikit-learn)
        clf_svm = LinearSVC(max_iter=5000)
        clf_svm.fit(X_tr, y_tr)
        acc_svm = accuracy_score(y_ts, clf_svm.predict(X_ts))
        print(f"  Linear SVM accuracy : {acc_svm:.4f}")

        # Nearest-Class-Mean
        y_pred_ncm = nearest_class_mean(X_tr, y_tr, X_ts)
        acc_ncm = accuracy_score(y_ts, y_pred_ncm)
        print(f"  Nearest-Class-Mean  : {acc_ncm:.4f}")

        # k-NN
        clf_knn = KNeighborsClassifier(n_neighbors=50)
        clf_knn.fit(X_tr, y_tr)
        acc_knn = accuracy_score(y_ts, clf_knn.predict(X_ts))
        print(f"  k-NN (k=50)         : {acc_knn:.4f}")

        # Decision Tree
        clf_dt = DecisionTreeClassifier(max_depth=11)
        clf_dt.fit(X_tr, y_tr)
        acc_dt_train = accuracy_score(y_tr, clf_dt.predict(X_tr))
        acc_dt_test = accuracy_score(y_ts, clf_dt.predict(X_ts))
        print(f"  Decision Tree (d=11): train={acc_dt_train:.4f}, test={acc_dt_test:.4f}")


def run_sdcm_experiment(data, train_size=10000, C=1.0, horizon=10):
    """
    Train C-SVM using SDCM and plot primal–dual convergence.
    """
    data_train, data_test = train_test_split(data, train_size=train_size)
    X_tr, y_tr = puf_features(data_train)
    X_ts, y_ts = puf_features(data_test)

    print("\n" + "=" * 65)
    print("EXPERIMENT 2: SDCM Dual Solver")
    print("=" * 65)

    solver = SDCMSolver(C=C, horizon=horizon)
    solver.fit(X_tr, y_tr)

    y_pred = solver.predict(X_ts)
    acc = accuracy_score(y_ts, y_pred)
    print(f"  SDCM test accuracy: {acc:.4f}")

    # Plot primal–dual convergence
    primals = [obj[0] for obj in solver.obj_history]
    duals = [obj[1] for obj in solver.obj_history]

    plt.figure(figsize=(8, 5))
    plt.plot(solver.time_history, primals, "g-", label="Primal Objective")
    plt.plot(solver.time_history, duals, "b:", label="Dual Objective")
    plt.xlabel("Elapsed Time (sec)")
    plt.ylabel("C-SVM Objective Value")
    plt.title("SDCM: Primal–Dual Convergence")
    plt.legend(framealpha=0.4)
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("sdcm_convergence.png", dpi=150)
    plt.show()


def run_gd_benchmark(data, train_size=10000, C=1.0, horizon=1000):
    """
    Benchmark four gradient descent variants on the C-SVM primal.
    """
    data_train, data_test = train_test_split(data, train_size=train_size)
    X_tr, y_tr = puf_features(data_train)
    X_ts, y_ts = puf_features(data_test)

    print("\n" + "=" * 65)
    print("EXPERIMENT 3: Gradient Descent Variants")
    print("=" * 65)

    variants = [
        ("Vanilla GD",     csvm_gradient_vanilla,       {}),
        ("SGD",            csvm_gradient_sgd,            {}),
        ("Mini-batch SGD", csvm_gradient_minibatch,      {"batch_size": 64}),
    ]

    plt.figure(figsize=(10, 6))

    for name, grad_fn, extra_kwargs in variants:
        w, b, obj_vals, time_vals = run_gradient_descent(
            X_tr, y_tr, grad_fn, C=C, eta=1.0, horizon=horizon, **extra_kwargs
        )
        y_pred = np.where(X_ts.dot(w) + b > 0, 1, -1)
        acc = accuracy_score(y_ts, y_pred)
        print(f"  {name:20s} — test accuracy: {acc:.4f}")
        plt.plot(time_vals, obj_vals, label=name)

    plt.xlabel("Elapsed Time (sec)")
    plt.ylabel("C-SVM Primal Objective")
    plt.title("Gradient Descent Variants: Convergence Comparison")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("gd_convergence.png", dpi=150)
    plt.show()


# ═══════════════════════════════════════════════════════════════════════
# ENTRY POINT
# ═══════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("Loading APUF_CRP dataset...")
    data = np.loadtxt("APUF_CRP.txt")
    print(f"  Dataset shape: {data.shape}  ({data.shape[0]} samples, "
          f"{data.shape[1] - 1} challenge bits + 1 response)\n")

    run_feature_comparison(data)
    run_sdcm_experiment(data, horizon=10)
    run_gd_benchmark(data, horizon=1000)
