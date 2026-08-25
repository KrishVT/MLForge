"""
gaussian_classifier.py — Gaussian Generative Models for MNIST
==============================================================

Trains class-conditional multivariate Gaussian models on MNIST and performs
digit classification with robust handling of missing/censored pixels.

Three inference methods are implemented:

  1. **Standard Generative (Double Inference)**:
     Step 1 — Predict the class label using log-likelihood over observed pixels.
     Step 2 — Reconstruct missing pixels conditioned on the predicted class using
              Gaussian conditional distributions.

  2. **Joint MAP Inference (Single Inference)**:
     Simultaneously predicts the class label AND reconstructs missing pixels in
     one pass. Uses the full joint log-likelihood (not just the observed part)
     with a Cholesky-based solver for the conditional mean and the Schur
     complement for the log-determinant.

  3. **Robustness Benchmarking**:
     Evaluates classification accuracy and inference time under progressive
     central pixel censoring (2% to 73% missing), comparing single vs. double
     inference approaches.

Mathematical Background
-----------------------
  For a D-dimensional Gaussian with mean μ and covariance Σ, partitioned as:

      x = [x^o, x^m]   (observed, missing)
      μ = [μ_o, μ_m]
      Σ = [[Σ_oo, Σ_om],
           [Σ_mo, Σ_mm]]

  The conditional distribution of x^m | x^o is:
      x^m | x^o ~ N(μ_m + Σ_mo Σ_oo⁻¹ (x^o − μ_o),  Σ_mm − Σ_mo Σ_oo⁻¹ Σ_om)

  The Joint MAP inference uses the Schur complement identity:
      |Σ| = |Σ_oo| · |Σ_mm − Σ_mo Σ_oo⁻¹ Σ_om|

Author : Krish Tiwari
Course : CS771 — Introduction to Machine Learning, CSE, IIT Kanpur
License: MIT
"""

import time
import numpy as np
import scipy.linalg as spla
from numpy import linalg as la
from matplotlib import pyplot as plt


# ═══════════════════════════════════════════════════════════════════════
# 1. DATA LOADING & PREPROCESSING
# ═══════════════════════════════════════════════════════════════════════

def load_mnist():
    """
    Load and preprocess MNIST using Keras.

    Returns
    -------
    X_train : ndarray of shape (60000, 28, 28), pixel values in [0, 1]
    y_train : ndarray of shape (60000,)
    X_test  : ndarray of shape (10000, 28, 28), pixel values in [0, 1]
    y_test  : ndarray of shape (10000,)
    """
    from tensorflow.keras.datasets import mnist as mnist_loader
    (X_train, y_train), (X_test, y_test) = mnist_loader.load_data()

    # Normalize pixel values to [0, 1]
    X_train = X_train.astype(np.float64) / 256.0
    X_test = X_test.astype(np.float64) / 256.0
    y_train = np.array(y_train)
    y_test = np.array(y_test)

    return X_train, y_train, X_test, y_test


def flatten_images(X):
    """Flatten (N, 28, 28) images to (N, 784) vectors."""
    return X.reshape(X.shape[0], -1)


def truncate_pixels(X, low=0.0, high=1.0):
    """Clip pixel values to [low, high] to prevent artifacts in reconstruction."""
    X[X < low] = low
    X[X > high] = high
    return X


# ═══════════════════════════════════════════════════════════════════════
# 2. GENERATIVE MODEL TRAINING
# ═══════════════════════════════════════════════════════════════════════

def learn_class_conditional(X_train_flat, y_train, num_classes=10):
    """
    Learn per-class multivariate Gaussian parameters.

    For each class c, estimates:
      - μ_c  : Mean vector (D,)
      - Σ_c  : Full covariance matrix (D, D)
      - n_c  : Number of training samples
      - π_c  : Prior probability = n_c / N

    Parameters
    ----------
    X_train_flat : ndarray of shape (N, D)
        Flattened training images.
    y_train : ndarray of shape (N,)
        Class labels.
    num_classes : int
        Number of classes (default: 10 for MNIST digits 0–9).

    Returns
    -------
    model : list of (mu, sigma, count, prior) tuples, one per class.
    """
    N = X_train_flat.shape[0]
    model = []

    for c in range(num_classes):
        X_c = X_train_flat[y_train == c]
        n_c = X_c.shape[0]
        mu_c = np.mean(X_c, axis=0)
        sigma_c = np.cov(X_c, rowvar=False)
        prior_c = n_c / N
        model.append((mu_c, sigma_c, n_c, prior_c))

    return model


# ═══════════════════════════════════════════════════════════════════════
# 3. DOUBLE INFERENCE (STANDARD GENERATIVE CLASSIFICATION)
# ═══════════════════════════════════════════════════════════════════════

def predict_generative(X_test_flat, model, num_classes, obs_mask, epsilon=1e-5):
    """
    Predict labels using the standard generative approach (observed pixels only).

    For each test point x with observed mask, computes:
        score(c) = log π_c − ½ log|Σ_oo^c| − ½ (x^o − μ_o^c)ᵀ (Σ_oo^c)⁻¹ (x^o − μ_o^c)

    and assigns the class with maximum score.

    Parameters
    ----------
    X_test_flat : ndarray of shape (N, D)
    model       : list of (mu, sigma, count, prior) tuples
    num_classes : int
    obs_mask    : boolean ndarray of shape (D,), True for observed pixels
    epsilon     : float, regularization for covariance inversion

    Returns
    -------
    y_pred : ndarray of shape (N,)
    """
    N = X_test_flat.shape[0]
    scores = np.zeros((N, num_classes))

    X_obs = X_test_flat[:, obs_mask]
    d_obs = np.sum(obs_mask)

    for c in range(num_classes):
        mu_c, sigma_c, _, prior_c = model[c]

        # Extract observed-block of mean and covariance
        mu_obs = mu_c[obs_mask]
        sigma_obs = sigma_c[np.ix_(obs_mask, obs_mask)] + epsilon * np.eye(d_obs)

        # Cholesky decomposition for stable log-det and solve
        try:
            L = la.cholesky(sigma_obs)
        except la.LinAlgError:
            L = la.cholesky(sigma_obs + 1e-3 * np.eye(d_obs))

        log_det = 2.0 * np.sum(np.log(np.diag(L)))

        # Mahalanobis distance: (x−μ)ᵀ Σ⁻¹ (x−μ) via solving L z = (x−μ)
        diff = X_obs - mu_obs  # (N, d_obs)
        z = la.solve(L, diff.T)  # (d_obs, N)
        mahal = np.sum(z ** 2, axis=0)  # (N,)

        scores[:, c] = np.log(prior_c) - 0.5 * log_det - 0.5 * mahal

    return np.argmax(scores, axis=1)


def reconstruct_images(X_test_flat, y_pred, model, obs_mask, epsilon=1e-5):
    """
    Reconstruct missing pixels using Gaussian conditional distribution.

    For each image i with predicted class y_pred[i]:
        x^m | x^o ~ N(μ_m + Σ_mo Σ_oo⁻¹ (x^o − μ_o),  ...)

    The conditional mean is used as the reconstruction.

    Parameters
    ----------
    X_test_flat : ndarray of shape (N, D)
    y_pred      : ndarray of shape (N,)
    model       : list of (mu, sigma, count, prior) tuples
    obs_mask    : boolean ndarray of shape (D,), True for observed pixels

    Returns
    -------
    X_recon : ndarray of shape (N, D), with missing pixels filled in.
    """
    miss_mask = ~obs_mask
    X_recon = np.zeros_like(X_test_flat)
    X_recon[:, obs_mask] = X_test_flat[:, obs_mask]  # Keep observed pixels

    for i in range(X_test_flat.shape[0]):
        mu, sigma, _, _ = model[y_pred[i]]

        sigma_oo = sigma[np.ix_(obs_mask, obs_mask)] + epsilon * np.eye(np.sum(obs_mask))
        sigma_mo = sigma[np.ix_(miss_mask, obs_mask)]

        # Conditional mean: μ_m + Σ_mo Σ_oo⁻¹ (x^o − μ_o)
        diff = X_recon[i, obs_mask] - mu[obs_mask]
        recon = mu[miss_mask] + sigma_mo.dot(la.solve(sigma_oo, diff))
        X_recon[i, miss_mask] = recon

    return truncate_pixels(X_recon)


# ═══════════════════════════════════════════════════════════════════════
# 4. JOINT MAP INFERENCE (SINGLE-PASS)
# ═══════════════════════════════════════════════════════════════════════

def predict_joint_map(X_test_flat, miss_mask, means, covs, priors, epsilon=1e-5):
    """
    Joint MAP inference: simultaneously predict labels and missing pixels.

    Uses the full joint log-likelihood (including missing dimensions) in a
    single pass. The log-score per class is:

        L(c) = log P(y=c) − D/2 · log(2π) − ½ log|Σ_c_reg|
               − ½ (x^o − μ_o)ᵀ (Σ_oo_reg)⁻¹ (x^o − μ_o)

    where Σ_c_reg = Σ_c + ε·I_D is the regularized full covariance.
    The Schur complement identity |Σ_reg| = |Σ_oo_reg| · |Σ_bar_reg|
    is used for the log-determinant.

    Missing pixels are reconstructed via the conditional mean:
        x^m = μ_m + Σ_mo Σ_oo⁻¹ (x^o − μ_o)

    Parameters
    ----------
    X_test_flat : ndarray of shape (N, D)
    miss_mask   : boolean ndarray of shape (D,), True for missing pixels
    means       : list of ndarray of shape (D,), per-class means
    covs        : list of ndarray of shape (D, D), per-class covariances
    priors      : list of float, per-class prior probabilities
    epsilon     : float, covariance regularization

    Returns
    -------
    y_pred : ndarray of shape (N,)
    x_m_pred : ndarray of shape (N, d_missing), reconstructed missing pixels
    """
    N, D = X_test_flat.shape
    C = len(means)

    obs_mask = ~miss_mask
    d_obs = np.sum(obs_mask)
    d_miss = np.sum(miss_mask)

    scores = np.zeros((N, C))
    recon_candidates = np.zeros((N, C, d_miss))

    X_obs = X_test_flat[:, obs_mask]
    geom_const = -0.5 * D * np.log(2 * np.pi)

    for c in range(C):
        mu_c = means[c]
        sigma_c = covs[c]
        prior_c = priors[c]

        # Regularize the FULL covariance first
        sigma_reg = sigma_c + epsilon * np.eye(D)

        # Extract observed and cross blocks from the regularized covariance
        sigma_oo = sigma_reg[np.ix_(obs_mask, obs_mask)]
        sigma_mo = sigma_reg[np.ix_(miss_mask, obs_mask)]
        sigma_mm = sigma_reg[np.ix_(miss_mask, miss_mask)]

        # Cholesky of Σ_oo for stable solve and log-det
        L_oo = spla.cholesky(sigma_oo, lower=True)
        log_det_oo = 2.0 * np.sum(np.log(np.diag(L_oo)))

        # Schur complement: Σ_bar = Σ_mm − Σ_mo Σ_oo⁻¹ Σ_om
        # Solve Σ_oo⁻¹ Σ_om via Cholesky
        sigma_oo_inv_sigma_om = spla.cho_solve((L_oo, True), sigma_mo.T)
        sigma_bar = sigma_mm - sigma_mo.dot(sigma_oo_inv_sigma_om)

        # Log-determinant of Schur complement
        try:
            L_bar = spla.cholesky(sigma_bar, lower=True)
        except la.LinAlgError:
            L_bar = spla.cholesky(sigma_bar + 1e-3 * np.eye(d_miss), lower=True)
        log_det_bar = 2.0 * np.sum(np.log(np.diag(L_bar)))

        # Full log-det via Schur identity: log|Σ| = log|Σ_oo| + log|Σ_bar|
        log_det_full = log_det_oo + log_det_bar

        # Mahalanobis distance over observed pixels
        diff_obs = X_obs - mu_c[obs_mask]  # (N, d_obs)
        z = spla.solve_triangular(L_oo, diff_obs.T, lower=True)  # (d_obs, N)
        mahal_obs = np.sum(z ** 2, axis=0)  # (N,)

        # Log-score for class c
        scores[:, c] = (np.log(prior_c) + geom_const
                        - 0.5 * log_det_full
                        - 0.5 * mahal_obs)

        # Conditional mean for missing pixels: μ_m + Σ_mo Σ_oo⁻¹ (x^o − μ_o)
        recon_candidates[:, c, :] = mu_c[miss_mask] + diff_obs.dot(sigma_oo_inv_sigma_om)

    # Select the class with maximum score
    y_pred = np.argmax(scores, axis=1)

    # Gather the reconstruction corresponding to the predicted class
    x_m_pred = recon_candidates[np.arange(N), y_pred, :]

    return y_pred, x_m_pred


# ═══════════════════════════════════════════════════════════════════════
# 5. CENSORING UTILITIES
# ═══════════════════════════════════════════════════════════════════════

def create_censor_mask(border_width, img_shape=(28, 28)):
    """
    Create a boolean mask that censors a central square of the image.

    Parameters
    ----------
    border_width : int
        Number of border pixels to keep on each side.
        E.g., border_width=8 keeps rows/cols 0–7 and 20–27 (censors 8–19).
    img_shape : tuple
        Image dimensions (H, W).

    Returns
    -------
    obs_mask_flat : boolean ndarray of shape (H*W,)
        True for observed (uncensored) pixels.
    """
    H, W = img_shape
    mask = np.ones((1, H, W))
    mask[:, border_width:H - border_width, border_width:W - border_width] = 0
    return mask.flatten() == 1


def censor_images(X, border_width):
    """
    Zero out a central square of images.

    Parameters
    ----------
    X : ndarray of shape (N, H, W)
    border_width : int

    Returns
    -------
    X_censored : ndarray of shape (N, H, W) with central pixels set to 0.
    """
    X_censored = X.copy()
    H, W = X.shape[1], X.shape[2]
    X_censored[:, border_width:H - border_width, border_width:W - border_width] = 0
    return X_censored


# ═══════════════════════════════════════════════════════════════════════
# 6. BENCHMARKING
# ═══════════════════════════════════════════════════════════════════════

def benchmark_robustness(X_train, y_train, X_test, y_test, subset_size=500):
    """
    Benchmark classification accuracy under progressive pixel censoring.

    Compares:
      - Joint MAP (single inference): predict + reconstruct in one pass
      - Standard Generative (double inference): predict then reconstruct

    Parameters
    ----------
    X_train, y_train : Training data (28×28 images).
    X_test, y_test   : Test data.
    subset_size       : Number of test images to use (for speed).
    """
    X_train_flat = flatten_images(X_train)
    X_test_sub = X_test[:subset_size]
    y_test_sub = y_test[:subset_size]

    # Train the generative model
    print("Training class-conditional Gaussian models...")
    model = learn_class_conditional(X_train_flat, y_train)
    means = [m[0] for m in model]
    covs = [m[1] for m in model]
    priors = [m[3] for m in model]
    num_classes = len(model)

    # Progressive censoring: border widths from 2 to 13
    border_widths = range(2, 14, 2)
    acc_single = []
    acc_double = []
    time_single = []
    time_double = []
    pct_missing = []

    print(f"\nBenchmarking on {subset_size} test images...\n")

    for bw in border_widths:
        obs_mask = create_censor_mask(bw)
        miss_pct = int(np.sum(~obs_mask) * 100 / 784)
        pct_missing.append(miss_pct)

        X_censor = censor_images(X_test_sub, bw)
        X_censor_flat = flatten_images(X_censor)

        # --- Single Inference (Joint MAP) ---
        t0 = time.time()
        y_pred_s, _ = predict_joint_map(X_censor_flat, ~obs_mask, means, covs, priors)
        t_single = time.time() - t0
        a_single = np.sum(y_pred_s == y_test_sub) / subset_size

        # --- Double Inference (Standard Generative) ---
        t0 = time.time()
        y_pred_d = predict_generative(X_censor_flat, model, num_classes, obs_mask)
        t_double = time.time() - t0
        a_double = np.sum(y_pred_d == y_test_sub) / subset_size

        acc_single.append(a_single * 100)
        acc_double.append(a_double * 100)
        time_single.append(t_single)
        time_double.append(t_double)

        print(f"  {miss_pct:3d}% missing | Single: {a_single*100:6.2f}% "
              f"({t_single:.2f}s) | Double: {a_double*100:6.2f}% ({t_double:.2f}s)")

    # --- Plot Accuracy Comparison ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.plot(pct_missing, acc_single, "o-", label="Single Inference (Joint MAP)")
    ax1.plot(pct_missing, acc_double, "s-", label="Double Inference (Standard)")
    ax1.set_xlabel("Missing Pixels (%)")
    ax1.set_ylabel("Accuracy (%)")
    ax1.set_title("Classification Accuracy vs. Missing Pixels")
    ax1.legend()
    ax1.grid(True)

    ax2.plot(pct_missing, time_single, "o-", label="Single Inference (Joint MAP)")
    ax2.plot(pct_missing, time_double, "s-", label="Double Inference (Standard)")
    ax2.set_xlabel("Missing Pixels (%)")
    ax2.set_ylabel("Time (seconds)")
    ax2.set_title("Inference Time vs. Missing Pixels")
    ax2.legend()
    ax2.grid(True)

    plt.tight_layout()
    plt.savefig("benchmark_results.png", dpi=150)
    plt.show()

    print("\nResults saved to benchmark_results.png")


# ═══════════════════════════════════════════════════════════════════════
# ENTRY POINT
# ═══════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    X_train, y_train, X_test, y_test = load_mnist()
    print(f"MNIST loaded: {X_train.shape[0]} train, {X_test.shape[0]} test images.\n")

    benchmark_robustness(X_train, y_train, X_test, y_test, subset_size=500)
