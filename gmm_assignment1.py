"""
Gaussian Mixture Model - Assignment 1

- Use Numpy only to implement the Gaussian Mixture Model.
- Train Gaussian Mixture Model with EM method.
"""

import numpy as np
import matplotlib.pyplot as plt

np.random.seed(42)

# ============================================================================
# 1. Generate toy dataset (same as K-means Assignment 1 for comparison)
# ============================================================================
mean1 = np.array([2.0, 2.0])
mean2 = np.array([8.0, 3.0])
mean3 = np.array([3.0, 6.0])
cov = np.array([[1.0, 0.0],
                [0.0, 1.0]])

N_per_cluster = 200
X1 = np.random.multivariate_normal(mean1, cov, N_per_cluster)
X2 = np.random.multivariate_normal(mean2, cov, N_per_cluster)
X3 = np.random.multivariate_normal(mean3, cov, N_per_cluster)

X = np.vstack([X1, X2, X3])  # shape (600, 2)

# ============================================================================
# 2. GMM implementation using Numpy only
# ============================================================================

def multivariate_gaussian_pdf(x, mu, Sigma):
    """
    Compute the multivariate Gaussian pdf for a single point or array of points.

    Parameters
    ----------
    x : ndarray of shape (D,) or (N, D)
    mu : ndarray of shape (D,)
    Sigma : ndarray of shape (D, D)

    Returns
    -------
    pdf : float or ndarray of shape (N,)
    """
    D = len(mu)
    det = np.linalg.det(Sigma)
    inv = np.linalg.inv(Sigma)
    diff = x - mu  # (D,) or (N, D)
    if diff.ndim == 1:
        exponent = -0.5 * diff @ inv @ diff
        return (1.0 / ((2 * np.pi) ** (D / 2) * np.sqrt(det))) * np.exp(exponent)
    else:
        # Vectorized version for multiple points
        exponent = -0.5 * np.sum(diff @ inv * diff, axis=1)
        return (1.0 / ((2 * np.pi) ** (D / 2) * np.sqrt(det))) * np.exp(exponent)


def gmm_em(X, K, max_iters=100, tol=1e-3, seed=None):
    """
    Gaussian Mixture Model trained with the EM algorithm.

    Parameters
    ----------
    X : ndarray of shape (N, D)
    K : int
        Number of components.
    max_iters : int
    tol : float
        Convergence tolerance for log-likelihood.
    seed : int or None

    Returns
    -------
    pi : ndarray of shape (K,)
    mu : ndarray of shape (K, D)
    Sigma : ndarray of shape (K, D, D)
    gamma : ndarray of shape (N, K)
    log_likelihoods : list
    """
    if seed is not None:
        np.random.seed(seed)

    N, D = X.shape

    # Initialize parameters
    idx = np.random.choice(N, K, replace=False)
    mu = X[idx].copy()
    Sigma = np.array([np.eye(D) for _ in range(K)])
    pi = np.ones(K) / K

    log_likelihoods = []

    for iteration in range(max_iters):
        # ------------------ E-step ------------------
        gamma = np.zeros((N, K))
        for k in range(K):
            gamma[:, k] = pi[k] * multivariate_gaussian_pdf(X, mu[k], Sigma[k])
        
        # Normalize responsibilities
        gamma_sum = gamma.sum(axis=1, keepdims=True)
        gamma_sum[gamma_sum == 0] = 1e-10  # avoid division by zero
        gamma /= gamma_sum

        # Compute log-likelihood
        log_likelihood = np.sum(np.log(gamma_sum.squeeze()))
        log_likelihoods.append(log_likelihood)

        # Check convergence
        if iteration > 0 and abs(log_likelihoods[-1] - log_likelihoods[-2]) < tol:
            print(f"Converged after {iteration} iterations")
            break

        # ------------------ M-step ------------------
        Nk = gamma.sum(axis=0)  # (K,)
        Nk[Nk < 1e-10] = 1e-10  # avoid division by zero

        for k in range(K):
            mu[k] = (gamma[:, k][:, np.newaxis] * X).sum(axis=0) / Nk[k]
            diff = X - mu[k]  # (N, D)
            Sigma[k] = (gamma[:, k][:, np.newaxis, np.newaxis] *
                        (diff[:, :, np.newaxis] @ diff[:, np.newaxis, :])).sum(axis=0) / Nk[k]
            # Add small regularization to ensure positive definiteness
            Sigma[k] += 1e-6 * np.eye(D)

        pi = Nk / N
    else:
        print(f"Reached max iterations ({max_iters})")

    return pi, mu, Sigma, gamma, log_likelihoods


# ============================================================================
# 3. Train GMM
# ============================================================================
K = 3
pi, mu, Sigma, gamma, log_likelihoods = gmm_em(X, K, max_iters=100, tol=1e-4, seed=42)
labels = np.argmax(gamma, axis=1)

print("Final mixing coefficients (pi):", pi)
print("Final means (mu):")
print(mu)
print("Final covariances (Sigma):")
for k in range(K):
    print(f"  Component {k}:\n{Sigma[k]}")

# ============================================================================
# 4. Visualization
# ============================================================================
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# Plot 1: Original data
colors_true = ['blue'] * N_per_cluster + ['orange'] * N_per_cluster + ['green'] * N_per_cluster
axes[0].scatter(X[:, 0], X[:, 1], c=colors_true, alpha=0.5, edgecolors='k', s=30)
axes[0].scatter([mean1[0], mean2[0], mean3[0]],
                [mean1[1], mean2[1], mean3[1]],
                c='red', marker='X', s=200, edgecolors='black', label='True means')
axes[0].set_title('Original Data (True Labels)')
axes[0].set_xlabel('x1')
axes[0].set_ylabel('x2')
axes[0].legend()
axes[0].grid(True, linestyle='--', alpha=0.5)

# Plot 2: GMM clustering result
cluster_colors = ['blue', 'orange', 'green']
for k in range(K):
    cluster_points = X[labels == k]
    axes[1].scatter(cluster_points[:, 0], cluster_points[:, 1],
                    c=cluster_colors[k], alpha=0.5, edgecolors='k', s=30, label=f'Component {k}')
axes[1].scatter(mu[:, 0], mu[:, 1],
                c='red', marker='X', s=200, edgecolors='black', label='GMM means')
axes[1].set_title('GMM Clustering Result')
axes[1].set_xlabel('x1')
axes[1].set_ylabel('x2')
axes[1].legend()
axes[1].grid(True, linestyle='--', alpha=0.5)

# Plot 3: Log-likelihood convergence
axes[2].plot(log_likelihoods, marker='o')
axes[2].set_title('Log-Likelihood Convergence')
axes[2].set_xlabel('Iteration')
axes[2].set_ylabel('Log-Likelihood')
axes[2].grid(True, linestyle='--', alpha=0.5)

plt.tight_layout()
plt.savefig('gmm_assignment1_result.png', dpi=150)
plt.show()

# ============================================================================
# 5. Comparison with K-means and comments
# ============================================================================
print("""
[COMMENTS ON GMM vs K-MEANS]

1. Soft assignment vs Hard assignment:
   - K-means performs hard assignment: each point belongs to exactly one cluster.
   - GMM performs soft assignment via responsibilities gamma(z_nk), which represent
     the probability that point n belongs to component k.
   - This makes GMM more expressive and better suited for overlapping clusters.

2. Cluster shape flexibility:
   - K-means assumes spherical clusters with equal variance (isotropic).
   - GMM models full covariance matrices, allowing elliptical clusters of arbitrary
     orientation and size. This is a major advantage for real-world data.

3. Probabilistic interpretation:
   - GMM provides a generative model: p(x) = sum_k pi_k * N(x | mu_k, Sigma_k).
   - This allows density estimation, anomaly detection, and principled statistical
     inference beyond simple clustering.

4. EM algorithm similarity:
   - Both K-means and GMM use EM, but GMM's E-step computes posterior probabilities
     while K-means' E-step assigns to the nearest centroid (binary indicator).
   - GMM's M-step updates means, covariances, and mixing coefficients, whereas
     K-means only updates centroids.

5. Computational cost:
   - GMM is more computationally expensive per iteration due to matrix inversions
     (covariances) and exponential computations (Gaussian pdf).
   - K-means is faster and scales better to very large datasets.

6. Convergence behavior:
   - GMM log-likelihood increases monotonically (guaranteed by EM).
   - K-means objective (WCSS) decreases monotonically.
   - GMM typically requires fewer iterations but each iteration is slower.
""")
