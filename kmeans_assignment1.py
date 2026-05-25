"""
K-Means Clustering - Assignment 1

- Generate a toy dataset having 600 data points, 200 points of them following
  N((2, 2), I), 200 points following N((8, 3), I), and 200 points following N((3, 6), I).
- Use Numpy only to implement the K-means method.
- Train with EM method.
- Comment on the effect of initializing centroids randomly.
"""

import numpy as np
import matplotlib.pyplot as plt

np.random.seed(42)

# ============================================================================
# 1. Generate toy dataset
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
# 2. K-Means implementation using Numpy only
# ============================================================================

def kmeans(X, K, max_iters=100, tol=1e-4, seed=None):
    """
    K-Means clustering using the EM algorithm.

    Parameters
    ----------
    X : ndarray of shape (N, D)
        Dataset.
    K : int
        Number of clusters.
    max_iters : int
        Maximum number of iterations.
    tol : float
        Convergence tolerance for centroid movement.
    seed : int or None
        Random seed for centroid initialization.

    Returns
    -------
    centroids : ndarray of shape (K, D)
        Final cluster centers.
    labels : ndarray of shape (N,)
        Cluster index assigned to each data point.
    history : list
        List of centroids at each iteration (for visualization).
    """
    if seed is not None:
        np.random.seed(seed)

    N, D = X.shape
    # Randomly initialize centroids by picking K random data points
    idx = np.random.choice(N, K, replace=False)
    centroids = X[idx].copy()
    history = [centroids.copy()]

    for iteration in range(max_iters):
        # ---- E-step: assign each point to the nearest centroid ----
        # distances[i, k] = ||X[i] - centroids[k]||^2
        # Using broadcasting: (N, 1, D) - (1, K, D)
        diff = X[:, np.newaxis, :] - centroids[np.newaxis, :, :]  # (N, K, D)
        dists = np.sum(diff ** 2, axis=2)  # (N, K)
        labels = np.argmin(dists, axis=1)  # (N,)

        # ---- M-step: recompute centroids as the mean of assigned points ----
        new_centroids = np.zeros_like(centroids)
        for k in range(K):
            points_in_cluster = X[labels == k]
            if len(points_in_cluster) > 0:
                new_centroids[k] = points_in_cluster.mean(axis=0)
            else:
                # Reinitialize empty cluster randomly
                new_centroids[k] = X[np.random.choice(N)]

        history.append(new_centroids.copy())

        # Check convergence
        shift = np.linalg.norm(new_centroids - centroids)
        centroids = new_centroids
        if shift < tol:
            print(f"Converged after {iteration + 1} iterations")
            break
    else:
        print(f"Reached max iterations ({max_iters})")

    return centroids, labels, history


# ============================================================================
# 3. Train K-means
# ============================================================================
K = 3
centroids, labels, history = kmeans(X, K, max_iters=100, tol=1e-4, seed=42)

# ============================================================================
# 4. Visualization
# ============================================================================
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Plot 1: Original data with true labels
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

# Plot 2: Clustered data
cluster_colors = ['blue', 'orange', 'green']
for k in range(K):
    cluster_points = X[labels == k]
    axes[1].scatter(cluster_points[:, 0], cluster_points[:, 1],
                    c=cluster_colors[k], alpha=0.5, edgecolors='k', s=30, label=f'Cluster {k}')
axes[1].scatter(centroids[:, 0], centroids[:, 1],
                c='red', marker='X', s=200, edgecolors='black', label='Centroids')
axes[1].set_title('K-Means Clustering Result')
axes[1].set_xlabel('x1')
axes[1].set_ylabel('x2')
axes[1].legend()
axes[1].grid(True, linestyle='--', alpha=0.5)

plt.tight_layout()
plt.savefig('kmeans_assignment1_result.png', dpi=150)
plt.show()

print("Final centroids:")
print(centroids)

# ============================================================================
# 5. Experiment: Effect of random initialization
# ============================================================================
print("\n--- Effect of random initialization ---")
seeds = [0, 1, 7, 13, 42, 99, 123, 2024]
all_centroids = []
for s in seeds:
    c, l, _ = kmeans(X, K, max_iters=100, tol=1e-4, seed=s)
    all_centroids.append(c)
    # Compute within-cluster sum of squares (WCSS)
    wcss = 0.0
    for k in range(K):
        pts = X[l == k]
        if len(pts) > 0:
            wcss += np.sum((pts - c[k]) ** 2)
    print(f"Seed {s:4d} -> WCSS: {wcss:.4f}")

# ============================================================================
# 6. Comments on random initialization
# ============================================================================
print("""
[COMMENTS ON RANDOM INITIALIZATION]

1. Sensitivity to initial centroids:
   - K-means is highly sensitive to the initial placement of centroids because
     the objective function (sum of squared distances) is non-convex.
   - Different random seeds can lead to different local minima, resulting in
     different final cluster assignments and WCSS values.

2. Convergence speed:
   - Good initialization (centroids near true cluster centers) leads to faster
     convergence (fewer iterations).
   - Poor initialization may require more iterations or get stuck in suboptimal
     solutions.

3. Empty clusters:
   - Random initialization can occasionally place multiple centroids near each
     other, causing one cluster to become empty. In our implementation, we
     reinitialize empty clusters randomly to handle this issue.

4. Practical recommendation:
   - Run K-means multiple times with different random seeds and choose the
     solution with the lowest WCSS (K-means++ is a popular improvement).
   - With well-separated, balanced clusters like our toy dataset, most random
     initializations converge to the correct solution.
""")
