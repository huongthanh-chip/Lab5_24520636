"""
K-Means Clustering - Assignment 3

- Generate a toy dataset having 600 data points:
  - 200 points following N((2, 2), Sigma1)
  - 200 points following N((8, 3), Sigma1)
  - 200 points following N((3, 6), Sigma2)
  where Sigma1 = I and Sigma2 = diag(10, 1).
- Use Numpy only to implement the K-means method.
- Train with EM method.
- Comment on the effect of distribution N((3, 6), Sigma2).
"""

import numpy as np
import matplotlib.pyplot as plt

np.random.seed(42)

# ============================================================================
# 1. Generate toy dataset with different covariances
# ============================================================================
mean1 = np.array([2.0, 2.0])
mean2 = np.array([8.0, 3.0])
mean3 = np.array([3.0, 6.0])

Sigma1 = np.array([[1.0, 0.0],
                   [0.0, 1.0]])
Sigma2 = np.array([[10.0, 0.0],
                   [0.0, 1.0]])

N_per_cluster = 200
X1 = np.random.multivariate_normal(mean1, Sigma1, N_per_cluster)
X2 = np.random.multivariate_normal(mean2, Sigma1, N_per_cluster)
X3 = np.random.multivariate_normal(mean3, Sigma2, N_per_cluster)

X = np.vstack([X1, X2, X3])  # shape (600, 2)

# ============================================================================
# 2. K-Means implementation using Numpy only
# ============================================================================

def kmeans(X, K, max_iters=100, tol=1e-4, seed=None):
    """
    K-Means clustering using the EM algorithm.
    """
    if seed is not None:
        np.random.seed(seed)

    N, D = X.shape
    idx = np.random.choice(N, K, replace=False)
    centroids = X[idx].copy()

    for iteration in range(max_iters):
        # E-step
        diff = X[:, np.newaxis, :] - centroids[np.newaxis, :, :]  # (N, K, D)
        dists = np.sum(diff ** 2, axis=2)  # (N, K)
        labels = np.argmin(dists, axis=1)  # (N,)

        # M-step
        new_centroids = np.zeros_like(centroids)
        for k in range(K):
            points_in_cluster = X[labels == k]
            if len(points_in_cluster) > 0:
                new_centroids[k] = points_in_cluster.mean(axis=0)
            else:
                new_centroids[k] = X[np.random.choice(N)]

        shift = np.linalg.norm(new_centroids - centroids)
        centroids = new_centroids
        if shift < tol:
            print(f"Converged after {iteration + 1} iterations")
            break
    else:
        print(f"Reached max iterations ({max_iters})")

    return centroids, labels


# ============================================================================
# 3. Train K-means
# ============================================================================
K = 3
centroids, labels = kmeans(X, K, max_iters=100, tol=1e-4, seed=42)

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
plt.savefig('kmeans_assignment3_result.png', dpi=150)
plt.show()

print("Final centroids:")
print(centroids)
print("\nCluster sizes:")
for k in range(K):
    print(f"  Cluster {k}: {np.sum(labels == k)} points")

# ============================================================================
# 5. Comments on effect of N((3, 6), Sigma2)
# ============================================================================
print("""
[COMMENTS ON EFFECT OF N((3, 6), Sigma2) WITH ANISOTROPIC COVARIANCE]

1. Violation of spherical assumption:
   - K-means implicitly assumes that clusters are spherical (isotropic)
     and have similar variances in all directions.
   - Sigma2 = diag(10, 1) creates an elliptical cluster that is stretched
     along the x-axis with much larger variance (10) than the y-axis (1).
   - This violates K-means' fundamental assumption.

2. Centroid misalignment:
   - The K-means centroid for the stretched cluster tends to be pulled
     toward the densest region, which may not coincide with the true mean.
   - Because the cluster is elongated, points far from the centroid along
     the long axis contribute large squared distances, distorting the center.

3. Boundary distortion and misclassification:
   - The Euclidean distance metric used by K-means cannot capture the
     anisotropic shape of the ellipse.
   - Points at the ends of the elongated cluster may be closer to centroids
     of other spherical clusters, leading to incorrect assignments.
   - The decision boundary becomes a straight line (perpendicular bisector)
     rather than an ellipse-aligned boundary.

4. Impact on overall performance:
   - Compared to Assignment 1 where all clusters are isotropic with Sigma=I,
     the clustering accuracy for the anisotropic cluster degrades.
   - The WCSS (within-cluster sum of squares) for the stretched cluster
     will be disproportionately large.

5. Practical recommendation:
   - For elliptical or elongated clusters, Gaussian Mixture Models (GMM)
     with full covariance matrices are much more appropriate because they
     can model cluster shape and orientation.
   - Alternatively, feature scaling or PCA can sometimes help, but for
     strongly anisotropic clusters, K-means is fundamentally limited.
""")
