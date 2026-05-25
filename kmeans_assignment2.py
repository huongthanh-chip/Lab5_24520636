"""
K-Means Clustering - Assignment 2

- Generate a toy dataset having 1200 points following N((2, 2), I),
  200 points following N((8, 3), I), and 1000 points following N((3, 6), I).
- Use Numpy only to implement the K-means method.
- Train with EM method.
- Comment on the effect of different sizes among clusters.
"""

import numpy as np
import matplotlib.pyplot as plt

np.random.seed(42)

# ============================================================================
# 1. Generate toy dataset with different cluster sizes
# ============================================================================
mean1 = np.array([2.0, 2.0])
mean2 = np.array([8.0, 3.0])
mean3 = np.array([3.0, 6.0])
cov = np.array([[1.0, 0.0],
                [0.0, 1.0]])

N1, N2, N3 = 1200, 200, 1000
X1 = np.random.multivariate_normal(mean1, cov, N1)
X2 = np.random.multivariate_normal(mean2, cov, N2)
X3 = np.random.multivariate_normal(mean3, cov, N3)

X = np.vstack([X1, X2, X3])  # shape (2400, 2)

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
true_labels = np.array([0] * N1 + [1] * N2 + [2] * N3)
colors_map = {0: 'blue', 1: 'orange', 2: 'green'}
true_colors = [colors_map[t] for t in true_labels]
axes[0].scatter(X[:, 0], X[:, 1], c=true_colors, alpha=0.4, edgecolors='k', s=20)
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
                    c=cluster_colors[k], alpha=0.4, edgecolors='k', s=20, label=f'Cluster {k} ({len(cluster_points)} pts)')
axes[1].scatter(centroids[:, 0], centroids[:, 1],
                c='red', marker='X', s=200, edgecolors='black', label='Centroids')
axes[1].set_title('K-Means Clustering Result')
axes[1].set_xlabel('x1')
axes[1].set_ylabel('x2')
axes[1].legend()
axes[1].grid(True, linestyle='--', alpha=0.5)

plt.tight_layout()
plt.savefig('kmeans_assignment2_result.png', dpi=150)
plt.show()

print("Final centroids:")
print(centroids)
print("\nCluster sizes:")
for k in range(K):
    print(f"  Cluster {k}: {np.sum(labels == k)} points")

# ============================================================================
# 5. Comments on effect of different cluster sizes
# ============================================================================
print("""
[COMMENTS ON EFFECT OF DIFFERENT CLUSTER SIZES]

1. Centroid bias toward larger clusters:
   - K-means aims to minimize the total within-cluster sum of squares.
   - Larger clusters have more data points, so the algorithm is "pulled"
     toward minimizing their variance more aggressively.
   - As a result, centroids of smaller clusters may be shifted toward
     nearby larger clusters, especially if clusters are close together.

2. Imbalanced cluster boundary:
   - The decision boundary between a large cluster and a small cluster
     tends to shift toward the smaller cluster.
   - Points that originally belong to the small cluster may be incorrectly
     assigned to the large cluster because K-means optimizes global SSE,
     not per-cluster accuracy.

3. Vulnerability of small clusters:
   - Very small clusters (like our 200-point cluster vs 1200 and 1000)
     are at risk of being "absorbed" by larger neighbors.
   - If the small cluster is initialized poorly, it can even disappear
     (become empty) during EM iterations.

4. Practical implication:
   - K-means assumes roughly equal cluster sizes and spherical shapes.
   - For highly imbalanced data, K-means may produce suboptimal results.
   - Alternatives like Gaussian Mixture Models (GMM) or density-based
     methods (DBSCAN) handle imbalanced cluster sizes better.

5. In our experiment:
   - The 200-point cluster N((8, 3), I) is relatively isolated, so it
     is usually preserved. However, if it were closer to a large cluster,
     misclassification would increase significantly.
   - The centroids of the two large clusters (1200 and 1000 points) are
     very stable, while the small cluster centroid may show more variance
     across different random initializations.
""")
