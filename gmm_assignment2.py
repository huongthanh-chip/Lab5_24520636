"""
Gaussian Mixture Model - Assignment 2

Use the Gaussian Mixture Model to filter out background of a given image.
"""

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

np.random.seed(42)

# ============================================================================
# 1. Load image
# ============================================================================
img_path = 'cow.jpg'
img = Image.open(img_path)
img_np = np.array(img)
print(f"Image shape: {img_np.shape}")

# Normalize pixel values to [0, 1] for numerical stability
if img_np.max() > 1:
    img_np = img_np / 255.0

H, W, C = img_np.shape

# ============================================================================
# 2. Prepare data: each pixel is a feature vector (R, G, B)
# ============================================================================
X = img_np.reshape(-1, C)  # shape (H*W, C)
N, D = X.shape

# ============================================================================
# 3. GMM implementation (Numpy only)
# ============================================================================

def multivariate_gaussian_pdf(x, mu, Sigma):
    """Multivariate Gaussian pdf."""
    D = len(mu)
    det = np.linalg.det(Sigma)
    inv = np.linalg.inv(Sigma)
    diff = x - mu
    if diff.ndim == 1:
        exponent = -0.5 * diff @ inv @ diff
        return (1.0 / ((2 * np.pi) ** (D / 2) * np.sqrt(det))) * np.exp(exponent)
    else:
        exponent = -0.5 * np.sum(diff @ inv * diff, axis=1)
        return (1.0 / ((2 * np.pi) ** (D / 2) * np.sqrt(det))) * np.exp(exponent)


def gmm_em(X, K, max_iters=50, tol=1e-3, seed=None):
    """
    Gaussian Mixture Model trained with EM.
    Returns pi, mu, Sigma, gamma, log_likelihoods.
    """
    if seed is not None:
        np.random.seed(seed)

    N, D = X.shape

    # K-means++ style initialization for better convergence
    idx = np.random.choice(N, 1, replace=False)
    mu = X[idx].copy()
    for _ in range(1, K):
        dists = np.min([np.sum((X - m) ** 2, axis=1) for m in mu], axis=0)
        probs = dists / dists.sum()
        new_idx = np.random.choice(N, p=probs)
        mu = np.vstack([mu, X[new_idx]])

    Sigma = np.array([np.eye(D) * 0.01 for _ in range(K)])  # small initial variance
    pi = np.ones(K) / K

    log_likelihoods = []

    for iteration in range(max_iters):
        # E-step
        gamma = np.zeros((N, K))
        for k in range(K):
            gamma[:, k] = pi[k] * multivariate_gaussian_pdf(X, mu[k], Sigma[k])

        gamma_sum = gamma.sum(axis=1, keepdims=True)
        gamma_sum[gamma_sum == 0] = 1e-10
        gamma /= gamma_sum

        # Log-likelihood
        log_likelihood = np.sum(np.log(gamma_sum.squeeze()))
        log_likelihoods.append(log_likelihood)

        if iteration > 0 and abs(log_likelihoods[-1] - log_likelihoods[-2]) < tol:
            print(f"Converged after {iteration} iterations")
            break

        # M-step
        Nk = gamma.sum(axis=0)
        Nk[Nk < 1e-10] = 1e-10

        for k in range(K):
            mu[k] = (gamma[:, k][:, np.newaxis] * X).sum(axis=0) / Nk[k]
            diff = X - mu[k]
            Sigma[k] = (gamma[:, k][:, np.newaxis, np.newaxis] *
                        (diff[:, :, np.newaxis] @ diff[:, np.newaxis, :])).sum(axis=0) / Nk[k]
            Sigma[k] += 1e-4 * np.eye(D)  # regularization

        pi = Nk / N
    else:
        print(f"Reached max iterations ({max_iters})")

    return pi, mu, Sigma, gamma, log_likelihoods


# ============================================================================
# 4. Train GMM with K=2 (background vs foreground)
# ============================================================================
K = 2
print("\nTraining GMM on image pixels...")
pi, mu, Sigma, gamma, log_likelihoods = gmm_em(X, K, max_iters=50, tol=1e-3, seed=42)

labels = np.argmax(gamma, axis=1)

print("Mixing coefficients:", pi)
print("Component means (RGB):")
for k in range(K):
    print(f"  Component {k}: {mu[k]}")

# Determine background: the component with the larger mixing coefficient
# (usually background occupies more area in the image)
bg_label = np.argmax(pi)
fg_label = 1 - bg_label
print(f"\nBackground component: {bg_label} (pi={pi[bg_label]:.4f})")
print(f"Foreground component: {fg_label} (pi={pi[fg_label]:.4f})")

# ============================================================================
# 5. Create foreground mask and extract foreground
# ============================================================================
mask = (labels == fg_label).reshape(H, W)

# Create foreground image with transparent/black background
foreground = img_np.copy()
foreground[~mask] = [0, 0, 0]  # Set background to black

# Also create a masked version preserving original colors where foreground is
foreground_rgba = np.zeros((H, W, 4))
foreground_rgba[:, :, :3] = img_np
foreground_rgba[:, :, 3] = mask.astype(float)

# ============================================================================
# 6. Visualization
# ============================================================================
fig, axes = plt.subplots(2, 3, figsize=(15, 10))

# Original image
axes[0, 0].imshow(img_np)
axes[0, 0].set_title('Original Image')
axes[0, 0].axis('off')

# Cluster labels
label_img = labels.reshape(H, W)
colors = np.array([[0, 0, 1], [1, 0.5, 0]])  # blue, orange
label_rgb = colors[label_img]
axes[0, 1].imshow(label_rgb)
axes[0, 1].set_title('GMM Component Labels')
axes[0, 1].axis('off')

# Foreground mask
axes[0, 2].imshow(mask, cmap='gray')
axes[0, 2].set_title('Foreground Mask')
axes[0, 2].axis('off')

# Foreground extracted (black background)
axes[1, 0].imshow(foreground)
axes[1, 0].set_title('Foreground (Black Background)')
axes[1, 0].axis('off')

# Background only
background = img_np.copy()
background[mask] = [0, 0, 0]
axes[1, 1].imshow(background)
axes[1, 1].set_title('Background Only')
axes[1, 1].axis('off')

# Log-likelihood convergence
axes[1, 2].plot(log_likelihoods, marker='o')
axes[1, 2].set_title('Log-Likelihood Convergence')
axes[1, 2].set_xlabel('Iteration')
axes[1, 2].set_ylabel('Log-Likelihood')
axes[1, 2].grid(True, linestyle='--', alpha=0.5)

plt.tight_layout()
plt.savefig('gmm_assignment2_result.png', dpi=150)
plt.show()

# ============================================================================
# 7. Comments
# ============================================================================
print("""
[COMMENTS ON GMM FOR BACKGROUND REMOVAL]

1. Modeling pixel distribution:
   - We treat each pixel as a sample in RGB color space.
   - The image is modeled as a mixture of two Gaussians: one for the background
     and one for the foreground (the cow).

2. Why K=2:
   - A simple scene with a distinct object on a relatively uniform background
     can be effectively segmented using 2 components.
   - The background typically has a more concentrated color distribution, while
     the foreground (cow) may have more varied colors.

3. Background identification:
   - We identify the background as the component with the larger mixing
     coefficient (pi), since the background usually occupies more pixels.
   - Alternatively, one could use the component whose mean color is closer to
     the image border or corners (common heuristic).

4. Advantages over thresholding:
   - Simple color thresholding would fail if foreground and background share
     similar colors.
   - GMM captures the full color distribution (mean and covariance), making it
     robust to gradual lighting changes and textured backgrounds.

5. Limitations:
   - GMM assumes Gaussian distributions; highly complex textures may need more
     components or spatial features (e.g., adding (x, y) coordinates).
   - Shadows and reflections can cause misclassification.
   - For this simple image, GMM with K=2 works reasonably well.

6. Possible improvements:
   - Use K>2 to model complex backgrounds (e.g., grass, sky, ground separately).
   - Add spatial coordinates (x, y) to the feature vector to enforce smoothness.
   - Post-process with morphological operations (erosion/dilation) to clean the mask.
""")
