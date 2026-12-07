---
marp: true
theme: serif
math: mathjax
---

# <span class="cat method">Method</span> Gram matrix

All $\sigma_i$ should be equal. Our paper measures this in three steps (Jung et al. 2025).

$$
X\,\,\longrightarrow\,\,\Pi=X^\dagger X=V\Sigma^2V^\top\,\,\xrightarrow{\ \text{eigensolver}\ }\,\,\sigma_i^2\,\,\longrightarrow\,\,\lambda_i=\frac{\sigma_i^2}{\sum_j\sigma_j^2}\,\,\longrightarrow\,\,S=-\sum_i\lambda_i\ln\lambda_i
$$

- **Gram matrix.** $\Pi$ is real, symmetric and $P\times P$, with eigenvalues $\sigma_i^2\ge0$.
- **Symmetric eigendecomposition.** It applies to $\Pi$ and returns the $\sigma_i^2$ directly, real and sorted.
- **Entropy.** The $\lambda_i$ form a probability vector, and $S$ is concave and saturates at $\ln P$ exactly when all $\lambda_i=1/P$.
