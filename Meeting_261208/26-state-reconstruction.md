---
marp: true
theme: serif
math: mathjax
---

# <span class="cat method">Method</span> State reconstruction

Click frequencies $\hat p_k$ give linear equations, then the closest physical density matrix (Jung et al. 2025).

$$
\hat p-\omega_0\mathbf 1=X\vec r,\qquad
\hat\rho=\underset{\rho\succeq0,\ \operatorname{Tr}\rho=1}{\arg\min}\ \sum_k\big(\operatorname{Tr}(\Omega_k\rho)-\hat p_k\big)^2,\qquad
F=\operatorname{Tr}\sqrt{\sqrt\rho\,\hat\rho\,\sqrt\rho}
$$

- The paper states maximum-likelihood estimation with $\hat\rho$ Hermitian, positive and of unit trace. Its code solves the constrained least-squares problem above with a convex solver (CVXPY).
- The figure of merit is the infidelity $1-F$.
- Test: 36 products of Pauli eigenstates, 100 Monte Carlo runs each with Poisson shot noise.
