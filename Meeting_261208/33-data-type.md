---
marp: true
theme: serif
math: mathjax
---

<!-- _class: dense -->

<style scoped>
table { font-size: 0.8em; margin: 0.2em auto; }
</style>

# <span class="cat method">Data type</span> Floating-point precision

Our key metric $\sigma_{\min}/\sigma_{\max}=1/\kappa(X)$ is exactly the quantity that rounding damages first.

$$
\frac{\delta\sigma_{\min}}{\sigma_{\min}}\approx u\,\kappa(X)\ \ (\text{SVD of }X),\qquad \frac{\delta\sigma_{\min}^2}{\sigma_{\min}^2}\approx u\,\kappa(X)^2=u\,\kappa(\Pi)\ \ (\text{via }\Pi=X^\top X)
$$

| format | unit roundoff $u$ | $u\,\kappa(\Pi)$ at $\kappa(X)=10^4$ | at $\kappa(X)=7\times10^4$ | verdict |
|---|---|---|---|---|
| FP32 | $6\times10^{-8}$ | 6 | 300 | Cholesky fails, $\sigma_{\min}$ meaningless |
| FP64 | $1.1\times10^{-16}$ | $10^{-8}$ | $6\times10^{-7}$ | accurate |

- Random (Haar) circuits reach $\sigma_{\min}/\sigma_{\max}=4.6\times10^{-5}$ ($d=4$, $N=3$) and $1.4\times10^{-5}$ ($d=3$, $N=4$). Cholesky of $\Pi$ and the gradient $\Pi^{-1}$ need $u\,\kappa(\Pi)\ll1$.
- Cost: FP64 doubles the memory, and the Apple GPU has no FP64. Mixed precision (FP32 products, FP64 refinement) was not tried.
- $\Omega=B^\dagger B$ is positive semidefinite by construction, so rounding cannot break its positivity.
