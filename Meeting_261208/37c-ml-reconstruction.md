---
marp: true
theme: serif
math: mathjax
---

<!-- _class: dense -->

# <span class="cat method">Algorithm</span> Maximum-likelihood reconstruction

Above $D=27$ a convex solver no longer fits in memory, so the Poisson likelihood is maximised by an accelerated projected gradient method (FISTA).

<figure class="figure">

![w:820](media/s-qst-pipeline.png)

</figure>

$$
\max_{\rho\succeq0,\ \operatorname{tr}\rho=1}\ \sum_k\big[c_k\ln p_k(\rho)-n\,p_k(\rho)\big],\qquad p_k(\rho)=\operatorname{tr}(\Omega_k\rho)
$$

- $c_k$ clicks out of $n$ shots of setting $k$. The log-likelihood is concave, so there are no local maxima.
- The pseudo-inverse $X^+$ is computed once per measurement set (92 s at $D=125$), then reused (0.064 s per sample).
- The exact linear-inversion error $\frac1n\sum_{jk}(X^+)_{jk}^2\,p_k$ ranks designs with no simulated shots.
