---
marp: true
theme: serif
math: mathjax
---

<!-- _class: dense -->

# <span class="cat method">Algorithm</span> Bound and efficiency

The detector fixes the total sensitivity, so the best possible error is known before any optimisation.

$$
\sum_i\sigma_i^2=Ks^2\quad\Rightarrow\quad\sum_{i=1}^{D^2-1}\sigma_i^{-2}\ge\frac{(D^2-1)^2}{Ks^2},\qquad \eta=\frac{(D^2-1)^2/(Ks^2)}{\sum_i\sigma_i^{-2}}\in[0,1]
$$

$$
\text{determinant objective:}\quad \min\big(-\ln\det X^\top X\big)=\min\Big(-\sum_i\ln\sigma_i^2\Big)
$$

- Every setting rotates the same $M$, so every row of $X$ has the length $s$, and Cauchy–Schwarz gives the bound, reached only when all $\sigma_i$ are equal.
- Two numbers judge a set.
    - the efficiency $\eta$ relative to the bound ($\eta=1$ for equal singular values
    - $\sigma_{\min}/\sigma_{\max}$.
- $-\ln\det$ diverges as any $\sigma_i\to0$, so it pushes up the smallest singular values.
