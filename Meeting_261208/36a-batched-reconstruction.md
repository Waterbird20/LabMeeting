---
marp: true
theme: serif
math: mathjax
---

<!-- _class: dense -->

<style scoped>
table { font-size: 0.85em; margin: 0.2em auto; }
</style>

# <span class="cat method">Program</span> Batched reconstruction

All Monte Carlo samples move together, so each iteration of the maximum-likelihood fit (algorithm layer) is a few matrix products instead of many vector products.

$$
\big[\,p^{(1)}\ \cdots\ p^{(S)}\,\big]=X\,\big[\,r^{(1)}\ \cdots\ r^{(S)}\,\big]\qquad(S\ \text{samples in one GEMM})
$$

| case | one sample at a time | batched, per sample |
|---|---|---|
| $d=5$, $N=1$ | 0.14 s | 0.022 s |
| $d=4$, $N=3$ (300 iterations) | 2.6 s | 0.70 s |
| $d=5$, $N=3$ (300 iterations) | 31 s | 5.8 s |

- Converged samples are masked out, so the batch shrinks as samples finish.
- Each sample keeps its own step size, so one hard sample does not slow the others.
