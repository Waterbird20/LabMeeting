---
marp: true
theme: serif
math: mathjax
---

<!-- _class: dense -->

# <span class="cat method">Algorithm</span> Cholesky factorisation

The determinant objective needs only $\det\Pi$, which a triangular factor gives without any eigenvalue.

<figure class="figure">

![w:1000](media/s-cholesky.png)

</figure>

- Any symmetric positive definite $\Pi=X^\top X$ factors as $LL^\top$ in $P^3/3$ flops, half of a general LU factorisation.
- The same factor gives the objective from its diagonal and the gradient $\Pi^{-1}$ by two triangular solves.
