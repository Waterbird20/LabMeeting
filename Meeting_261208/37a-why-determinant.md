---
marp: true
theme: serif
math: mathjax
---

<!-- _class: dense -->

<style scoped>
.columns { align-items: center; }
.columns .col:first-child { flex: 1.5; }
</style>

# <span class="cat method">Algorithm</span> Why the determinant

Real measurement sets ($d=4$, $N=2$): the entropy stays between 0.87 and 0.99 while the efficiency changes by six orders of magnitude.

<div class="columns">
<div class="col">

<figure class="figure">

![w:640](media/lead-why-det.png)

</figure>

</div>
<div class="col">

- One eigenvalue of $2\times10^{-11}$ leaves $S/S_{\max}=0.963$ but ruins the set. The entropy even ranks it above random circuits.
- The entropy pushes on a small $\lambda_i$ only logarithmically. The determinant pushes as $1/\lambda_i$, like the error $\sum_i\sigma_i^{-2}$.

</div>
</div>

$$
\frac{\partial S}{\partial\lambda_i}=-(\ln\lambda_i+1),\qquad\qquad \frac{\partial\ln\det\Pi'}{\partial\lambda_i}=\frac{1}{\lambda_i}
$$
