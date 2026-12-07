---
marp: true
theme: serif
math: mathjax
---

<style scoped>
.columns .col:first-child { flex: 1.05; }
.columns { align-items: center; }
</style>

# <span class="cat method">Method</span> Mean squared error

The inverse undoes the stretch, so a small $\sigma_i$ amplifies the noise.

<div class="columns">
<div class="col">

$$
X^{+}=V\Sigma^{-1}U^\top,\qquad \hat{\vec r}-\vec r=X^{+}\epsilon
$$

$$
\mathbb E\,\lvert\hat{\vec r}-\vec r\rvert^2=\delta p^2\sum_i\sigma_i^{-2}
$$

- Noise $\delta p$ on each outcome. A sphere of radius $\delta p$ becomes the error ellipsoid with semi-axes $\delta p/\sigma_i$.
- The detector fixes $\sum_i\sigma_i^2=K\lvert\vec\omega\rvert^2$, so $\sum_i\sigma_i^{-2}\ge P^2/(K\lvert\vec\omega\rvert^2)$.
- The error is smallest when all $\sigma_i$ are equal.

</div>
<div class="col">

<figure class="figure">

![w:500](media/g-inverse-error.png)

</figure>

</div>
</div>
