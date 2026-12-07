---
marp: true
theme: serif
math: mathjax
---

<!-- _class: dense -->

<style scoped>
.columns { align-items: center; }
.columns .col:first-child { flex: 0.5; }
</style>

# <span class="cat method">Algorithm</span> FISTA

A projected gradient method with momentum (Beck and Teboulle 2009): extrapolate, take a gradient step, project back.

$$
y_t=\rho_t+\beta_t\,(\rho_t-\rho_{t-1}),\qquad \rho_{t+1}=\mathcal P\big(y_t-\tau_t\nabla f(y_t)\big),\qquad f(\rho)=\sum_k\big[n\,p_k(\rho)-c_k\ln p_k(\rho)\big]
$$

$$
\mathcal P(V\operatorname{diag}(w)V^\dagger)=V\operatorname{diag}\big(\max(w_i-\theta,0)\big)V^\dagger,\qquad \textstyle\sum_i\max(w_i-\theta,0)=1
$$

<div class="columns">
<div class="col">

<figure class="figure">

![w:330](media/lead-fista.png)

</figure>

</div>
<div class="col">

- Momentum $\beta_t\to1$ gives error $O(1/T^2)$ after $T$ steps, against $O(1/T)$ without it. It is reset when it points uphill.
- $\ln p_k$ has no global step bound, so $\tau_t$ is halved until $f$ decreases enough, then grown by 1.2.
- Start: projected linear inversion. Stop: $\lVert\rho_{t+1}-\rho_t\rVert<10^{-9}$ or 3000 steps.

</div>
</div>
