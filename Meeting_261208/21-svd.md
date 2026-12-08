---
marp: true
theme: serif
math: mathjax
---

<style scoped>
.columns .col:first-child { flex: 1.45; }
.columns { align-items: center; }
</style>

# <span class="cat method">Method</span> Singular value decomposition

Every matrix is a rotation, a stretch and a rotation.

$$
X=U\Sigma V^\top=\sum_i\sigma_i\,\vec u_i\,\vec v_i^{\,\top},\qquad \sigma_i\ge0
$$

<figure class="figure">

<video src="media/g-svd-sphere.mp4" poster="media/g-svd-sphere.png" width="660" controls autoplay loop muted playsinline preload="none"></video>

</figure>


