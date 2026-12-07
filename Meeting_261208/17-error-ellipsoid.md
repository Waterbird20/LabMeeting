---
marp: true
theme: serif
math: mathjax
---

# <span class="cat method">Method</span> Error ellipsoid

A noisy outcome turns each plane into a slab. The state lies anywhere in their intersection.

<figure class="figure">

<video src="media/q-slabs.mp4" poster="media/q-slabs.png" width="580" controls autoplay loop muted playsinline preload="none"></video>

</figure>

- Spread normals give a small, round intersection. Crowded normals give a long, thin one.
- The error ellipsoid is $\operatorname{Cov}(\hat{\vec r})=\delta p^2(X^\top X)^{-1}$, round exactly when $X^\top X\propto I$.
