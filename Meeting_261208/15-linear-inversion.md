---
marp: true
theme: serif
math: mathjax
---

# <span class="cat method">Method</span> Linear inversion

Each setting fixes one plane. Three planes with independent normals meet at the state.

<figure class="figure">

<video src="media/q-slices.mp4" poster="media/q-slices.png" width="600" controls autoplay loop muted playsinline preload="none"></video>

</figure>

- Row $k$ of $X$ is the vector $\vec\omega^{(k)}$ of setting $k$: its normal, with length $\lvert\vec\omega^{(k)}\rvert$.
- For $K>3$ settings, $\hat{\vec r}=X^+(\hat p-\omega_0\mathbf 1)$ is the least-squares solution.
