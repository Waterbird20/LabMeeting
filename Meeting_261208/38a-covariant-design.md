---
marp: true
theme: serif
math: mathjax
---

<!-- _class: dense -->

<style scoped>
.columns { align-items: center; }
.columns .col:first-child { flex: 0.8; }
</style>

# <span class="cat method">Problem</span> Group-covariant measurement

One circuit $G_0$ and the Weyl–Heisenberg group generate all $K=D^2$ settings.

$$
G_g=G_0W_g,\qquad \Omega_g=W_g^\dagger\Omega_0W_g,\qquad W_g=\bigotimes_{n=1}^{N}\mathsf X^{a_n}\mathsf Z^{b_n},\qquad \mathsf X\ket{x}=\ket{x+1},\ \ \mathsf Z\ket{x}=\omega^x\ket{x}
$$

$$
a_n,b_n\in\{0,1,\dots,d-1\},\qquad g=(a,b)\in\mathbb Z_d^{2N}:\ d^{2N}=D^2\ \text{elements, the size of a GSIC},\qquad \omega=e^{2\pi i/d}
$$

<div class="columns">
<div class="col">

<figure class="figure">

![w:400](media/s-covariant-circuit.png)

</figure>

</div>
<div class="col">


- Applying the group only permutes the settings, so $\Pi$ is unchanged. Its eigenvectors are therefore the Weyl operators $W_h$, whatever $G_0$ is.
- Only the $D^2-1$ eigenvalues depend on $G_0$: the weights of $\Omega_0$ on each $W_h$. Making them equal gives a GSIC, so restricting to this family loses nothing.

</div>
</div>
