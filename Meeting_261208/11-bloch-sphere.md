---
marp: true
theme: serif
math: mathjax
---

<style scoped>
.columns { align-items: center; }
.columns .col:first-child { flex: 1.25; }
</style>

# <span class="cat intro">Intro</span> Bloch sphere

A qubit state is a vector of the unit ball. Tomography estimates its three coordinates.

<div class="columns">
<div class="col">

$$
\rho=\tfrac12\left(I+\vec r\cdot\vec\sigma\right),\qquad r_j=\operatorname{Tr}(\rho\,\sigma_j)
$$

- Pure states lie on the surface, $\lvert\vec r\rvert=1$, and mixed states inside, $\lvert\vec r\rvert<1$.
- The coordinates $r_x,r_y,r_z$ are the expectation values of the Pauli operators.

</div>
<div class="col">

<figure class="figure">

![h:390](media/q-bloch.png)

</figure>

</div>
</div>
