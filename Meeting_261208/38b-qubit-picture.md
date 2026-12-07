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

# <span class="cat method">Problem</span> One qubit

For one qubit the group is the Pauli group $\{I,\mathsf X,\mathsf Y,\mathsf Z\}$, and each conjugation flips two components of the normal.

<div class="columns">
<div class="col">

<figure class="figure">

<video src="media/s-covariant-qubit.mp4" poster="media/s-covariant-qubit.png" width="660" controls autoplay loop muted playsinline preload="none"></video>

</figure>

</div>
<div class="col">

$$
X^\top X=4\lvert\vec\omega\rvert^2\operatorname{diag}(n_x^2,n_y^2,n_z^2)
$$

$$
(\sigma_1,\sigma_2,\sigma_3)=2\lvert\vec\omega\rvert\,(\lvert n_x\rvert,\lvert n_y\rvert,\lvert n_z\rvert)
$$

- The singular values are equal when $\lvert n_x\rvert=\lvert n_y\rvert=\lvert n_z\rvert$.
- The four normals then form the regular tetrahedron: the qubit SIC measurement, the tetrahedral set of section 1.

</div>
</div>
