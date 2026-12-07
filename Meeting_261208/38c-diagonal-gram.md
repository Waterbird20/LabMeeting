---
marp: true
theme: serif
math: mathjax
---

<!-- _class: dense -->

<style scoped>
.columns { align-items: center; }
.columns .col:first-child { flex: 1.1; }
</style>

# <span class="cat method">Problem</span> Diagonal Gram matrix

Write each element in the Weyl basis, a generalised Bloch vector. The group only changes phases, so $X$ factorises.

<div class="columns">
<div class="col">

$$
\Omega_0=\frac1D\sum_h c_h\,W_h,\qquad c_h=\operatorname{tr}(W_h^\dagger\Omega_0)
$$

$$
W_g^\dagger W_hW_g=\chi_h(g)\,W_h,\qquad \chi_h(g)=\omega^{\,a\cdot b'-b\cdot a'}
$$

$$
X=\frac{1}{\sqrt D}\,\Phi\,\operatorname{diag}(c_h),\qquad \Phi_{gh}=\chi_h(g),\qquad \Phi^\dagger\Phi=D^2\,\mathbb 1
$$

$$
\Pi=X^\dagger X=D\operatorname{diag}\big(\lvert c_h\rvert^2\big)
$$

</div>
<div class="col">

One qubit, $c=(c_x,c_y,c_z)$:

$$
X\propto\begin{pmatrix}+&+&+\\+&-&-\\-&+&-\\-&-&+\end{pmatrix}\begin{pmatrix}c_x&&\\&c_y&\\&&c_z\end{pmatrix}
$$

- Rows are settings $g$, columns are Weyl components $h$.
- $\Phi$ is a discrete Fourier matrix. Its columns are orthogonal, so $\Pi$ is diagonal.

</div>
</div>

The SVD is known without computing it! Right singular vectors $W_h$, singular values $\sigma_h=\sqrt D\,\lvert c_h\rvert$.
