---
marp: true
theme: serif
math: mathjax
---

<!-- _class: dense -->

<style scoped>
.columns { align-items: center; }
.columns .col:first-child { flex: 1.35; }
</style>

# <span class="cat method">Program</span> Circuit construction

Two rewrites of how each setting is built, measured together: 26.4 s $\to$ 6.3 s per forward pass at $d=5$, $N=3$.

<div class="columns">
<div class="col">

$$
\Omega=G^\dagger MG=B^\dagger B,\qquad B=\sqrt{M}\,G,\qquad B\leftarrow B\,V_l
$$

- $M$ is diagonal and positive, so $\sqrt M$ is an elementwise square root. One-sided propagation needs one matrix product per layer instead of two, and $B^\dagger B$ is positive semidefinite by construction.

$$
V_l=u_{l,1}\otimes\cdots\otimes u_{l,N}\ \ \text{as one } D\times D\ \text{GEMM}
$$

- One matrix product instead of $N$ tensor contractions: about 17 times more flops, but 195 GFLOP/s instead of 1 to 2. The $ZZ$ layers are diagonal, so they become an elementwise phase.

</div>
<div class="col">

<figure class="figure">

![w:400](media/s-kron-layer.png)

</figure>

</div>
</div>

- The two changes were not measured separately. The gain of $B^\dagger B$ is argued by counting products.
