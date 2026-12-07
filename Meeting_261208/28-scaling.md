---
marp: true
theme: serif
math: mathjax
---

<style scoped>
.columns { align-items: center; }
</style>

# <span class="cat ongoing">Ongoing</span> Scaling

For $N$ qudits of dimension $d$ the Gram matrix grows as $D^4$.

<div class="columns">
<div class="col">

| $d$ | $N$ | $D=d^N$ | $K=D^2$ | $\Pi$ (float64) |
|---:|---:|---:|---:|---:|
| 2 | 2 | 4 | 16 | 2 kB |
| 3 | 2 | 9 | 81 | 52 kB |
| 3 | 3 | 27 | 729 | 4.3 MB |
| 4 | 3 | 64 | 4096 | 134 MB |
| 5 | 3 | 125 | 15625 | 2.0 GB |

</div>
<div class="col">

- A task of this year's project report: the optimal measurement set for $N$ qudits of dimension $d$.
- Every optimisation step needs the eigendecomposition of the $P\times P$ Gram matrix, $P=K=D^2$: $O(P^3)$ operations.

</div>
</div>
