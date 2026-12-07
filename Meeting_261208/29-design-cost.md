---
marp: true
theme: serif
math: mathjax
---

<style scoped>
.columns .col:first-child { flex: 1.25; }
.columns { align-items: center; }
</style>

# <span class="cat ongoing">Ongoing</span> Design cost

Measured eigendecomposition times grow as $n^3$. At $n=P=15625$ ($d=5$, $N=3$) one takes about 1000 s.

<div class="columns">
<div class="col">

<figure class="figure">

![w:560](media/g-eigendecomposition-time.png)

</figure>

</div>
<div class="col">

- One step: eigendecomposition $\approx1000$ s, circuits $\approx95$ s, Gram matrix product $X^\top X$ $\approx19$ s.
- Dense symmetric eigensolver with eigenvectors, measured on an Apple M4 CPU (Mac mini).

- $\approx1100$ s per step, $\approx26$ days for 2000 steps (estimate).

</div>
</div>
