---
marp: true
theme: serif
math: mathjax
---

<!-- _class: dense -->

<style scoped>
.columns { align-items: center; }
.columns .col:first-child { flex: 1.2; }
</style>

# <span class="cat results">Results</span> Efficiency and depth

Efficiency as a function of circuit depth for $d=4$, $N=3$ ($D=64$) and $d=3$, $N=4$ ($D=81$), determinant objective, one seed.

<div class="columns">
<div class="col">

<figure class="figure">

![w:560](media/s-eff-depth.png)

</figure>

</div>
<div class="col">

- Both need about the same depth: 0.970 at $L=32$ (group-covariant) against 0.953 at $L=31$ (independently optimised) for $D=64$.
- The group-covariant measurement reaches 0.9988–0.9990 for $D=64$ ($L\ge56$) and 0.9969 for $D=81$ ($L=128$).
- The independently optimised runs (10000 epochs on the GPU) had not converged. The group-covariant gain is compute cost, not depth.

</div>
</div>
