---
marp: true
theme: serif
math: mathjax
---

<!-- _class: dense -->

<style scoped>
.columns { align-items: center; }
.columns .col:first-child { flex: 0.55; }
table { font-size: 0.8em; }
</style>

# <span class="cat method">Library</span> BLAS

BLAS is the standard interface for vector and matrix operations. Its level 3, GEMM, runs near the chip's peak.

<div class="columns">
<div class="col">

| level | operation | flops | data |
|---|---|---|---|
| 1 | $y\leftarrow\alpha x+y$ | $2n$ | $n$ |
| 2 | $y\leftarrow Ax+y$ | $2n^2$ | $n^2$ |
| 3 | $C\leftarrow AB+C$ | $2n^3$ | $3n^2$ |

</div>
<div class="col">

<figure class="figure">

![w:760](media/lead-gemm-tiling.png)

</figure>

</div>
</div>

- Levels 1 and 2 use each number once, so memory sets their speed.
- GEMM cuts the matrices into $b\times b$ tiles that fit in cache. Each tile is reused $n/b$ times, so arithmetic sets its speed.
