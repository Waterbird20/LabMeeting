---
marp: true
theme: serif
math: mathjax
---

<style scoped>
.columns { align-items: center; }
.columns .col:first-child { flex: 1.15; }
</style>

# <span class="cat method">Hardware</span> GPU acceleration

A datacenter GPU in FP64 pays off only for large matrices, $D\ge64$, for design and reconstruction alike.

<div class="columns">
<div class="col">

<figure class="figure">

![w:470](media/s-gpu-speedup.png)

</figure>

</div>
<div class="col">

- NVIDIA A100 GPU against M4 CPU in FP64: GEMM 41–45 times, Cholesky 55–73 times faster.
- Maximum likelihood: about 0.3 s per sample up to $D=64$, set by one host synchronisation per step, not by flops.
- The top layer later makes the design so cheap that it needs no GPU.

</div>
</div>
