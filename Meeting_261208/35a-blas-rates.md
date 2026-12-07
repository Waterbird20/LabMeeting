---
marp: true
theme: serif
math: mathjax
---

<style scoped>
.columns { align-items: center; }
</style>

# <span class="cat method">Library</span> Measured rates

The same chip runs from 1 to 460 GFLOP/s depending on the shape of the work.

<div class="columns">
<div class="col">

<figure class="figure">

![w:560](media/s-kernel-rates.png)

</figure>

</div>
<div class="col">

- The tiling lives in the BLAS library: Apple Accelerate on the Apple M4 CPU (Mac mini), cuBLAS on the GPU. The code only calls the matrix product.
- Our task is to hand it large matrices: settings in batches, one Kronecker-product layer per matrix product.
- Rule: rewrite the work as GEMM, then Cholesky, and avoid the symmetric eigensolver.

</div>
</div>
