---
marp: true
theme: serif
math: mathjax
---

<!-- _class: dense -->

# <span class="cat method">OS / system</span> Scheduling and memory traffic

At the system layer the work was scheduled to minimise competition between processes and to minimise reads and writes of memory.

| goal | measure | effect |
|---|---|---|
| less competition | parallel processes with few threads each, never more threads than cores | same GEMM rate at 4 and 10 threads, so parallel processes add throughput |
| less competition | CPU and GPU parts run at the same time, each case on the hardware that suits it | no process waits for the other device |
| less memory traffic | circuits in batches, Gram matrix in blocks, gradient checkpoints | peak about 8 GB at $d=5$, $N=3$, so nothing spills to disk |
| less memory traffic | factor once and reuse, free large factors early, overwrite in place | no repeated factorisations and no extra copies |
| memory limit | estimator chosen by memory: convex solver up to $D=27$, maximum likelihood above | a convex solve at $D=125$ would need about 90 GB |
| safe long runs | atomic checkpoints with the random-number state | bit-identical resume after a forced kill |
