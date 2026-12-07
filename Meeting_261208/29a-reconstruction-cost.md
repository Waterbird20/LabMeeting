---
marp: true
theme: serif
math: mathjax
---

<!-- _class: dense -->

<style scoped>
.columns .col:first-child { flex: 1.5; }
.columns { align-items: center; }
</style>

# <span class="cat ongoing">Ongoing</span> Reconstruction cost

The convex solver needs time $\propto P^{2.9}$ and memory $\propto P^{2}$ per solve, with $P=D^2$.

<div class="columns">
<div class="col">

<figure class="figure">

![w:640](media/g-reconstruction-cost.png)

</figure>

</div>
<div class="col">

- $D=64$: 36 s and 6.4 GB per solve.
- $D=125$: $\approx30$ min and $\approx90$ GB per solve (extrapolated).
- The paper's protocol (36 states, 100 runs, 5 shot numbers) is $18\,000$ solves: $\approx1$ year.

</div>
</div>

<div class="callout">

At $D=125$: design $\approx26$ days per optimisation run, and reconstruction with the convex solver does not fit in the 24 GB of memory.

</div>
