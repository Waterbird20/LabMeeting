---
marp: true
theme: serif
math: mathjax
---

<style scoped>
.columns .col:first-child { flex: 1.35; }
.columns { align-items: center; }
</style>

# <span class="cat method">Method</span> Measurement circuits

The paper reads all spins with one detector and puts a circuit before it for each setting.

<div class="columns">
<div class="col">

$$
\Omega_k=G_k^\dagger(\theta)\,M\,G_k(\theta)
$$

- The circuit $G_k(\theta)$ chooses the direction of setting $k$.
- The circuits use single-qubit rotations and Ising couplings between neighbours.
- An optimiser tunes $\theta$ to maximise $S(\theta)$ (Jung et al. 2025).

</div>
<div class="col">

<figure class="figure">

![h:470](media/lead-detector.png)

</figure>

</div>
</div>
