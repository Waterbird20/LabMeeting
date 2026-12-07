---
marp: true
theme: serif
math: mathjax
---

<!-- _class: dense -->

<style scoped>
.columns { align-items: center; }
.columns .col:first-child { flex: 1.05; }
table { font-size: 0.8em; margin: 0.2em auto; }
</style>

# <span class="cat results">Results</span> Parameter counting

Counting conditions against parameters gives the depth $L^*$ at which equal singular values become possible.

| $(d,N)$ | (3,2) | (4,2) | (5,2) | (3,3) | (4,3) | (3,4) | (5,3) |
|---|---|---|---|---|---|---|---|
| $L^*$ | 3 | 5.4 | 7.6 | 18 | 55 | 121 | 126 |

<div class="columns">
<div class="col">

<figure class="figure">

![w:480](media/s-depth-rule.png)

</figure>

</div>
<div class="col">

$$
L^*\approx\frac{n_{\rm orb}-1}{N(d^2-d)+N-1}
$$

- $n_{\rm orb}$: moduli $\lvert c_h\rvert=\lvert c_{-h}\rvert$ that must be equal, $\frac12(D^2-1)$ for odd $d$. Denominator: parameters per layer.
- $1-\eta$ falls roughly exponentially in $L$: 0.95 near $0.5L^*$, 0.99 near $0.8L^*$.
- A necessary condition only: no existence proof, boundary layers ignored.

</div>
</div>
