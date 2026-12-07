---
marp: true
theme: serif
math: mathjax
---

<!-- _class: dense -->

<style scoped>
table { font-size: 0.74em; }
</style>

# <span class="cat method">Method</span> Test protocol

Each design is tested on four state classes, with Poisson shot noise at $n=10^4$ to $10^6$ shots per setting.

| state class | rank | property |
|---|---|---|
| product states of mutually unbiased bases | 1 | separable, as in the paper |
| stabilizer states | 1 | mostly entangled |
| Haar random pure states | 1 | generic pure state |
| random mixed states (Hilbert–Schmidt measure) | $D$ | generic mixed state |

| case | estimator | states $\times$ repetitions | total shots $Kn$ |
|---|---|---|---|
| $d=3$, $N=2$ ($K=81$) | convex solver | $36\times100$ | $8.1\times10^{5\text{–}7}$ |
| $d=4$, $N=3$ ($K=4096$) | maximum likelihood | $20\times20$ | $4.1\times10^{7\text{–}9}$ |
| $d=3$, $N=4$ ($K=6561$) | maximum likelihood | $20\times10$ | $6.6\times10^{7\text{–}9}$ |

- Designs compared: the determinant-maximising set against random (Haar) circuits with the same $K$.
