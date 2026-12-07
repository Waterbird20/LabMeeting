---
marp: true
theme: serif
math: mathjax
---

<!-- _class: dense -->

<style scoped>
table { font-size: 0.75em; margin: 0.1em auto; }
</style>

# <span class="cat results">Results</span> Positivity and pure states

Efficiency sets the linear-inversion error, and positivity hides it for pure states.

$$
n\,\mathbb E\lVert\hat\rho_{\rm lin}-\rho\rVert_F^2\ \propto\ \sum_i\sigma_i^{-2}\ \propto\ \frac1\eta
$$

| case | max. determinant | random (Haar) | ratio | efficiency ratio |
|---|---|---|---|---|
| $D=9$ | 185 | $2.8\times10^4$ | 151 | 152 |
| $D=64$ | $5.0\times10^3$ | $1.57\times10^7$ | 3140 | 3130 |

- A pure state sits on the boundary of the state space, where positivity fixes most directions: $1-F\propto n^{-1/2}$ for any fixed design (Mahler et al., PRL 2013).
- Open point: product states of mutually unbiased bases favour random (Haar) circuits at $D=64$ (2.3 times).
- Next lever: adaptive measurement, which this year decided pure three-qutrit states with one eighth of the $D^2$ settings.
