---
marp: true
theme: serif
math: mathjax
---

<!-- _class: dense -->

<style scoped>
table { font-size: 0.78em; margin: 0.2em auto; }
</style>

# <span class="cat method">Problem</span> Closed-form spectrum

The design objective needs only the $D^2$ numbers $c_h$ of one operator $\Omega_0$.

$$
\text{equal }\sigma_h\iff\lvert c_h\rvert\ \text{equal for all }h\neq0,\qquad -\ln\det\Pi=-\sum_{h\neq0}\ln\lvert c_h\rvert^2+\text{const},\qquad \eta=\frac{(D^2-1)^2}{\sum_h\lvert c_h\rvert^2\,\sum_h\lvert c_h\rvert^{-2}}
$$

| one design step, $d=5$, $N=3$ | independently optimised | group-covariant |
|---|---|---|
| circuits built | $K=15625$ | 1 |
| spectrum from | Cholesky of the $15625\times15625$ Gram matrix | Fourier transform of $\Omega_0$, $O(D^2\log D)$ |
| time on the M4 CPU | 122 s ($L=2$) | 0.074 s ($L=140$) |

- $c_{(a,b)}$ is a Fourier transform of the $a$-th off-diagonal of $\Omega_0$, so all $c_h$ cost $D$ FFTs of length $D$.
- $\sum_h\lvert c_h\rvert^2=D\operatorname{tr}\Omega_0^2$ is fixed by the detector. Only how it is shared among $h$ is optimised.
- Checked against a full SVD of all $K$ settings: agreement to $3.5\times10^{-13}$.

