---
marp: true
theme: serif
math: mathjax
---

<!-- _class: dense -->

# <span class="cat method">Problem</span> Symmetry of the optimum

The optimal set prefers no direction of state space and no element over another. Its symmetry tells us where to look.

$$
\Pi_{\rm opt}=\frac{Ks^2}{D^2-1}\,\mathbb 1\quad\Rightarrow\quad \{U\Omega_kU^\dagger\}\ \text{is optimal for every unitary }U
$$

$$
K=D^2,\ \ \sum_k\Omega_k\propto I\quad\Rightarrow\quad \operatorname{tr}\big(\tilde\Omega_j\tilde\Omega_k\big)=\text{const}\ \ (j\neq k),\qquad \tilde\Omega=\Omega-\tfrac{\operatorname{tr}\Omega}{D}I
$$

- Rotating all elements by the same $U$ leaves every singular value unchanged, so the optimum is degenerate: a whole orbit, not a point.
- With $D^2$ elements of equal length, equal singular values force equal pairwise overlaps. This is a generalised SIC (GSIC) measurement (Gour and Kalev 2014).
- In a GSIC every element sees the others in the same way. So we build all elements from one, with a group that moves any element to any other.
