# NOTES-g — section 2 "Uniformness" (slides 20–28)

Agent `g`, 2026-12-07. Provenance, checks and open items for `20-section-uniform.md` … `28-eigendecomposition-cost.md`. Nothing here is shown on a slide.

## Slides and sources

| slide | content | sources |
|---|---|---|
| 20 | divider, sec-num 02, "Uniformness", hand-over line "How do we measure spread?" | BRIEF row `g` |
| 21 | SVD as rotate ($V^\top$), stretch ($\Sigma$, $\sigma_i\ge0$), rotate ($U$); unit sphere to ellipsoid with semi-axes $\sigma_i$; displacement $\delta$ along $\vec v_i$ moves the outcomes by $\sigma_i\delta$ along $\vec u_i$ | standard linear algebra; clip `media/g-svd-sphere.mp4` |
| 22 | $X^+=V\Sigma^{-1}U^\top$, error sphere of radius $\delta p$ to ellipsoid with semi-axes $\delta p/\sigma_i$, $\mathbb E\lvert\hat{\vec r}-\vec r\rvert^2=\delta p^2\sum\sigma_i^{-2}$, contrast fixes $\sum\sigma_i^2$, Cauchy–Schwarz bound, minimum at equal $\sigma_i$ | paper SI Eq. (S5) (stated with the SVD); `concepts/tomography-measurement-design.md` §1, §4; figure `media/g-inverse-error.png` (same two sets as the clip) |
| 23 | methodology: $\Pi=X^\dagger X=V\Sigma^2V^\top$ ($P\times P$, real symmetric) so eigh applies and returns $\sigma_i^2$; $\lambda_i$ probability vector; $S$ concave, saturates at $\ln P$ exactly at equal $\lambda_i$ | paper Eq. (4), SI (S6)–(S7); BRIEF revision 2 |
| 24 | entropy objective: optimiser maximises $S(\theta)$; rounder ellipsoid, higher $S$; concave in $\lambda$ not in $\theta$; gradient needs the full eigendecomposition | paper §III (Adam on $-S$); $\partial S/\partial\Pi'=-(\ln\Pi'+I)$ needs the eigenvectors; clip `media/g-spread-sphere.mp4` |
| 25 | CG measurement $M_{CG}=I-\Pi_0^{\otimes N}$, $\Omega_k=G_k^\dagger M_{CG}G_k$, $\eta_0=0.985$, $\eta_1=0.993$, circuits of single-qubit rotations and Ising (RZZ) couplings | published paper (PRR 7, 023224) §II Eqs. (1)–(3), §III; figure `media/g-cgqst-loop.png` (copy of `labmeeting/260701/media/cgqst_loop.png`) |
| 26 | two-qubit results, $S=0.276, 0.336, 0.396$; GSIC maximum 0.397; 94 % of $\operatorname{Tr}\Pi$ on the identity | published paper Fig. 2 and SI §S3 (0.3969); figure `media/g-cgqst-results.png` (copy of `labmeeting/260701/media/cgqst_results.png`, identical in content to `1. raw/papers/jung2025coarse/figs/fig-2.png`) |
| 27 | scaling table $D=d^N$, $K=D^2$, size of $\Pi$ in float64 ($P=K=D^2$); project-report task; $O(P^3)$ per step | arithmetic (below); `code/cg-fqst-qudit/README.md` |
| 28 | eigh times, $n^3$ extrapolation, ≈1100 s per step, ≈26 days for 2000 steps | `code/lm-261208-qst/bench/eigbench.json`; BRIEF ">20 days" paragraph; figure `media/g-eigh-time.png` |

## Figures (`3. wiki/code/lm-261208-qst/fig_g.py`, closed form, no randomness except the benchmark data file)

Run: `"/Users/hun/Aleph/3. wiki/code/env/.venv/bin/python" fig_g.py` (2026-12-07). `_verify()` runs first and asserts:
- Tripod model (three unit normals at polar angle $\alpha$, azimuths 0°, 120°, 240°, $\lvert\vec\omega\rvert=1$): numpy SVD equals the closed form $\sigma=(\sqrt{3/2}\sin\alpha,\sqrt{3/2}\sin\alpha,\sqrt3\cos\alpha)$ on 85 angles; $\sum\sigma^2=3$ for every $\alpha$; $\operatorname{Tr}(X^\top X)^{-1}=\frac{4}{3\sin^2\alpha}+\frac{1}{3\cos^2\alpha}\ge3$; eigenvalues of $XX^\top$ equal $\sigma^2$.
- At $\tan^2\alpha=2$ ($\alpha=54.7°$): error $=3$ (the bound $P^2/\sum\sigma^2=9/3$), $S=\ln3$, normals mutually orthogonal.
- Benchmark: $145.09\,{\rm s}\times(15625/8192)^3=1007$ s (shown as ≈1000 s); step $1007+95+19=1121$ s (≈1100 s); $1121\times2000/86400=25.9$ days (≈26 days).

Figures written (first build, `g-ellipsoids.png` and `g-error-spread.png` superseded and deleted 2026-12-08, see Revision 2): `g-ellipsoids.png` (three panels, $\alpha=15°, 35°, 54.7°$, light-to-dark ladder; shows $X^\top$(unit sphere), whose semi-axes are the same $\sigma_i$ as those of $X$(unit sphere), drawn in the Bloch frame together with the normals), `g-error-spread.png`, `g-eigh-time.png` (eigh with eigenvectors, first entry of each pair in the JSON; the second entry is `eigvalsh`, not used).

Other numbers:
- 94 % on the identity: $\mu_0=(\operatorname{Tr}M_{CG})^2/(D\operatorname{Tr}M_{CG}^2)=0.9386$ for $N=2$, $\eta=(0.985,0.993)$ (numpy, 2026-12-07; the identity direction of the frame operator is pinned at $n\tau^2/D$ for every set, see `concepts/coarse-grained-quantum-state-tomography.md` §3).
- GSIC entropy with the SI closed form (S13)–(S18): 0.39693 for $N=2$ (matches the SI's 0.3969).
- Table on 27: $K^2\times8$ bytes = 2.0 kB, 52 kB, 4.25 MB, 134 MB, 1.95 GB.
- $\ln16=2.7726$.

## Clip `g-spread-sphere` (`scenes_g.py`, scene `SpreadToSphere`)

Closed form, no optimiser. Normals spread from $\alpha=12°$ to $54.74°$ in 12 s; the ellipsoid $X^\top$(unit sphere) becomes the unit sphere, the bars $\sigma_1,\sigma_2,\sigma_3$ meet the dashed level 1, and $S$ rises from 0.21 to 1.10, then "$=\ln3$" fades in and the bars turn green. ≈19.5 s. `_verify()` (runs at import) asserts: SVD = closed form on 60 angles; $\sum\sigma^2=3$; entropy of the normalised Gram spectrum $XX^\top/\operatorname{Tr}$ equals the closed form; sampled $X^\top y$ ($\lvert y\rvert=1$, seed 42) stays inside the ellipsoid and reaches $\sigma_{\max}$; $S$ increases monotonically along the path; on-screen values "0.21" and "1.10" $=\ln3$ to two decimals; orthogonal normals at the end.

Rendering: `config.frame_rate = 30` is set in the scene file (the redrawn Surface and Arrow3D cost ≈1.8 s per frame at 1080p); `-q h` then writes `out/manim-g/videos/scenes_g/1080p30/`, which `render.py` does not look for (it expects `1080p60`), so the final encode was done by hand with `render.py`'s exact ffmpeg commands (libx264, crf 22, 1920 px, faststart; poster at 0.9 × 19.5 s = 17.55 s). Result: `media/g-spread-sphere.mp4` (1920×1080, 30 fps, 19.5 s) and `media/g-spread-sphere.png` (end state, $S=1.10=\ln3$). Frames read: low-quality render at 3 s and 19 s (fixed a bug where the final $S$ read-out left the fixed frame), final render at 1 s, 8 s ($S=0.59$), 19 s, and the poster in the PDF preview.

## Corrections applied on the slides (from the BRIEF; the paper text differs)

- Singular values, not eigenvalues of $X$: the paper (arXiv text and published SI Eq. S5) writes $X=UDU^\dagger$ for the non-symmetric $X$. Slides use $X=U\Sigma V^\top$, $\sigma_i\ge0$.
- The paper writes $\Pi=X^\dagger X$ but defines $\Pi_{ij}=\operatorname{Tr}\Omega^i\Omega^j$ (settings index), which is $XX^\top$. Slide 23 says $\Pi=XX^\top$ and that $X^\top X$ has the same nonzero eigenvalues.
- "Concave, so easy": slide 24 says concave in the spectrum, not concave in $\theta$, not a convex problem.
- The paper calls $\{I,\sigma_x,\sigma_y,\sigma_z\}^{\otimes2}$ orthonormal; it is orthogonal with $\operatorname{Tr}\Gamma_i\Gamma_j=4\delta_{ij}$. Not on a slide; slide 23 only says "orthonormal operator basis".

## Disagreement between the BRIEF and the published paper (decision taken)

The BRIEF asks for the two-qubit entropies **2.17 (Pauli), 1.54 (optimised CG = GSIC), 1.516 (9 class-II blocks)**. These numbers are in the **arXiv e-print** (`source/main.tex`, lines 345–385), which uses the outdated linear $M_{CG}=\frac1N\sum_i\ket0\bra0_i$. The **published** version (the merged PDF `jung2025coarse.pdf`, Phys. Rev. Research 7, 023224) uses the product model $M_{CG}=I-\Pi_0^{\otimes N}$ with $\eta_0=0.985$, $\eta_1=0.993$, and reports instead:
- Fig. 2: CG sets with $S=0.276$, $0.336$, $0.396$ (this is the figure in `cgqst_results.png`); no Pauli-set entropy is quoted;
- SI §S3: GSIC entropy under the CG constraint 0.3969, reached by the optimiser;
- Fig. 3(c): resource-efficient sets with 0–3 RZZ gates reach 0.175, 0.201, 0.333, 0.341, "maximum achievable 0.343".

Since the BRIEF mandates the product model and the reusable figure shows 0.276/0.336/0.396, slide 26 uses the published numbers (0.276, 0.336, 0.396, max 0.397) and does not show 2.17/1.54/1.516. Mixing them would put linear-model entropies next to a product-model figure.

## TODO (speaker to confirm)

- TODO: confirm slide 26 should quote the published PRR numbers (0.276 / 0.336 / 0.396, GSIC 0.397) rather than the arXiv numbers (2.17 / 1.54 / 1.516) the lead listed.
- TODO: published Fig. 3(c) says the maximum achievable entropy is 0.343, while SI §S3 gives the GSIC value 0.3969 for the same $N=2$, $\eta$. Not on a slide; which is right (a different $K$, or a typo)? (With $K=15$ instead of 16 the closed form gives 0.393, so $K$ does not explain it.)
- TODO: the project-report task on slide 27 is stated without the report's wording or the $(d,N)$ range; the README covers $d=3$–5, $N=2,3$. Confirm the phrase "optimal measurement set for $N$ qudits of dimension $d$".
- TODO: the ≈95 s (circuits) and ≈19 s (Gram product) parts of the step on slide 28 are taken from the BRIEF; I did not re-derive them from `numerical-performance-cg-fqst.md`.


## Revision 2 (2026-12-08, speaker's review)

- **21, 22 reworked.** The tripod family with the angle $\alpha$ is gone from the slides. `g-ellipsoids.png` and `g-error-spread.png` were deleted from `media/` and `out/`; their functions were removed from `fig_g.py` (the tripod closed form stays in `_verify()` as a check, and it still drives the slide-24 clip, which shows no $\alpha$).
- **New clip `g-svd-sphere`** (`scenes_g.py`, scene `SVDSphere`, 1920×1080, 30 fps, 28.2 s, poster at 14.0 s = end of the crowded part). Unit sphere with the right singular vectors $\vec v_1,\vec v_2,\vec v_3$ (red, green, violet) is mapped by `ApplyMatrix` with $V^\top$, then $\Sigma$, then $U$, the active factor highlighted in $X=U\Sigma V^\top$ and in a legend ($V^\top$: rotate, $\Sigma$: stretch, $U$: rotate). First the crowded set, then the spread set. Faint unit sphere stays as reference.
  - Crowded $X$: rows $\frac12\hat n_k$ with $\hat n_k$ at azimuth $0^\circ,100^\circ,230^\circ$ and elevation $20^\circ,0^\circ,10^\circ$ (all within $20^\circ$ of the equator): $\sigma=(0.662,0.539,0.147)$, $\sum\sigma^{-2}=52.2$.
  - Spread $X=\frac12Q$, $Q$ = rotation by $50^\circ$ about $(1,1,0.3)$: $\sigma_i=0.5$, $\sum\sigma^{-2}=12$ = the bound $P^2/\sum\sigma_i^2=9/0.75$. The singular values are degenerate, so $V$ is free: the clip reuses the crowded $V$ and sets $U=QV$.
  - Both have $\sum\sigma_i^2=\lVert X\rVert_F^2=0.75$ (rows of length $\frac12$, projective settings as in section 1).
  - `_verify_svd()` asserts: $U\Sigma V^\top=X$, $U,V$ proper rotations, $\sigma\ge0$ and equal to numpy SVD, $\sum\sigma^2=0.75$, $X\vec v_i=\sigma_i\vec u_i$, eigh of $X^\top X$ gives $\sigma^2$, elevations $\le20^\circ$, on-screen strings "0.66, 0.54, 0.15" and "0.50, 0.50, 0.50", sums 52 and 12.
  - These 3×3 sets are not section 1's 4-setting sets (tetrahedron, equatorial): the SVD rotate–stretch–rotate picture needs a square $X$. Same idea (crowded near the equator against spread).
  - Frames read (final render): 1.5, 5, 9 ($\Sigma$ step, flat ellipsoid), 14 (poster state), 20, 27 s (spread sphere of radius 0.5).
- **New figure `g-inverse-error.png`** (`fig_g.py`): $\sigma_i^{-2}$ for the same two sets. `_verify()` adds: $\sum\sigma^{-2}=\operatorname{Tr}(X^\top X)^{-1}$, the bound 12, and a Monte Carlo check of $\mathbb E\lvert X^{-1}\epsilon\rvert^2/\delta p^2=52.2$ within 2 % (200 000 samples, seed 42).
- **23** is the methodology slide in the order why Gram ($\Pi=X^\dagger X$, $P\times P$ real symmetric, eigenvalues $\sigma_i^2$), why eigh, why entropy. The component form $\operatorname{Tr}\Omega_k\Omega_l$ is no longer written. Note: the paper defines $\Pi_{ij}=\operatorname{Tr}\Omega^i\Omega^j$ ($K\times K$) and writes $\Pi=X^\dagger X$ ($P\times P$). For $K=P$ both have the same eigenvalues, so the entropy is the same, and the slides now follow the speaker's $X^\dagger X$.
- **24** now carries the objective (what is maximised, non-convex in $\theta$, gradient needs eigenvectors) and no longer repeats the definition of $S$. Title "Entropy objective".
- **25** third bullet replaced (was the optimiser, now on 24): circuits of single-qubit rotations and Ising couplings between neighbours (published paper §V, RZZ brick-wall).
- **27, 28**: $K\times K$ replaced by $P\times P$ ($P=K=D^2$), $n=K$ by $n=P$.
- **No `;`** in any visible text of 20–28 (checked with grep, only CSS keeps them).
- Preview: 10 pages (title + 20–28), every page read, no overflow, no MathJax errors.

## Revision 4 (2026-12-08): reconstruction slides, standard terminology

Folders renamed to `labmeeting/261208/` and `code/lm-261208-qst/`. Files renumbered: `26-two-qubit-results` → `27-two-qubit-results`, `27-scaling` → `28-scaling`, `28-eigendecomposition-cost` → `29-design-cost` (title "Design cost"), new `26-state-reconstruction.md` and `29a-reconstruction-cost.md`. `25-cg-measurement.md` ("Measurement circuits") is the lead's and is untouched.

- **26 State reconstruction.** $\hat p-\omega_0\mathbf 1=X\vec r$ (the paper's $X\Theta=\hat P$, written in this deck's notation; $\vec\theta$ avoided because $\theta$ is the circuit parameter). The paper (arXiv main.tex around Eq. `theory_linear_equation`, and the published §III) states maximum-likelihood estimation under the density-matrix constraints. The code that produced the paper's numbers solves constrained least squares $\min\sum_k(\operatorname{Tr}\Omega_k\rho-\hat p_k)^2$, $\rho\succeq0$, $\operatorname{Tr}\rho=1$ with CVXPY (`concepts/coarse-grained-quantum-state-tomography.md` §5: `QST_Simulation`, method named `MLE`; `code/cg-fqst-qudit/README.md`, `cvx_qst.py` = vectorised `~/FQST` `MLE_QST`, $w=1$). Fidelity as in the paper, $F=\operatorname{Tr}\sqrt{\sqrt\rho\hat\rho\sqrt\rho}$ (root fidelity), figure of merit $1-F$. Test: 36 two-qubit products of Pauli eigenstates, 100 Monte Carlo runs each, Poisson noise (arXiv text). The published version additionally uses 20 sets per entropy value, depolarising gate errors (0.005 per Pauli channel) and error mitigation; not on the slide.
- **29a Reconstruction cost.** Figure `g-reconstruction-cost.png` (`fig_g.py` `fig_cvx`): SCS, least-squares columns of the README "cvxpy FQST timing" table (Apple M4 CPU, 2026-12-04): $D=9, 16, 25, 27, 64$; first solve / re-solve / peak memory. The $D=3$–5 ($N=1$) rows are upper bounds ("≤") and are not plotted. Extrapolation: re-solve $\propto P^{a}$ with $a=\ln(36/0.24)/\ln(4096/729)=2.90$ from the two $N=3$ points, giving 1749 s ≈ 30 min at $P=15625$; memory $\propto P^2$ from $D=64$: 93 GB ≈ 90 GB. Both match the README. Laptop memory 24 GB (README "M4 (CPU, 24 GB)"). Protocol: $36\times100\times5=18\,000$ solves (5 shot numbers in paper Fig. 2: $10^6,2\times10^6,4\times10^6,7\times10^6,10^7$), $\times1749$ s $=364$ days ≈ 1 year. `_verify_cvx()` asserts $a$, the 30 min / 90 GB values, 90 GB > 24 GB, 18 000 solves, 340–400 days.
- **Callout** moved from 29 to 29a and now covers both costs (one callout in the section).
- **Glossary applied.** "eigh" removed (23: "eigensolver" on the arrow, "Symmetric eigendecomposition" bullet). "Gram product" → "Gram matrix product $X^\top X$". "Mac M4" → "Apple M4 CPU (laptop)". "GSIC set" → "generalised SIC set". `g-eigh-time.png` renamed `g-eigendecomposition-time.png` (old file deleted). Clips: no non-standard label (checked: `g-svd-sphere` shows $X=U\Sigma V^\top$, rotate/stretch, "crowded normals", "spread normals", $\sigma_i$; `g-spread-sphere` shows $S$, $\sigma_i$, $\ln3$), so no re-render.
- **Paper Fig. 2 cropped** to panels b and c (`fig_g.py` `crop_results`, from `labmeeting/260701/media/cgqst_results.png`): panel a carried "CG-POVM", "MLE", "$M_{CG}$".
- Preview: 12 pages (title, 20–29a incl. the lead's 25), every page read, no overflow, no MathJax errors, no `;`.
- TODO (lead): `media/g-cgqst-loop.png` (the paper's Fig. 1 render, used on the lead's slide 25) still shows "CG-POVM" and "arg min{S(θ)}" (the paper's own labels, and the sign is reversed: the paper maximises $S$). Crop to panel a, or keep as a quoted paper figure?
- TODO (speaker): the glossary says "Apple M4 CPU (laptop)". If the machine is a Mac mini, change "laptop" on 29 and 29a and in the figure ("laptop memory 24 GB").
