# BRIEF — 261208 lab-meeting deck: "Quantum State Tomography under Coarse-Grained Measurement"

Research-update talk (date 2026-12-08 is a placeholder; the folder may be renamed). The speaker, Donghun Jung, is first author of the paper the talk builds on: Jung, Cho, Kim, Lee, *Coarse-grained quantum state tomography with optimal POVM construction*, Phys. Rev. Research **7**, 023224 (2025) (citekey `jung2025coarse`; TeX `1. raw/papers/jung2025coarse/source/main.tex`, figures `1. raw/papers/jung2025coarse/figs/fig-1..4.png`, merged paper + SI PDF `1. raw/papers/jung2025coarse/jung2025coarse.pdf`). Audience: an experimental NV-centre group; they know the Bloch sphere and pulses, not frame theory or BLAS.

## The speaker's outline (binding; their words, lightly edited)
1. **QST of a qubit, with Manim clips.** (1) Bloch sphere. (2) A measurement measures the distance between a plane and the state vector; show how to derive the normal vector of the measurement plane. (3) A measurement is irreversible: it truncates the information from three numbers to one. In this sense QST rebuilds a 3D vector from sliced images. (4) We can sense intuitively which QST is good: if the planes point in a wide range of directions, it should be good; otherwise we are over- or under-sensitive in some direction.
2. **The problem is defining uniformness.** (1) The main idea is the SVD. (2) Collect the vectors in a matrix $X$; its SVD shows how the information is spread over directions. (3) The paper uses the von Neumann entropy of the Gram matrix: it is maximal exactly when the eigenvalues are equal, and concave, which makes optimisation easy. (4) It works well for two qubits. (5) The problem appears when the system grows: every optimisation step needs an eigendecomposition, which is heavy. (6) One task of this year's project report is the optimal measurement basis for $N$ qudits of dimension $d$; the speaker estimated more than 20 days of computing (checked by the lead, see below).
3. **How the problem was resolved.**
4. **Results, with how much the computing time decreased.**

## Corrections the lead found (put the correct version on the slides; do not argue on the slide)
- **Singular values are never negative.** $X=U\Sigma V^\top$ with $\sigma_i\ge0$. The paper's text writes an eigendecomposition $X=UDU^\dagger$ of the square, non-symmetric $X$ (its eigenvalues can be complex or negative). The clean statement for the slides: the SVD of $X$, and the Gram eigenvalues are $\sigma_i^2\ge0$. The LI error is $\propto\sum_i\sigma_i^{-2}$ (paper Eq. for $\lvert\Theta_{\rm err}\rvert^2=\epsilon^\top(X^\top X)^{-1}\epsilon$).
- **Gram matrix.** The paper defines $\Pi_{ij}=\operatorname{Tr}\Omega^i\Omega^j$, i.e. $\Pi=XX^\top$ ($K\times K$); $X^\top X$ has the same nonzero eigenvalues $\sigma_i^2$. Normalised $\Pi'=\Pi/\operatorname{Tr}\Pi$ has eigenvalues $\lambda_i=\sigma_i^2/\sum_j\sigma_j^2$ that sum to 1, like a density matrix, so $S=-\sum\lambda_i\ln\lambda_i$.
- **"Concave, so easy."** $S$ is concave in $\Pi'$ (and in the spectrum) with its unique maximum at equal eigenvalues. But the optimisation runs over circuit parameters $\theta$, and $S(\theta)$ is not concave in $\theta$. Say: "concave in the spectrum, so a single target and a smooth objective"; do not claim a convex optimisation.
- **Detector model.** Use the product click model $M_{CG}=I-\Pi_0^{\otimes N}$, $\Pi_0=\operatorname{diag}(\eta_m)$ ($\eta_m$ = no-detection probability of level $m$). The arXiv e-print writes the linear $\frac1N\sum_i\ket0\bra0_i$; the speaker confirmed that version is outdated. Settings $\Omega_k=G_k^\dagger M_{CG}G_k$.
- **The ">20 days" estimate (checked).** Case $d=5$, $N=3$: $D=125$, $K=P=D^2=15625$. Dense symmetric `eigh` on the Mac M4 (numpy/Accelerate, with eigenvectors, measured 2026-12-07, `code/lm-261208-qst/bench/eigbench.{py,json}`): $n=2048$: 2.1 s, $4096$: 18.2 s, $8192$: 145 s, scaling as $n^3$; extrapolated to $n=15625$: ≈1000 s. One von Neumann step ≈ eigh (≈1000 s) + circuits (≈95 s, einsum version) + Gram product (≈19 s forward) ≈ 1100 s; 2000 steps ≈ 26 days for one seed and one depth. So "more than 20 days" holds as an estimate; on the slide say "≈ 1100 s per step, ≈ 26 days for 2000 steps (estimate from measured eigendecompositions)".

## Facts to use (all measured 2026-12-04 on the M4 CPU and a Colab A100, FP64; source: `3. wiki/code/cg-fqst-qudit/README.md` and `3. wiki/concepts/numerical-performance-cg-fqst.md`, read both in full; also `3. wiki/concepts/tomography-measurement-design.md`, `3. wiki/concepts/coarse-grained-quantum-state-tomography.md`)
- **Per-step cost ladder at $d=5$, $N=3$ (one design step, seconds):** von Neumann with eigh ≈1100 (estimate) → Rényi-2 $S_2=-\ln\operatorname{Tr}\Pi'^2=-\ln(\lVert\Pi\rVert_F^2/(\operatorname{Tr}\Pi)^2)$, GEMM only, objective 72 s exact / 4.6 s Hutchinson (32 probes); whole step 97.8 s (einsum circuits) → 31.1 s after the Kronecker-layer GEMM rewrite (circuit kernels 1–2 → 195 GFLOP/s) → A100: log det step 1.34 + 2.31 ≈ 3.7 s (×33 against the M4 log det step 29.3 + 92.5 s). For 2000 steps: ≈26 days → 54 h → 17 h (M4, Rényi-2 Hutchinson) and ≈2 h (A100, log det).
- **Why the objective changed (accuracy, not speed).** $S_2$ reached 0.9994–1.0000 of its maximum everywhere, yet the LI error rose 7.8× ($d=4,N=2$) and 11× ($d=3,N=3$): entropies are set by the large eigenvalues, the error by the smallest $\sigma$. Replaced by classical optimal design: D-optimal $-\ln\det$ then A-optimal $\operatorname{tr}(A^\top A)^{-1}$ (warm start), both from one Cholesky factor, no eigh. Closed-form bound under the CG constraint: $\sum\sigma_i^{-2}\ge(D^2-1)^2/(Ks^2)$ (Cauchy–Schwarz with $\sum\sigma_i^2=Ks^2$ fixed) gives an efficiency in $[0,1]$.
- **Efficiencies (log det → A-opt):** $d=3,N=2$: 0.983 → 0.996; $d=4,N=2$: 0.889 → 0.935; $d=3,N=3$: 0.465 → 0.548 (reduced budget). End-to-end test $d=3,N=2$: A-opt 0.995, log det 0.98, Rényi-2 0.24, Haar ($K=D^2$) 0.013. Full-rank states at $n=10^7$ shots per setting, median $1-F$: 1.4e-4 (A-opt), 4.3e-4 (Rényi-2), 7.4e-3 (Haar $D^2$). Pure states separate the designs little (positivity fixes most directions).
- **Status:** the full workstation/A100 run is not done; $d\ge3$, $N=3$ numbers and `3. wiki/code/cg-fqst-qudit/out/tentative_figs/fig1..8` are from a reduced-budget run (shape only). Say so plainly on the results slides.
- **Paper results (two qubits):** Pauli (individual readout) set entropy 2.17; optimised CG set reaches 1.54, which is the GSIC point under the CG constraint (SI); 9 class-II gate blocks reach 1.516; higher entropy gives lower mean infidelity and lower spread (paper Fig. 2). Existing renders `3. wiki/labmeeting/260701/media/cgqst_loop.png`, `cgqst_results.png` may be reused (copy into this deck's `media/` with your tag prefix).

## Ground rules
- Vault rules in `/Users/hun/Aleph/CLAUDE.md`: write only your own files (table below) under `3. wiki/`. Never touch `1. raw/`, `2. notes/`, `00-title.md`, `Makefile`, `preview.sh`, `figstyle.py`, `clipstyle.py`, `render.py`, `BRIEF.md`, or another agent's files. Do not run `make`. Do not edit `_index_wiki.md` or `log.md` (the lead does).
- Code you may run: closed-form matplotlib figures and manim clips, locally. No optimisation runs, no installs, no network. Small exact checks (a 3×3 SVD, a 4×4 Gram matrix) are expected.
- Every number on a slide comes from the sources above. Anything else: `TODO (speaker to confirm)` in your NOTES file, off the slide.

## Mechanics
- Deck folder `3. wiki/labmeeting/261208/`. One file per slide `NN-name.md`, each starting with
  ```
  ---
  marp: true
  theme: serif
  math: mathjax
  ---
  ```
  House style: read `3. wiki/labmeeting/261125/11-unstructured-search.md`, `21-qsp.md`, `41-svd.md` first. Classes: `<!-- _class: section -->` divider (`<div class="sec-num">01</div>`, `# Title`, `<div class="subtitle">…</div>`, `<!-- _paginate: false -->`), `<span class="cat intro|method|strategy|results|ongoing">` pill in the heading, `<div class="columns"><div class="col">…</div><div class="col">…</div></div>`, `<figure class="figure">` with blank lines around `![w:700](media/x.png)`, `<div class="callout">` (at most ONE per section), `<!-- _class: dense -->` / `tight` for smaller text.
- Preview only your own slides: `cd "/Users/hun/Aleph/3. wiki/labmeeting/261208" && ./preview.sh <tag> "<scratch>/<tag>" <your files in order>` with `<scratch>` = `/private/tmp/claude-501/-Users-hun-Aleph/97cc7de7-75a0-428b-92af-479b54e17c95/scratchpad`. Read every `<tag>-NN.png`; fix footer overflow (the usual failure), red MathJax errors, small figures. Iterate until clean.
- MathJax: physics and braket available; projectors as `\ket{a}\bra{a}`; `\newcommand` not `\gdef`; math not parsed inside raw HTML without blank lines; no literal `|` in math inside tables (`\lvert`, `\rvert`).
- Figures: your own script `3. wiki/code/lm-261208-qst/fig_<tag>.py`, `from figstyle import *`, `save(fig, "name")` writes `out/name.png` and copies into the deck `media/`. Run with `"/Users/hun/Aleph/3. wiki/code/env/.venv/bin/python" fig_<tag>.py`. Symbols in mathtext (`$\sigma$`), never literal Greek. One panel per PNG unless panels are compared. Where a parameter varies, show the progression (light-to-dark ladder). Prefix every media file with your tag (`<tag>-…`).
- Clips (manim community 0.21): your own `3. wiki/code/lm-261208-qst/scenes_<tag>.py`, `from clipstyle import *`; model on `3. wiki/code/jc-grover-qsp-animations/scenes_grover.py`. Everything computed at render time; a `_verify()` asserts every number shown. Preview: `cd "/Users/hun/Aleph/3. wiki/code/lm-261208-qst" && ../env-manim/.venv/bin/python render.py scenes_<tag>.py <Scene> -q l --media-dir out/manim-<tag>`; check frames (`ffmpeg -ss <t> -i <mp4> -frames:v 1 x.png`, Read them); final `-q h --poster 0.9x` (background, several minutes); copy `<clip>.mp4` and `.png` into the deck `media/`. Always your own `--media-dir`. 15–35 s, one idea, no title inside the clip, font ≥ 30, FadeIn (not Write) for text and equations, few words: show geometry or plots. 3D: use `ThreeDScene` with a fixed camera; keep it legible. Embed:
  ```
  <figure class="figure">

  <video src="media/<clip>.mp4" poster="media/<clip>.png" width="800" controls autoplay loop muted playsinline preload="none"></video>

  </figure>
  ```
  A clip that is not rendered at `-q h` and verified when you finish must not be referenced (use a static figure).

## Style (the speaker is strict)
- **Few words.** 50–90 visible words per content slide: title, one lead sentence, the equation or figure, at most 3 short bullets (complete sentences ending with a period).
- **Titles:** one word or a short noun phrase in standard terminology ("Bloch sphere", "Measurement plane", "Singular value decomposition", "Gram matrix", "Computational cost"), never a sentence.
- **No captions** under figures or videos. **No speaker notes, no HTML comments** except Marp directives. Provenance and checks go into `NOTES-<tag>.md` in the deck folder.
- **No em-dashes.** Every symbol in math mode. "as a function of", not "versus".
- **Standard terminology only** (frame, Gram matrix, singular value, A-optimal / D-optimal design, GEMM, BLAS, roofline, Hutchinson trace estimator); no file names, script names, coined project labels. Literature citations welcome.
- Explain the physical meaning of each equation.

## Notation contract (binding)
- Qubit: $\rho=\frac12(I+\vec r\cdot\vec\sigma)$, $\lvert\vec r\rvert\le1$. Binary POVM element $0\le\Omega\le I$, $\Omega=\omega_0I+\vec\omega\cdot\vec\sigma$ with $\omega_0=\frac12\operatorname{Tr}\Omega$, $\omega_j=\frac12\operatorname{Tr}(\Omega\sigma_j)$. Outcome probability $p=\operatorname{Tr}(\rho\Omega)=\omega_0+\vec\omega\cdot\vec r$: affine in $\vec r$. Normal $\hat n=\vec\omega/\lvert\vec\omega\rvert$; $p$ fixes the signed distance $\hat n\cdot\vec r=(p-\omega_0)/\lvert\vec\omega\rvert$ of $\vec r$ from the plane through the origin, i.e. it says on which parallel plane the state lies. Projective $\ket\psi\bra\psi$: $\hat n$ = Bloch vector of $\ket\psi$, $\lvert\vec\omega\rvert=\frac12$.
- CG qubit: $M_{CG}=I-\Pi_0$, $\Pi_0=\eta_0\ket0\bra0+\eta_1\ket1\bra1$, so $M_{CG}=(1-\bar\eta)I-\frac{\eta_0-\eta_1}{2}Z$ with $\bar\eta=\frac{\eta_0+\eta_1}{2}$; with a rotation $G$, $\Omega=G^\dagger M_{CG}G$ has normal $-R_G^{-1}\hat z$ and length $\lvert\vec\omega\rvert=\lvert\eta_0-\eta_1\rvert/2$: the readout contrast sets how much one setting tells, the rotation sets the direction. (Verify the sign convention numerically; state it the way you verified.)
- Settings $k=1..K$, row $k$ of $X$ = $\vec\omega^{(k)}$ (qubit: $K\times3$ after removing the known identity part; general: $K\times(D^2-1)$, written $A$ or $X$; use $X$ in sections 1–2 and say in section 3 that it is the same matrix). Linear inversion $\hat{\vec r}=X^+(\hat p-\omega_0)$; error $\hat{\vec r}-\vec r=X^+\epsilon$; for equal noise, $\mathbb E\lvert\hat{\vec r}-\vec r\rvert^2\propto\sum_i\sigma_i^{-2}$.
- Dimensions: $D=d^N$, $K=D^2$ settings (minimal set), $P=D^2$ (or $D^2-1$ traceless) unknowns.

## Sections, files and owners
| tag | files | content |
|---|---|---|
| lead | `00-title.md`, `01-outline.md`, `50-take-home.md`, `80-references.md`, `90-thanks.md` | lead |
| `q` | `10-section-qst.md` (sec-num 01, "Quantum state tomography"), `11`–`17` | **Section 1.** Bloch sphere; measurement plane and the derivation of its normal (notation contract; also the CG case, showing that contrast sets $\lvert\vec\omega\rvert$); irreversibility: one number per setting, a 3D vector from slices ($K\ge3$ planes with independent normals); good and bad sets (spread normals against clustered normals, with the error ellipsoid from $X^+$ shown as the consequence). **Two clips** wanted: (a) the Bloch vector, one measurement plane and its normal, the stack of parallel planes labelled by $p$, the state's plane highlighted; then a second and third setting, the state found at the intersection (the "rebuild from slices" idea); (b) good against bad set: the same noise on $p$ gives a small round uncertainty region for spread normals and a long thin one for clustered normals (Monte Carlo cloud of $\hat{\vec r}$ from a fixed seed, or the exact ellipsoid $X^+$). Hand over to section 2 with one sentence: "how do we measure spread?". |
| `g` | `20-section-uniform.md` (sec-num 02, "Uniformness"), `21`–`28` | **Section 2.** SVD of $X$: the image of the unit ball is an ellipsoid with semi-axes $\sigma_i$; uniform = sphere; LI error $\propto\sum\sigma_i^{-2}$ (paper's error equation, stated correctly); Gram matrix and normalised spectrum; von Neumann entropy (maximum at equal eigenvalues, concave in the spectrum; precise wording above); the CG setting in the paper: one detector, circuits $G_k(\theta)$ before it, $\Omega_k=G_k^\dagger M_{CG}G_k$ (paper Fig. 1 / `cgqst_loop.png`); two-qubit results (paper Fig. 2 / `cgqst_results.png`, entropies 2.17, 1.54, 1.516); scaling: $D=d^N$, $K=D^2$, table of $D$, $K$ for $(d,N)$ = (2,2), (3,2), (3,3), (4,3), (5,3); eigendecomposition $O(K^3)$ every step; the measured eigh times and the ≈26-day estimate (own small figure: eigh time as a function of $n$ on log axes, measured points and the $n^3$ extrapolation to 15625; data `code/lm-261208-qst/bench/eigbench.json`). **One clip** wanted if time permits: the ellipsoid $X\cdot$(unit sphere) for a qubit set as the normals spread out, the three $\sigma_i$ shown as bars converging to equal, and $S$ rising to its maximum $\ln 3$ (closed form, no optimiser). |
| `s` | `30-section-speed.md` (sec-num 03, "Computational cost"), `31`–`37`; `40-section-results.md` (sec-num 04, "Results"), `41`–`46` | **Sections 3 and 4.** Organise the fixes by layer of abstraction (the five-layer picture of the speaker's earlier deck, `3. wiki/labmeeting/261125/media/cs-layers.png`, refined to problem / algorithm / program / library / hardware; the full table is §6 of `concepts/numerical-performance-cg-fqst.md`). Slides: (31) layers overview, one own figure: the stack with one fix per layer; (32) algorithm: no eigendecomposition, Rényi-2 by Frobenius norm and Hutchinson trace estimator ($2K^2P\to2mKP$), objective 72 s → 4.6 s; (33) program: einsum conjugations → Kronecker-layer GEMM, 1–2 → 195 GFLOP/s, 3× faster with more flops (roofline idea: compare measured GFLOP/s with the BLAS ceiling 460 GFLOP/s); (34) hardware: A100 against M4, ×20–34 only for $D\ge64$, GPU slower for $D\le27$; FP64 needed; (35) problem: the proxy failed (Rényi-2 saturated, error rose 7.8×/11×) → D-optimal then A-optimal, Cholesky, efficiency bound; one slide; (36, optional) memory and checkpointing in one slide only if it fits. Section 4: (41) computing time: one own figure, seconds per step on a log axis for the ladder (eigh von Neumann estimate, Rényi-2 einsum, Rényi-2 GEMM, A100 log det) with total time for 2000 steps written as days/hours, honest about which objective each bar uses; (42) efficiency of the designs (numbers above; own bar figure or a table); (43) reconstruction: full-rank states separate designs, pure states do not (numbers above); (44) status and next steps: full run pending, reduced-budget figures (use one or two `tentative_figs` only if they read well, and say "reduced-budget run" in the lead sentence), open items (stochastic Lanczos for log det; GPU host sync). No clip needed. |

Slide budget: 6–8 content slides per section. Talk ≈ 35 min.

## Report (your final message)
Slide files in order with one line each, preview page count, figures and clips made (with `_verify()` checks), everything in `NOTES-<tag>.md` marked TODO, and anything in this BRIEF that disagrees with the sources.

---

# Revision 2 (2026-12-08): the speaker's review of the 37-page build

Page numbers refer to the 37-page PDF: p4 `11`, p5 `12`, p6 `13`, p7 `14`, p8 `15`, p9 `16`, p10 `17`, p12 `21`, p13 `22`, p14 `23`, p15 `24`, p21–28 = section 3 (`31`–`37a`).

## Global (every agent, every file you own)
- **Do not use `;` anywhere** in visible slide text, including inside math (split into two sentences, or use a comma, "and", "so", a colon). HTML entities and CSS are not affected.
- All earlier rules stay: few words, noun-phrase titles, no captions, no speaker notes, no em-dashes, math mode, standard terminology, NOTES files, preview.sh only, no `make`.
- The speaker wrote the measured Gram matrix as $\Pi=X^\dagger X$ (real $X$, so $X^\top X$). Use that everywhere: $\Pi=X^\top X$, a $P\times P$ real symmetric matrix with eigenvalues $\sigma_i^2$.

## Section 1 (`q`)
- **p5 (`12`) Measurement plane:** the idea "a measurement measures the distance between a plane and the state vector" does not come across. Make it the visual center: the plane through the origin perpendicular to $\hat n$, the state vector $\vec r$, and the perpendicular distance $\hat n\cdot\vec r$ drawn as a highlighted segment, with $p=\omega_0+\lvert\vec\omega\rvert\,(\hat n\cdot\vec r)$. A short clip is welcome (rotate the plane or move $\vec r$ and show $p$ follow the distance).
- **p8 (`15`) Linear inversion clip:** the clip explains QST well conceptually but is not connected to the equations beside it. Update the clip so the same objects carry the same symbols as the slide: each normal is labelled as a row $\vec\omega^{(k)}$ of $X$, each $p_k$ appears as an entry of the vector $\hat p-\omega_0\mathbf 1$, the matrix $X$ is assembled from the rows on screen, and the end shows $\hat{\vec r}=X^{+}(\hat p-\omega_0\mathbf 1)$ landing on the state.
- **p9 (`16`) Measurement sets:** the purpose is "how the reconstructed vector spreads under statistical noise". Rebuild: first an ideal measurement (exact $p_k$) giving exactly the target state, then statistical (shot) noise added, the estimates appearing as a cloud of points around it. Target state: NOT the fully mixed state, e.g. a mixed state with $\vec r$ of length about 0.6–0.8 in a generic direction.
- **p10 (`17`) Error ellipsoid:** this is the key problem recognition of our QST. Make it an animation. Suggested picture (agent's choice): each noisy outcome turns a plane into a slab of thickness $\propto\delta p/\lvert\vec\omega\rvert$, and the state can lie anywhere in the intersection of the slabs. Spread normals give a small, round intersection. Crowded normals give a long, thin one, so the estimate is over-sensitive along some directions and under-sensitive along others. End on the error ellipsoid $\operatorname{Cov}=\delta p^2(X^\top X)^{-1}$ and "How do we measure spread?".
- Two new or reworked clips plus at most two more (4 clips total in the section). Every clip: `_verify()`, `-q h` with poster, frames read.

## Section 2 (`g`)
- **p12–13 (`21`, `22`): full rework that explains the SVD.** The speaker did not see where $\alpha$ came from: drop the parametrised three-normal family from these two slides. Explain the SVD from the ground up for this audience: $X=U\Sigma V^\top$ as rotate ($V^\top$), stretch ($\Sigma$, semi-axes $\sigma_i\ge0$), rotate ($U$); a small displacement of the state along $\vec v_i$ changes the outcomes by $\sigma_i$ along $\vec u_i$; the inverse maps a noise sphere of radius $\delta p$ to the error ellipsoid with semi-axes $\delta p/\sigma_i$; so $\mathbb E\lvert\hat{\vec r}-\vec r\rvert^2=\delta p^2\sum_i\sigma_i^{-2}$; the contrast fixes $\sum_i\sigma_i^2$, so the error is smallest when all $\sigma_i$ are equal. A clip of the SVD acting on the unit sphere (rotate, stretch, rotate) is welcome, using one concrete $3\times3$ $X$ (e.g. the crowded set of section 1) and then the spread set.
- **p14 (`23`) Gram matrix:** this is the methodology slide: having found on p13 that all $\sigma_i$ should be equal, the paper builds the Gram matrix $\Pi=X^\dagger X$ (real symmetric, $P\times P$), so `eigh` (the symmetric eigensolver) applies and gives $\sigma_i^2$ directly. The normalised spectrum $\lambda_i=\sigma_i^2/\sum_j\sigma_j^2$ is a probability vector, and the von Neumann entropy of it is concave and saturates (reaches its maximum $\ln P$) exactly when all $\lambda_i$ are equal. State it in that order (why Gram, why eigh, why entropy). Do not write the component form $\operatorname{Tr}\Omega_k\Omega_l$. Adjust `24` so it does not repeat `23`.
- Fix `;` in all your files.

## Section 3 (`s`): full rework of p21–28, ordered by layer
- Follow `3. wiki/concepts/numerical-performance-cg-fqst.md` closely, especially §6 (the layer table), §7 (group-covariant design) and §§2–4. **Seven layers**: problem, algorithm, program, library, OS/system, ISA/data type, microarchitecture/hardware (operations/workflow fits as one line under OS/system or on the status slide).
- **Redraw the layer diagram** (one own figure): seven stacked layers, each with a simple icon-like drawing made in matplotlib (e.g. a target or equation for problem, a flow arrow for algorithm, a code bracket for program, a matrix grid for library, a process/memory box for OS, a bit pattern "FP64" for data type, a chip for hardware), and one fix per layer.
- **Order every following slide by layer, top to bottom.** One or two slides per layer, no more.
- **Remove Rényi entropy and A-optimal design** from all slides (the step-time figure too; keep log det = D-optimal). Do not present the Rényi-2 proxy-failure result.
- **Explain the terms**: BLAS (the standard library interface for vector and matrix operations, levels 1–3, GEMM = general matrix–matrix multiply, why level 3 runs near the chip's peak), Cholesky factorisation ($A=LL^\top$ for a symmetric positive definite matrix, half the cost of LU, gives $\ln\det A=2\sum\ln L_{ii}$), Kronecker-layer GEMM (a layer of single-qudit gates $u_1\otimes\cdots\otimes u_N$ applied as one $D\times D$ matrix product instead of $N$ small contractions).
- **Narrative (the speaker's emphasis):** the most important part was understanding the upper bound of what is optimised and its structure. Efficiency (against the closed-form bound) and $\sigma_{\min}/\sigma_{\max}$ are the key metrics. Above all, bringing in the group-theory idea (Weyl–Heisenberg covariance, diagonal frame operator) was the most important step. Make the problem layer carry this: bound and metrics, then the covariant design with its closed-form spectrum, and say plainly that it gave the largest gain.
- Section 4 slides stay, but remove Rényi/A-optimal mentions from them and make them consistent with the new order.
- Fix `;` in all your files.

---

# Revision 4 (2026-12-08): reconstruction in sections 2 and 3, standard terminology everywhere

Paths: deck `3. wiki/labmeeting/261208/`, code `3. wiki/code/lm-261208-qst/` (renamed from 261209). All earlier rules hold (no `;`, no Rényi or A-optimal, few words, noun-phrase titles, no captions, math mode, NOTES files, preview.sh only, no make, own files and own media prefix only, figures by your script with asserts).

## Standard terminology (the speaker: remove every piece of our internal slang, on slides AND inside figures and clips)
Replace code names, function names and coined labels by textbook terms. Glossary (apply it, and use the same spirit for anything not listed):

| internal / code term | write instead |
|---|---|
| `eigh`, "batched small eigh" | symmetric eigendecomposition (eigensolver) |
| `einsum`, "einsum conjugation" | qudit-by-qudit tensor contraction |
| "Kronecker-layer GEMM" | Kronecker-product layer applied as one matrix product (GEMM) |
| "log det", "D-optimal" | determinant objective $-\ln\det X^\top X$, determinant-maximising set |
| "covariant design", "covariant set", "covariant scans" | group-covariant measurement (Weyl–Heisenberg covariant) |
| "independent settings" | independently optimised settings |
| "depth rule" | parameter counting (required depth $L^*$) |
| "efficiency" alone | efficiency relative to the tight-frame bound (define once, then "efficiency" is fine) |
| "random set", "Haar set", "haar1" | random (Haar) circuits |
| "product MUB", "product-mub" | product states of mutually unbiased bases |
| "frame operator" | Gram matrix $\Pi=X^\dagger X$ |
| "tight frame" | equal singular values |
| "Haar–HS", "full rank" class name | random mixed states (Hilbert–Schmidt measure) |
| "CG" as an abbreviation | coarse-grained (spelled out), or "single-detector" |
| "FQST", "PLI", "LI" as labels | full state tomography, projected linear inversion, linear inversion |
| "Gram product" | Gram matrix product $X^\top X$ |
| "M4" alone | Apple M4 CPU (Mac mini) |
| "A100" alone | NVIDIA A100 GPU (first mention), then GPU |
| "thin jobs", "chunks", "gates", "workflow", "driver" | parallel processes with few threads, batches, checks between stages, pipeline |
| script / file / clip names, "vault", "wiki", "main run", "reduced-budget run", "Colab session" | (remove) "full simulation", "small-scale test" |

## Section 2 (`g`): how QST is actually done, and its time cost
- Add, after the Gram/entropy slides and before the scaling/cost slides (renumber within 20–29 as needed), one slide **"State reconstruction"**: the paper's QST itself. Measured frequencies $\hat p_k$ → linear equations $X\vec\theta=\hat p$ → maximum-likelihood estimation that enforces a physical density matrix (Hermitian, positive, unit trace), as in the paper (source: `1. raw/papers/jung2025coarse/source/main.tex` around the linear equation and "Maximum Likelihood Estimation"). Note honestly that the paper's code solves it as a constrained least-squares problem with a convex solver (cvxpy). Fidelity $F$ as the figure of merit, test states as in the paper (36 product Pauli eigenstates, 100 Monte Carlo runs each, Poisson shot noise).
- Add one slide **"Reconstruction cost"** next to the eigendecomposition-cost slide, in the same style: measured convex-solver times and memory as a function of $D$ (`3. wiki/code/cg-fqst-qudit/README.md`, "cvxpy FQST timing" table: first solve / re-solve, peak memory, e.g. $D=27$: 0.5 s, 0.37 GB, $D=64$: 67 s / 36 s, 6.4 GB, $D=125$: extrapolated ≈ 30 min and ≈ 90 GB per solve, $\propto P^{2.9}$), and what the paper's protocol (states × 100 runs × shot values) would cost at $D=125$. Own small figure (time and memory against $D$, log axes, measured points and the extrapolation). Then the cost slide's callout covers both: design ≈ 26 days per run AND reconstruction impossible in memory at $D=125$ with the convex solver.
- Apply the glossary to all your files and figures/clips (e.g. the eigendecomposition-time figure label).

## Section 3 (`s`): large systems and QST on the GPU
- Keep the seven-layer order. Add the reconstruction side to the layers where it acts (one slide each at most, or extend the existing slide of that layer):
  - Algorithm: Poisson maximum likelihood by an accelerated projected gradient method (FISTA) instead of a conic solver. The pseudo-inverse is computed once per measurement set and reused for every state and repetition. The exact linear-inversion error formula ranks designs without simulated shots.
  - Program: all Monte Carlo samples move together as one matrix product per iteration (batched), converged samples are masked out (README: per sample $D=125$: 31 s single → 5.8 s batched).
  - OS/system: estimator chosen by memory (convex solver ≤ $D=27$, maximum likelihood above).
  - Hardware: maximum likelihood on the GPU ×10–15 for $D\ge64$, about 0.3 s per sample flat up to $D=64$ because one host synchronisation per step dominates (README "GPU benchmark", Stage 3 table).
- Section 4: the reconstruction pipeline slide (`44-qst-pipeline.md`) now duplicates section 2 and 3. Move its schematic to section 3 (as "Reconstruction at scale", hardware/algorithm part) or drop it, and keep 45–48 (test protocol, accuracy, pure states, status) consistent.
- Apply the glossary to all your files and ALL your figures (layers diagram, kernel rates, step time, GPU speed-up, efficiency vs depth, parameter counting, accuracy, pipeline, Kronecker schematic).

## Section 1 (`q`)
- Apply the glossary to your slides and clips. Re-render a clip only if it shows a non-standard label.
