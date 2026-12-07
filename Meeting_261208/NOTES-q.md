# NOTES — section 1 "Quantum state tomography" (tag `q`)

Revision 4 (2026-12-08): folders renamed to `labmeeting/261208/` and `code/lm-261208-qst/`. Slide 13 (coarse-grained readout) was taken out by the lead and stays out. Glossary check: no internal or code term on slides 10–17 or in the four clips (clip labels are $p$, $\hat n\cdot\vec r$, $\vec\omega^{(k)}$, $X$, $\hat p-\omega_0\mathbf 1$, "shots per setting", "repetitions", "exact $p_k$", "under-/over-sensitive", $\operatorname{Cov}$), so no clip was re-rendered. The coarse-grained checks stay in `_verify()` as a record.

Revision 2 (2026-12-08), after the speaker's review of the 37-page build. Slides:
`10-section-qst.md` (divider 01), `11-bloch-sphere.md`, `12-measurement-plane.md` (clip `q-distance`), `14-irreversibility.md`, `15-linear-inversion.md` (clip `q-slices`), `16-measurement-sets.md` (title "Shot noise", clip `q-sets`), `17-error-ellipsoid.md` (clip `q-slabs`, which ends on "How do we measure spread?", also the subtitle of the section 2 divider).

Code: `3. wiki/code/lm-261208-qst/fig_q.py` (static figure), `3. wiki/code/lm-261208-qst/scenes_q.py` (four clips; `_verify()` runs when the file is executed and also checks the numbers on slides 12 and 13).

## Revision 2 changes
- No `;` in any visible slide text or math (checked with grep; only CSS keeps them).
- p5 (`12`): the static stacked-plane figure `q-plane.png` is gone (file deleted from `media/` and `out/`). New clip `q-distance`: the plane through the origin perpendicular to $\hat n$, the state $\vec r$, the perpendicular distance $\hat n\cdot\vec r$ as a highlighted yellow segment, and a live readout $\hat n\cdot\vec r$, $p$ and a bar for $p$. $\vec r$ moves through the plane ($\hat n\cdot\vec r$: $+0.40\to-0.30$, $p$: $0.70\to0.35$), then the plane tilts by $50^\circ$ away from $\vec r$ ($\hat n\cdot\vec r=-0.34$, $p=0.33$). The slide equation is $p=\omega_0+\lvert\vec\omega\rvert(\hat n\cdot\vec r)$.
- p8 (`15`): `q-slices` rebuilt so the clip carries the slide's symbols. Normals are labelled $\vec\omega^{(k)}$, each $p_k$ label flies into the vector $\hat p-\omega_0\mathbf 1=(0.20,-0.15,0.32)^\top$ and each $\vec\omega^{(k)}$ label into row $k$ of $X$, then $\hat{\vec r}=X^+(\hat p-\omega_0\mathbf 1)$ appears and a dot travels from it to the state.
- p9 (`16`): `q-sets` rebuilt. Four tetrahedral projective settings, target $\vec r=0.70\,\widehat{(-0.2,0.8,0.55)}$ (not the fully mixed state). Exact $p_k$: the four planes meet at the target. Then binomial shot noise, $n=100$ shots per setting: three single repetitions with their shifted planes, then 300 repetitions as a cloud.
- p10 (`17`): new clip `q-slabs` (2D cross-section through the Bloch ball, two settings per panel). Each noisy outcome turns a line (the plane seen edge-on) into a slab of thickness $2\delta p/\lvert\vec\omega\rvert$, the intersection is highlighted, spread normals ($90^\circ$ apart) give a small square, crowded normals ($24^\circ$ apart, $78^\circ$ and $102^\circ$) a long thin rhombus, with a legend for the under- and over-sensitive directions. Then the $1\sigma$ error ellipse $\delta p^2(X^\top X)^{-1}$ is drawn (it is inscribed in the intersection, tangent to every slab edge), followed by the covariance equation and "How do we measure spread?".
- The earlier `q-sets` comparison (tetrahedron against an equatorial set, $9\,\delta p^2$ against $37\,\delta p^2$) is superseded and its numbers are no longer on any slide.

## Provenance

| item | where | how |
| --- | --- | --- |
| `media/q-bloch.png` | slide 11 | `fig_q.py`, closed form; pure state at $\theta=50^\circ,\phi=-25^\circ$, mixed state $\lvert\vec r_0\rvert=0.680$ |
| `media/q-distance.{mp4,png}` | slide 12 | `scenes_q.py` `QDistance`, `-q h --poster 0.93`, 20.3 s, 1920×1080 |
| `media/q-slices.{mp4,png}` | slide 15 | `scenes_q.py` `QSlices`, `-q h --poster 0.93`, 24.1 s, 1920×1080 |
| `media/q-sets.{mp4,png}` | slide 16 | `scenes_q.py` `QSets`, `-q h --poster 0.93`, 19.7 s, 1920×1080, seed 42, $n=100$, 300 repetitions |
| `media/q-slabs.{mp4,png}` | slide 17 | `scenes_q.py` `QSlabs`, `-q h --poster 0.93`, 22.1 s, $\delta p=0.05$ |
| $\eta_0=0.985$, $\eta_1=0.9895$ | former slide 13 (removed by the lead, Revision 4) | `3. wiki/concepts/coarse-grained-quantum-state-tomography.md` §1 (code defaults for $\lvert0\rangle$ and $\lvert\pm1\rangle$) |
| $\lvert\vec\omega\rvert=2.25\times10^{-3}$, ratio 222 | former slide 13 (removed by the lead, Revision 4) | $\lvert\eta_0-\eta_1\rvert/2$ and $0.5/0.00225=222.2$ (asserted) |

## Checks run (`_verify()` in `scenes_q.py`, all pass)

```
verify ok: CG |w| = 2.25e-03, ratio 222.2 | distance {'d0': '+0.40', 'p0': '0.70', 'd1': '-0.30', 'p1': '0.35', 'd2': '-0.34', 'p2': '0.33'} | slices {'p': ['0.70', '0.35', '0.82'], 'e': ['0.20', '-0.15', '0.32']} | sets: MC mean [-0.143  0.565  0.393] target [-0.141  0.565  0.388], MSE MC 0.0199 exact 0.0188, outside ball 0.000 | slabs semi-axes spread [0.1 0.1], crowd [0.34  0.072]
```

- Slide 12: $p=\operatorname{Tr}(\rho\Omega)=\omega_0+\vec\omega\cdot\vec r=\omega_0+\lvert\vec\omega\rvert(\hat n\cdot\vec r)$ for 50 random $0\le\Omega\le I$ and states. A projective $\ket\psi\bra\psi$ has $\omega_0=\frac12$, $\vec\omega=$ Bloch vector$/2$.
- Slide 13, sign convention, for $(\eta_0,\eta_1)=(0.985,0.9895)$, $(0.9,0.2)$, $(0.1,0.7)$ and 20 random $G\in SU(2)$ each: $\vec\omega=\frac{\eta_1-\eta_0}{2}R_G^{-1}\hat z=\frac{\eta_1-\eta_0}{2}\,\mathrm{Bloch}(G^\dagger\ket0)$, $\omega_0=1-\bar\eta$, with $G(\vec r\cdot\vec\sigma)G^\dagger=(R_G\vec r)\cdot\vec\sigma$ checked too.
- `q-distance`: $\lvert\vec r\rvert=0.68$ along the whole path, the foot of the perpendicular lies in the plane, $p$ from the trace equals $\frac12+\frac12\hat n\cdot\vec r$ at every sampled point, the tilted normal stays a unit vector with $\hat n\cdot\vec r=\lvert\vec r\rvert\sin(\alpha+\beta)$ along the tilt, and the six end values shown ($+0.40/0.70$, $-0.30/0.35$, $-0.34/0.33$) are asserted as strings.
- `q-slices`: $\hat n_1\cdot\vec r_0=0.4$, the entries $0.20,-0.15,0.32$ and $p_k=0.70,0.35,0.82$ asserted as strings, $X^+(\hat p-\omega_0\mathbf 1)=\vec r_0$ exactly (and within 0.03 from the rounded entries), the line where planes 1 and 2 meet passes through the state.
- `q-sets`: regular tetrahedron (pairwise $-\frac13$), $\lvert\vec r\rvert=0.70$, exact $p_k$ invert to the target exactly. Shot noise: the cloud mean agrees with the target within 3.5 standard errors per axis (unbiased), the Monte Carlo mean squared error agrees with $\operatorname{tr}\,X^+\operatorname{diag}(p_k(1-p_k)/n)X^{+\top}$ within 20%, no estimate lies more than 0.6 from the target.
- `q-slabs`: every corner of the intersection lies on both slab edges ($\lvert\vec\omega^{(k)}\cdot(\vec v-\vec r)\rvert=\delta p$) and inside the drawn disk, the $1\sigma$ ellipse touches every slab edge (support function $=\delta p$, because $\omega^{(k)\top}(X^\top X)^{-1}\omega^{(k)}=1$ for square $X$), spread set round, crowded set axis ratio $>4$.
- Frames read for every clip (PNG extracted with ffmpeg) at `-q l` and the final `-q h`, plus the posters.
- Preview: `./preview.sh q <scratch>/q 10…17` gives 9 pages (title + 8), every page read.

## Modelling choices (say so if asked)
- All clips use projective settings ($\omega_0=\lvert\vec\omega\rvert=\frac12$). The coarse-grained case only rescales $\lvert\vec\omega\rvert$ (the coarse-grained slide, now removed), which makes every slab $222$ times thicker for the same $\delta p$.
- `q-sets`: exact binomial sampling of the counts, linear inversion without positivity (no estimate left the ball in this sample).
- `q-slabs` is a 2D cross-section with two settings, so the "error ellipsoid" is an ellipse. The slab picture is the $\lvert\epsilon_k\rvert\le\delta p$ box mapped back through $X^{-1}$, and the drawn ellipse is the $1\sigma$ level set of $\delta p^2(X^\top X)^{-1}$.

## TODO
- TODO (speaker to confirm): $\eta_0=0.985$, $\eta_1=0.9895$ are code defaults of the qutrit notebook. Are these current experimental values, and is $\{\lvert0\rangle,\lvert-1\rangle\}$ the qubit pair to quote?
- TODO (lead): one noise notation for the deck. Section 1 uses $\epsilon$ for the noise vector and $\delta p$ for its standard deviation.
- TODO (speaker to confirm): slide 15 writes $\hat p-\omega_0\mathbf 1$, so all settings share $\omega_0$. True for projective settings ($\frac12$) and for coarse-grained settings ($1-\bar\eta$), not for an arbitrary POVM set.

- Slide 17 no longer repeats "How do we measure spread?" as a text line: the clip ends on it (and the poster shows it), which saved the space the slide needed.
