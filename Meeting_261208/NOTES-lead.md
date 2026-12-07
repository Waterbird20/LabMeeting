# NOTES — lead (261208)

- Date 2026-12-08 in `00-title.md` and the folder name is a placeholder: TODO (speaker to confirm the meeting date).
- References 1–5 from the vault bib files (`1. raw/papers/<key>/<key>.bib`). References 6 (Hutchinson 1989) and 7 (Leiserson et al. 2020) are cited from memory and not filed: TODO (speaker to confirm volume/pages, or file them with aleph-ref).
- ">20 days" check: `3. wiki/code/lm-261208-qst/bench/eigbench.{py,json}` (numpy `eigh` with eigenvectors on a random symmetric Gram matrix, seed 42, Mac M4, 2026-12-07): n = 2048 → 2.11 s, 4096 → 18.2 s, 8192 → 145 s; n³ extrapolation to 15625 ≈ 1000 s per eigendecomposition. The von Neumann gradient also needs the eigenvectors, so eigvalsh alone (122 s at 8192) does not suffice.
- 2026-12-08: slide 13 (coarse-grained readout) moved out (`_removed-13-coarse-grained-readout.md.txt`) on the speaker's word that the CG constraint is not central to this talk; 25 rewritten as "Measurement circuits" (no η values). Book slide 31a with the speaker's cover capture (CS:APP 3rd ed.). Date set to today, folder renamed 261209 → 261208.
- 2026-12-08: reference 7 Mahler et al. PRL 111, 183601 (2013) added from memory (not filed): TODO confirm.
- 2026-12-08: reference 8 Renes, Blume-Kohout, Scott, Caves, J. Math. Phys. 45, 2171 (2004) added from memory (not filed): TODO confirm.
