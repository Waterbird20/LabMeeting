---
marp: true
theme: serif
math: mathjax
---

<!-- _class: dense -->

# <span class="cat results">Results</span> Reconstruction accuracy

Efficiency matters for mixed states, not for pure states.

<style scoped>
.columns { align-items: center; }
.columns .col:first-child { flex: 1.6; }
</style>

<div class="columns">
<div class="col">

<figure class="figure">

![w:700](media/s-fqst-n.png)

</figure>

</div>
<div class="col">

- Mixed states at $n=10^6$: the determinant-maximising set beats random (Haar) circuits by 15 times ($D=9$) and 1.9 times ($D=64$), with slope $-0.85$ against $-0.46$ at $D=9$.
- Pure: slope $-0.50$ for both designs, within 1.4 times of each other despite efficiencies 150 and 3000 times apart.

</div>
</div>
