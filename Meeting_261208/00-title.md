---
marp: true
theme: serif
paginate: true
math: mathjax
footer: 'Donghun Jung · Lab Meeting'
---

<!-- _class: title -->
<!-- _paginate: false -->
<!-- _footer: '' -->

<div class="kicker">Paulee Group · Center for Quantum Technology, KIST</div>

# Quantum State Tomography: What Makes a Good Measurement Set

<div class="subtitle">how to find them for many qudits in minutes instead of weeks</div>

<div class="meta">
<span class="author">Donghun Jung</span>
<span class="affil">2026-12-08 · Lab Meeting</span>
</div>

<img class="logo" src="media/logo.png" alt="logo">

<style>
section { padding: 50px 54px; }
section.title h1 { font-size: 1.4em; }
section.title .subtitle { font-size: 0.8em; }
.columns { gap: 1.1rem; }
figure.figure { margin: 0.3em 0; text-align: center; }
figure.figure p { color: #6b6b6b; font-size: 0.7em; margin-top: 0.3em; }
figure.figure video { border-radius: 4px; display: block; margin: 0 auto; }
@media print { video::-webkit-media-controls { display: none !important; } }
.src { color: #6b6b6b; font-size: 0.62em; margin-top: 0.3em; }
.small { font-size: 0.86em; }
table { font-size: 0.82em; }
section.dense { font-size: 23px; }
section.tight { font-size: 21px; }
.anim { border: 2px dashed #b9b2a6; border-radius: 6px; display: flex; align-items: center; justify-content: center; text-align: center; color: #8a8378; font-size: 0.62em; padding: 0.6em; margin: 0.3em auto; background: #faf8f3; }
.anim.big { width: 520px; height: 360px; }
.anim.half { width: 470px; height: 200px; }
.anim.side { width: 340px; height: 280px; }
.anim.mid { width: 460px; height: 320px; }
</style>
