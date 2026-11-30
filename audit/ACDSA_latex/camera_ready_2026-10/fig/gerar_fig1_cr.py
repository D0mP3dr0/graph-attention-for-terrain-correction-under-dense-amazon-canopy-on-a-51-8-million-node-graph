"""Fig. 1: skill and physical admissibility along the smoothness weight, nominal cap, both families.

(a) mean skill (95% CI, 5 seeds) per lambda, adopted point ringed; (b) canopy violations per replica at 1 m and
10 cm, symlog axis. Sources: auditar_tradeoff_suavidade_x1.json and auditar_admissibilidade_exata.json; a guard
checks that both carry the same 8 configurations.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import estilo_acdsa as E  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

E.aplicar()
A = E.RAIZ / "auditar_tradeoff_suavidade_x1.json"
B = E.RAIZ / "auditar_admissibilidade_exata.json"
pts = [p for p in json.loads(A.read_text(encoding="utf-8"))["pontos"]]
if not all(p["teto"] == "x1" for p in pts):
    raise RuntimeError("point outside the x1 subset (scope)")
adm = {(c["familia"], float(c["lambda"])): c for c in json.loads(B.read_text(encoding="utf-8"))["configuracoes"]}
if {(p["familia"], float(p["lambda"])) for p in pts} != set(adm):
    raise RuntimeError("configuracoes diferentes entre as fontes")
LAMS = [0.0, 0.25, 0.35, 0.5]

fig, (a, b) = plt.subplots(1, 2, figsize=(E.COL1, 1.95), gridspec_kw=dict(wspace=0.55))
numeros = {"fontes": [A.name, B.name], "pontos": {}}
DX = {"gatv2": -0.008, "mlp": 0.008}
for fam in ("gatv2", "mlp"):
    F = E.FAM[fam]
    ps = sorted([p for p in pts if p["familia"] == fam], key=lambda p: p["lambda"])
    lam = np.array([p["lambda"] for p in ps]) + DX[fam]
    m = np.array([p["skill_media"] for p in ps])
    lo = m - np.array([p["skill_ic95"][0] for p in ps])
    hi = np.array([p["skill_ic95"][1] for p in ps]) - m
    a.errorbar(lam, m, yerr=[lo, hi], marker=F["m"], color=F["cor"], ls=F["ls"], capsize=1.5, lw=0.9, ms=3)
    v1 = np.array([adm[(fam, l)]["media_por_semente_dominio"]["1m"] for l in LAMS])
    v10 = np.array([adm[(fam, l)]["media_por_semente_dominio"]["10cm"] for l in LAMS])
    b.plot(np.array(LAMS) + DX[fam], v1, marker=F["m"], color=F["cor"], ls=F["ls"], lw=0.9, ms=3)
    b.plot(np.array(LAMS) + DX[fam], v10, marker=F["m"], color=F["cor"], ls=F["ls"], lw=0.9, ms=3, mfc="white")
    for l, p, x1, x10 in zip(LAMS, ps, v1, v10):
        numeros["pontos"][f"{fam}_{l}"] = {"skill_media": p["skill_media"], "skill_ic95": p["skill_ic95"],
                                         "viol_1m_por_semente": float(x1), "viol_10cm_por_semente": float(x10)}
ad = next(p for p in pts if p["familia"] == "gatv2" and p["lambda"] == 0.35)
a.plot(0.35 + DX["gatv2"], ad["skill_media"], "o", ms=8, mfc="none", mec=E.PRETO, mew=0.7)
a.set_xlabel("Smoothness weight $\\lambda$")
a.set_ylabel("Skill on the reserves")
b.set_xlabel("Smoothness weight $\\lambda$")
b.set_ylabel("Canopy violations per replicate")
for ax in (a, b):
    ax.set_xticks(LAMS); ax.set_xticklabels(["0", ".25", ".35", ".5"]); ax.set_xlim(-0.05, 0.56)
b.set_yscale("symlog", linthresh=1.0, linscale=0.6)
b.set_yticks([0, 1, 10, 100, 1000]); b.set_yticklabels(["0", "1", "10", "100", "1000"])
b.set_ylim(-0.15, 3000)
hf = [Line2D([], [], marker=E.FAM[f]["m"], color=E.FAM[f]["cor"], ls=E.FAM[f]["ls"], lw=0.9, ms=3,
             label={"gatv2": "Graph", "mlp": "Pointwise"}[f]) for f in ("gatv2", "mlp")]
a.legend(handles=hf, loc="lower left", fontsize=6, handlelength=1.8)
ht = [Line2D([], [], marker="o", color=E.CINZA, ls="none", ms=3, label="> 1 m"),
      Line2D([], [], marker="o", color=E.CINZA, ls="none", ms=3, mfc="white", label="> 10 cm")]
b.legend(handles=ht, loc="center right", fontsize=6, handletextpad=0.2)
E.rotular_paineis((a, b), x=-0.36)
E.salvar(fig, "fig1", numeros, [A, B], largura=E.COL1)
