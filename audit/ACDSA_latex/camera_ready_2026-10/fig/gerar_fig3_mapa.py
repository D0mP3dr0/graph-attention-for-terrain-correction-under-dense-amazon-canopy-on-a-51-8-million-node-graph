"""Fig. 3: qualitative map of the correction in a reserve window crossing dense canopy, sparse canopy and bare soil.

(a) cover class (argmax of the memberships); (b) predicted correction of the graph network, adopted recipe, mean
of 5 seeds; (c) graph minus pointwise network. The window is chosen from the classes only (300 x 300 cells,
highest Shannon entropy among eligible windows). Reads superficies/ (not distributed).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))
import estilo_acdsa as E  # noqa: E402

sys.path.insert(0, str(E.RAIZ))
import vetor_v23 as V  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import ListedColormap, BoundaryNorm, TwoSlopeNorm  # noqa: E402

E.aplicar()
SUP = E.RAIZ / "superficies"
SEEDS = [7, 31, 42, 123, 2024]
GRID, MEIO, JAN, PASSO = 3600, 1800, 300, 100
RESERVA = {"Q1": (0, MEIO, 0, MEIO), "Q2": (0, MEIO, MEIO, GRID),
           "Q3": (MEIO, GRID, 0, MEIO), "Q4": (MEIO, GRID, MEIO, GRID)}
OFF = {"Q1": (0, 0), "Q2": (0, 3600), "Q3": (3600, 0), "Q4": (3600, 3600)}
NOMES = list(V.NOMES_REGIME)
ROTULO = {"agua_regime": "Water", "solo_exposto": "Exposed soil",
          "dossel_denso": "Dense canopy", "dossel_esparso": "Sparse canopy"}
COR = {"agua_regime": E.AZUL, "solo_exposto": E.LARANJA, "dossel_denso": E.VERDE, "dossel_esparso": E.AMARELO}
GRAU_CEL = 2 / 7200
LAT_N, LON_O = -2.0, -60.0


def lados_km(lin0, col0, n):
    from pyproj import Geod
    g = Geod(ellps="WGS84")
    lat_c = LAT_N - (lin0 + n / 2) * GRAU_CEL
    lon_c = LON_O + (col0 + n / 2) * GRAU_CEL
    meio = n * GRAU_CEL / 2
    x = g.inv(lon_c - meio, lat_c, lon_c + meio, lat_c)[2] / 1000
    y = g.inv(lon_c, lat_c - meio, lon_c, lat_c + meio)[2] / 1000
    return x, y

i_d, i_e, i_s = NOMES.index("dossel_denso"), NOMES.index("dossel_esparso"), NOMES.index("solo_exposto")


def classes_reserva(q):
    _, reg, _ = V.optico_e_regime("amazonia", q, GRID * GRID)
    cl = np.argmax(reg, axis=1).astype(np.int8).reshape(GRID, GRID)
    r0, r1, c0, c1 = RESERVA[q]
    return cl, (r0, r1, c0, c1)


def escolher():
    cand = []
    for piso_solo in (0.05, 0.02):
        for q in RESERVA:
            cl, (r0, r1, c0, c1) = classes_reserva(q)
            for r in range(r0, r1 - JAN + 1, PASSO):
                for c in range(c0, c1 - JAN + 1, PASSO):
                    w = cl[r:r + JAN, c:c + JAN]
                    p = np.bincount(w.ravel(), minlength=4) / w.size
                    if p[i_d] >= 0.25 and p[i_e] >= 0.10 and p[i_s] >= piso_solo:
                        h = -sum(x * np.log(x) for x in p if x > 0)
                        cand.append((h, q, r, c, p.tolist()))
        if cand:
            return max(cand), piso_solo, len(cand)
    raise RuntimeError("nenhuma janela elegivel")


def media_delta(prefixo, q, r, c):
    acc = np.zeros((JAN, JAN), np.float64)
    fontes = []
    for s in SEEDS:
        p = SUP / f"delta_amazonia_ampliacao_{prefixo}_seed{s}.npz"
        with np.load(p) as z:
            acc += z[q].reshape(GRID, GRID)[r:r + JAN, c:c + JAN]
        fontes.append(p)
    return (acc / len(SEEDS)).astype(np.float32), fontes


(h, q, r, c, partes), piso_solo, n_cand = escolher()
cl, _ = classes_reserva(q)
w_cl = cl[r:r + JAN, c:c + JAN]
dg, fg = media_delta("b4s035", q, r, c)
dp, fp = media_delta("b4s035_mlp_semobs", q, r, c)
dif = dg - dp

X_KM, Y_KM = lados_km(r + OFF[q][0], c + OFF[q][1], JAN)
ext_km = [0, X_KM, Y_KM, 0]
fig = plt.figure(figsize=(E.COL1, 1.75))
LADO, Y0, X0, GAP = 0.27, 0.30, 0.09, 0.035
asp = E.COL1 / 1.75
axs = [fig.add_axes([X0 + k * (LADO + GAP), Y0, LADO, LADO * asp]) for k in range(3)]
cax = [fig.add_axes([X0 + k * (LADO + GAP), Y0 - 0.13, LADO, 0.035]) for k in (1, 2)]
cmap_cl = ListedColormap([COR[n] for n in NOMES])
axs[0].imshow(w_cl, cmap=cmap_cl, norm=BoundaryNorm(np.arange(-0.5, 4.5), 4), extent=ext_km, interpolation="nearest")
v_hi = float(np.percentile(dg, 99))
v_lo = float(min(np.percentile(dg, 1), 0.0))
im1 = axs[1].imshow(dg, cmap="viridis", vmin=v_lo, vmax=v_hi, extent=ext_km, interpolation="nearest")
lim = float(np.percentile(np.abs(dif), 99))
im2 = axs[2].imshow(dif, cmap="RdBu_r", norm=TwoSlopeNorm(0, -lim, lim), extent=ext_km, interpolation="nearest")
for k, a in enumerate(axs):
    a.set_xticks([]); a.set_yticks([0, 4, 8] if k == 0 else [])
    a.tick_params(length=2, pad=1)
    for s in a.spines.values():
        s.set_visible(True); s.set_linewidth(0.4)
axs[0].set_ylabel("km")
for ca, im, rot in ((cax[0], im1, r"$\hat\Delta$, graph (m)"), (cax[1], im2, "Graph $-$ pointwise (m)")):
    cb = fig.colorbar(im, cax=ca, orientation="horizontal", extend="both")
    cb.ax.tick_params(labelsize=6, length=1.5, pad=1); cb.set_label(rot, fontsize=6.5, labelpad=1)
    cb.outline.set_linewidth(0.4)
from matplotlib.patches import Patch  # noqa: E402
axs[0].legend(handles=[Patch(color=COR[n], label=ROTULO[n]) for n in NOMES if (w_cl == NOMES.index(n)).any()],
              loc="upper left", bbox_to_anchor=(-0.05, -0.13), fontsize=5.5, ncol=2, handlelength=0.8,
              borderaxespad=0, labelspacing=0.15, columnspacing=0.6, handletextpad=0.3)
E.rotular_paineis(axs, x=-0.10, y=1.03)

stats = {}
for n in NOMES:
    m = w_cl == NOMES.index(n)
    if m.any():
        stats[n] = {"frac": float(m.mean()), "delta_grafo_mediana_m": float(np.median(dg[m])),
                    "dif_grafo_menos_pontual_mediana_m": float(np.median(dif[m])),
                    "dif_abs_mediana_m": float(np.median(np.abs(dif[m])))}
numeros = {
    "janela": {"quadrante": q, "linha0_local": r, "coluna0_local": c,
               "linha0_mosaico": r + OFF[q][0], "coluna0_mosaico": c + OFF[q][1],
               "lado_celulas": JAN, "lado_km_x": round(X_KM, 3), "lado_km_y": round(Y_KM, 3)},
    "criterio": {"janela": JAN, "passo": PASSO, "pisos": {"dossel_denso": 0.25, "dossel_esparso": 0.10,
                                                         "solo_exposto": piso_solo},
                 "escolha": "maior entropia de Shannon das 4 classes", "n_elegiveis": n_cand,
                 "entropia": h, "partes_classes": dict(zip(NOMES, partes))},
    "receita": "lambda = 0.35, teto nominal (x1), media das sementes " + str(SEEDS),
    "escalas": {"delta_grafo_m": [v_lo, v_hi], "dif_lim_m": lim,
                "corte": "percentis 1 e 99 (painel b) e 99 de |dif| (painel c); valores fora saturam (extend)"},
    "notas_legenda": {"classes": "argmax das pertinencias", "media": "media de Delta-hat das 5 sementes, nao um modelo treinado",
                      "painel_c": "discordancia entre as redes, nao acerto"},
    "por_classe_na_janela": stats,
}
E.salvar(fig, "fig3", numeros, fg + fp, largura=E.COL1)
import json as _json  # noqa: E402
import proveniencia as PROV  # noqa: E402
_sc = AQUI / "fig3_numeros.json"
_d = _json.loads(_sc.read_text(encoding="utf-8"))
_d = {"_proveniencia": PROV.bloco(__file__), "_fontes": PROV.fontes(fg + fp), **_d}
_sc.write_text(_json.dumps(_d, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
print(numeros["janela"], numeros["criterio"]["partes_classes"])
for n, s in stats.items():
    print(f"  {n:15s} frac {s['frac']:.3f}  Delta-hat grafo med {s['delta_grafo_mediana_m']:.2f}  "
          f"G-P med {s['dif_grafo_menos_pontual_mediana_m']:+.3f}  |G-P| med {s['dif_abs_mediana_m']:.3f}")
