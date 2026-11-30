"""Shared style of the paper figures: vector output with embedded fonts plus 600 dpi PNG, single column
3.5 in, double 7.16 in, Okabe-Ito palette, fixed marker and line per family. salvar() writes every figure with a
figN_numeros.json sidecar listing each drawn value and the sha256 of its source records.
"""
from __future__ import annotations

import json
import hashlib
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RAIZ = Path(__file__).resolve().parents[3]
FIG = Path(__file__).resolve().parent
COL1, COL2 = 3.5, 7.16

PRETO, LARANJA, AZULCEU, VERDE, AMARELO, AZUL, VERMELHO, ROXO, CINZA = (
    "#000000", "#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2",
    "#D55E00", "#CC79A7", "#7F7F7F")

FAM = {
    "gatv2": dict(nome="Graph network (GATv2)", cor=AZUL, m="o", ls="-"),
    "mlp":   dict(nome="Pointwise network", cor=LARANJA, m="s", ls="--"),
}


def aplicar():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Nimbus Roman", "DejaVu Serif"],
        "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
        "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.direction": "out", "ytick.direction": "out",
        "axes.spines.top": False, "axes.spines.right": False,
        "lines.linewidth": 1.0, "lines.markersize": 3.5,
        "legend.frameon": False, "legend.handlelength": 2.2,
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "savefig.dpi": 600, "figure.dpi": 110,
        "axes.unicode_minus": True,
        "mathtext.fontset": "stix",
    })


def _pagina(fig, largura: float, pad: float = 0.03):
    from matplotlib.transforms import Bbox
    fig.canvas.draw()
    tb = fig.get_tightbbox(fig.canvas.get_renderer())
    if tb.width > largura + 1e-3:
        print(f"  AVISO: conteudo {tb.width:.2f} in > coluna {largura:.2f} in; recorte justo")
        return Bbox([[tb.x0 - pad, tb.y0 - pad], [tb.x1 + pad, tb.y1 + pad]])
    x0 = tb.x0 + (tb.width - largura) / 2
    return Bbox([[x0, tb.y0 - pad], [x0 + largura, tb.y1 + pad]])


def salvar(fig, nome: str, numeros: dict, fontes: list[Path], largura: float = COL2):
    FIG.mkdir(exist_ok=True)
    caixa = _pagina(fig, largura)
    for ext in ("pdf", "eps", "png"):
        fig.savefig(FIG / f"{nome}.{ext}", bbox_inches=caixa)
    w_in = float(caixa.width); h_in = float(caixa.height)
    numeros = dict(numeros)
    numeros["_pagina_in"] = {"largura": round(w_in, 3), "altura": round(h_in, 3)}
    print(f"  pagina {w_in:.2f} x {h_in:.2f} in")
    fontes_h = []
    for f in fontes:
        f = Path(f)
        fontes_h.append({"caminho": str(f.relative_to(RAIZ)) if str(f).startswith(str(RAIZ)) else str(f),
                         "sha256": hashlib.sha256(f.read_bytes()).hexdigest()[:16]})
    (FIG / f"{nome}_numeros.json").write_text(
        json.dumps({"figura": nome, "fontes": fontes_h, "numeros": numeros},
                   indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    plt.close(fig)
    print(f"  -> {nome}.pdf/.eps/.png + {nome}_numeros.json")


def rotular_paineis(axs, x=-0.14, y=1.02):
    for ax, letra in zip(axs, "abcdefgh"):
        ax.text(x, y, f"({letra})", transform=ax.transAxes, fontsize=8.5,
                fontweight="bold", va="bottom", ha="left")
