"""Fig. 2: the V23 system, inputs and graph, estimators and loss, and the evaluation protocol.

Every number drawn is read from the records (feature manifest, edge count, adopted run, capacity parity, fact
sheet); an anti-overlap guard aborts before saving if any text collides.
"""
import json
import sys
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Circle
import estilo_acdsa as E

E.aplicar()
M = json.loads((E.RAIZ / "manifesto_features_46.json").read_text(encoding="utf-8"))
C = json.loads((E.RAIZ / "contagem_arestas.json").read_text(encoding="utf-8"))
R = json.loads((E.RAIZ / "results" / "ofat_suavfina_b4s035.json").read_text(encoding="utf-8"))
S3 = json.loads((E.RAIZ / "auditar_paridade_capacidade.json").read_text(encoding="utf-8"))
FF = json.loads((E.RAIZ / "folha_de_fatos_acdsa.json").read_text(encoding="utf-8"))
_FV = {f["id"]: f["valor"] for f in FF["fatos"]}
_wc = _FV["wc_peso"]
_ww = _FV["fisica_pesos_ativos"]["peso_agua"]
_wb = _FV["fisica_pesos_ativos"]["peso_solo"]
_S6J = json.loads((E.RAIZ / "auditar_predicao_nula.json").read_text(encoding="utf-8"))["veredito"]["solo_exposto"]
_n_solo_nula = len(_S6J["celulas_nula"])
_n_solo = _n_solo_nula + len(_S6J["celulas_nao_nula"])

fam = M["familias"]
n_topo = fam["topo"]["n"]; n_opt = fam["optico"]["n"] + fam["s2_amplitude"]["n"]
n_sar = fam["alos_l"]["n"] + fam["palsar2"]["n"] + fam["s1_umida"]["n"] + fam["s1_seca"]["n"]
n_agua = fam["agua"]["n"]; n_reg = fam["regime"]["n"]; n_obs = M["observacao_b2"]["n"]
d_in = M["d_in_modelo"]
assert n_topo + n_opt + n_sar + n_agua + n_reg + n_obs == d_in
run = next(v for k, v in R.items() if isinstance(v, dict) and v.get("layout_reservas"))
tetos = [e["epocas_teto"] for e in run["etapas"]]; n_etapas = len(run["etapas"])
assert tetos == sorted(tetos, reverse=True), f"tetos fora da ordem de etapa: {tetos}"
buf = run["quadrantes"]["Q1"]["particao"]["buffer_celulas"]
n_res = run["reserva_uniao"]["n_total"]; n_seeds = len(R["config"]["seeds"])
lam = R["config"]["peso_suavidade"]; boost = int(R["config"]["boost_atl08"])
w_decl = R["config"]["peso_declividade"]
p_g = S3["familias"]["gatv2_2_semobs"]["params_treinaveis"]
p_m = S3["familias"]["mlp_semobs"]["params_treinaveis"]
razao = S3["leitura"]["razao_mlp_sobre_gatv2"]
n_fatos = FF["n_fatos"]
grau = C["grau_medio"]; n_ar = C["arestas_uniao"]; n_nos = C["nos_uniao"]
DH = r"$\hat{\Delta}$"

U = 12.8
H = 57.0
FS, LH = 6.5, 2.4
GAP, ARR = 2.0, 3.2
Y_BASE = 1.3
fig = plt.figure(figsize=(E.COL2, H / U))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(0, H); ax.axis("off")
AZ, LA, CZ, VM = E.AZUL, E.LARANJA, E.CINZA, E.VERMELHO

_reg_caixas = []

def caixa_topo(x, ytop, w, titulo, linhas, cor="#f4f4f2", ec="k", tfs=6.6):
    h = 4.5 + LH * len(linhas)
    y = ytop - h
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=0.8",
                                fc=cor, ec=ec, lw=0.7))
    INTERNAL_box_texts = set()
    INTERNAL_box_texts.add(ax.text(x + w / 2, ytop - 0.9, titulo, ha="center", va="top",
                      fontsize=tfs, fontweight="bold"))
    for i, ln in enumerate(linhas):
        INTERNAL_box_texts.add(ax.text(x + 1.0, ytop - 3.8 - i * LH, ln, ha="left", va="top", fontsize=FS))
    _reg_caixas.append(((x, y, w, h), INTERNAL_box_texts))
    return y

def seta(x0, y0, x1, y1, cor="k"):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=7,
                                 lw=0.8, color=cor, shrinkA=2.0, shrinkB=1.5))

Y_HDR = H - 0.7
Y_TOPO = Y_HDR - 2.2

ax.text(35, Y_HDR, "(b) Estimators and loss", fontsize=8, fontweight="bold", va="top")
b1_bot = caixa_topo(35, Y_TOPO, 31, "Graph network: GATv2 message passing", [
    f"input: {d_in} channels of the node and its neighbors",
    f"{p_g:,} trainable parameters",
], cor="#e8f0f8", ec=AZ)
b2_bot = caixa_topo(35, b1_bot - GAP, 31, "Pointwise network — structural control", [
    f"same {d_in} channels, no edges · {p_m:,} params ({razao:.2f}×)",
], cor="#fdf1e0", ec=LA, tfs=6.2)
b3_bot = caixa_topo(35, b2_bot - ARR, 31, "Loss and curriculum", [
    "anchor: " + r"$w_i\,|\hat{\Delta}_i - \Delta_i|$" + " over anchors (ATL08 ×%d)" % boost,
    "smoothness: " + r"$\lambda\cdot$" + " mean " + r"$|\hat{\Delta}_i - \hat{\Delta}_j|$" + " over edges (λ = %.2f)" % lam,
    "slope: directional term along ATL08 tracks (%.3f)" % w_decl,
    "class penalties (canopy/water/soil):",
    "  weights %g / %g / %g" % (_wc, _ww, _wb),
    "curriculum: %d stages over an expanding window" % n_etapas,
    "  epoch caps %s · %d–10 seeds · one workstation" % ("/".join(str(t) for t in tetos), n_seeds),
])
seta(50.5, b2_bot - 0.4, 50.5, b2_bot - ARR + 0.4)
b4_bot = caixa_topo(35, b3_bot - ARR, 31, "Ground = DSM − " + DH, [
    DH + " estimated at every one of the %.2f M nodes" % (n_nos / 1e6)], tfs=6.4)
seta(50.5, b3_bot - 0.4, 50.5, b3_bot - ARR + 0.4)
assert abs(b4_bot - Y_BASE) < 2.0, f"coluna (b) nao fecha na base: {b4_bot:.2f}"

ax.text(1, Y_HDR, "(a) Inputs and graph", fontsize=8, fontweight="bold", va="top")
a1_bot = caixa_topo(1, Y_TOPO, 31, f"Node = 1″ (≈30 m) cell · {d_in} input channels", [
    f"topography derived from GLO-30 ({n_topo})",
    f"optical, Sentinel-2 ({n_opt})",
    f"SAR: ALOS/PALSAR-2, Sentinel-1 ({n_sar})",
    f"water ({n_agua}) · land cover ({n_reg}) · observation ({n_obs}, held at zero)",
])
y = a1_bot - GAP
ax.text(1, y, "8-connected lattice", fontsize=6.5, fontweight="bold", va="top")
ax.text(1, y - LH, f"mean degree {grau:.3f} · {n_ar/1e6:.1f} M edges · {n_nos/1e6:.2f} M nodes",
        fontsize=FS, va="top")
ax.text(1, y - 2 * LH, "no edge across quadrants", fontsize=FS, va="top")
stats_bot = y - 3 * LH
cap_top = Y_BASE + 3.6
ax.text(1, cap_top, "sparse anchors, dense output: the estimator\nfills the cells between them",
        fontsize=FS, va="top", color=CZ, style="italic", linespacing=1.35)
dx = 4.6; lat_h = 4 * dx
x0 = 3.5
folga_lat = max(0.0, (stats_bot - 1.5) - (cap_top + 1.2) - lat_h)
y0 = (cap_top + 1.2) + folga_lat / 2
ancoras = {(1, 1): ("o", E.VERDE), (3, 2): ("o", E.VERDE),
           (2, 4): ("^", LA), (0, 3): ("^", LA)}
for i in range(5):
    for jx in range(5):
        cx, cy = x0 + jx * dx, y0 + i * dx
        for di, dj in ((0, 1), (1, 0), (1, 1), (1, -1)):
            ii, jj = i + di, jx + dj
            if 0 <= ii < 5 and 0 <= jj < 5:
                ax.plot([cx, x0 + jj * dx], [cy, y0 + ii * dx], color="#b0b0b0", lw=0.5, zorder=1)
for i in range(5):
    for jx in range(5):
        if (i, jx) in ancoras:
            continue
        ax.add_patch(Circle((x0 + jx * dx, y0 + i * dx), 0.62, fc="white", ec="k", lw=0.5, zorder=3))
for (i, jx), (m, c) in ancoras.items():
    ax.plot(x0 + jx * dx, y0 + i * dx, m, ms=7, color=c, mec="white", mew=1.1, zorder=4)
tx = x0 + 4 * dx + 2.6
ly = y0 + lat_h - 1.2
ax.plot([tx], [ly], "o", ms=7, color=E.VERDE, mec="white", mew=1.1)
ax.text(tx + 1.7, ly, "GEDI L2A\nweight 1", fontsize=FS, va="center", linespacing=1.3)
ax.plot([tx], [ly - 5.4], "^", ms=7, color=LA, mec="white", mew=1.1)
ax.text(tx + 1.7, ly - 5.4, "ATL08\nweight ×%d" % boost, fontsize=FS, va="center", linespacing=1.3)
ax.text(tx - 0.8, ly - 9.6, "target\nΔ = DSM − ground", fontsize=FS, va="top",
        color=CZ, linespacing=1.35)
seta(32.4, a1_bot + 2.6, 34.6, b1_bot + 2.6)

ax.text(69, Y_HDR, "(c) Evaluation protocol", fontsize=8, fontweight="bold", va="top")
S = 17
cx0, cy0 = 70.5, Y_TOPO - S
ax.add_patch(Rectangle((cx0, cy0), S, S, fill=False, ec="k", lw=0.7))
ax.plot([cx0 + S / 2] * 2, [cy0, cy0 + S], color="k", lw=0.5, ls=":")
ax.plot([cx0, cx0 + S], [cy0 + S / 2] * 2, color="k", lw=0.5, ls=":")
r = S / 4.0
for (qx, qy, lab) in ((cx0, cy0 + S - r, "Q1"), (cx0 + S - r, cy0 + S - r, "Q2"),
                      (cx0, cy0, "Q3"), (cx0 + S - r, cy0, "Q4")):
    ax.add_patch(Rectangle((qx, qy), r, r, fc="#f8dcd0", ec=VM, lw=0.9))
    ax.add_patch(Rectangle((qx - 0.5, qy - 0.5), r + 1, r + 1, fill=False, ec=VM, lw=0.5, ls="--"))
    ax.text(qx + r / 2, qy + r / 2, lab, ha="center", va="center", fontsize=6.5,
            color=VM, fontweight="bold")
ax.text(cx0 + S / 2, cy0 + S / 2, "train on the rest\nof each quadrant",
        ha="center", va="center", fontsize=FS, color=CZ, linespacing=1.35,
        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none"), zorder=4)
ax.text(cx0 + S + 1.6, cy0 + S - 0.5,
        "held-out reserve\nper quadrant:\n1 800 × 1 800 cells\nbuffer %d cells" % buf,
        fontsize=FS, va="top", linespacing=1.4)
c2_h = 4.5 + LH * 3
c2_top = Y_BASE + c2_h
c1_h = 4.5 + LH * 4
vao = (cy0 - c2_top - c1_h) / 2.0
c1_bot = caixa_topo(69, cy0 - vao, 30, "Skill beside physical admissibility", [
    "skill = 1 − MAE / MAE(constant) on the",
    f"  {n_res:,} reserve anchors; mean and 95% CI",
    "canopy violations per replicate at 1 m and 10 cm;",
    "  every replicate measured; counts per configuration",
])
seta(cx0 + S / 2, cy0 - 0.5, cx0 + S / 2, cy0 - vao + 0.4)
_s6 = {f["id"]: f["valor"] for f in FF["fatos"] if f["id"].startswith("s6_")}
n_agua = _s6["s6_agua"]["n_celulas_avaliadas"]
n_dd = _s6["s6_dossel_denso"]["n_celulas_avaliadas"]
assert _s6["s6_agua"]["unanime"] and _s6["s6_dossel_denso"]["unanime"], "S6: vereditos nao unanimes"
c2_bot = caixa_topo(69, c1_bot - vao, 30, "Diagnostic classes — null-predictor test", [
    "class MAE vs null predictor (" + DH + " = 0), tolerance " + r"$10^{-3}$",
    f"water: null in {n_agua}/{n_agua} · exposed soil: null in {_n_solo_nula}/{_n_solo}",
    f"dense and sparse canopy: non-null in {n_dd}/{n_dd}",
], tfs=6.4)
seta(84, c1_bot - 0.4, 84, c1_bot - vao + 0.4)
assert abs(c2_bot - Y_BASE) < 0.5, f"coluna (c) nao fecha na base: {c2_bot:.2f}"

def _guarda():
    fig.canvas.draw()
    ren = fig.canvas.get_renderer()
    inv = ax.transData.inverted()
    def bb_dado(t):
        bb = t.get_window_extent(ren)
        (xa, ya), (xb, yb) = inv.transform([(bb.x0, bb.y0), (bb.x1, bb.y1)])
        return xa, ya, xb, yb
    textos = [(t, t.get_text().replace("\n", " ")[:44], bb_dado(t)) for t in ax.texts]
    erros = []
    FOLGA = 0.25
    def cruza(a, b):
        return (a[0] + FOLGA < b[2] - FOLGA and b[0] + FOLGA < a[2] - FOLGA and
                a[1] + FOLGA < b[3] - FOLGA and b[1] + FOLGA < a[3] - FOLGA)
    for i in range(len(textos)):
        for j in range(i + 1, len(textos)):
            if cruza(textos[i][2], textos[j][2]):
                erros.append(f"texto x texto: '{textos[i][1]}' cruza '{textos[j][1]}'")
    for t, nome, bb in textos:
        if bb[0] < -0.3 or bb[2] > 100.3 or bb[1] < -0.3 or bb[3] > H + 0.3:
            erros.append(f"texto fora da figura: '{nome}' bbox={tuple(round(v,1) for v in bb)}")
        for (rx, ry, rw, rh), INTERNAL_box_texts in _reg_caixas:
            rect = (rx, ry, rx + rw, ry + rh)
            if t in INTERNAL_box_texts:
                if not (rect[0] - 0.4 <= bb[0] and bb[2] <= rect[2] + 0.4 and
                        rect[1] - 0.4 <= bb[1] and bb[3] <= rect[3] + 0.4):
                    erros.append(f"texto vaza da propria caixa: '{nome}'")
            elif cruza(bb, rect):
                erros.append(f"texto invade caixa alheia: '{nome}'")
    if erros:
        for e in erros:
            print("GUARDA FALHOU —", e)
        sys.exit(1)
    print(f"  guarda ok: {len(textos)} textos, 0 cruzamentos, 0 vazamentos")

_guarda()

numeros = {
    "canais": {"topo": n_topo, "optico": n_opt, "sar": n_sar, "agua": n_agua,
               "regime": n_reg, "observacao": n_obs, "d_in": d_in},
    "reticulado": {"grau_medio": grau, "arestas_uniao": n_ar, "nos_uniao": n_nos,
                   "descricao": C["reticulado"]},
    "paridade": {"params_gatv2": p_g, "params_mlp": p_m, "razao_mlp_gatv2": razao,
                 "fonte": "auditar_paridade_capacidade.json"},
    "protocolo": {"buffer_celulas": buf, "tetos_x1": tetos, "n_etapas": n_etapas,
                  "n_reserva_uniao": n_res, "n_seeds": n_seeds,
                  "n_fatos_folha": n_fatos},
    "perda": {"lambda_adotado": lam, "boost_atl08": boost, "declividade": w_decl,
              "penalidades_por_classe": ("ATIVAS na receita adotada: o null do config "
                                         "resolve para os alvos medidos (b2_transferencia"
                                         ".py ~3273-3282); runs gravam fisica.ativa=true, "
                                         "peso_solo 0.28, peso_agua 0.38 (ofat_suavfina_"
                                         "b4s035.json); mecanismos: dossel relu(-p) hinge, "
                                         "agua |dz| arestas, solo |p|")},
    "nota": ("schematic; "
             "columns stacked by cursor, common baseline, the anchor replaces the node, "
             "anti-overlap guard run before saving"),
}
E.salvar(fig, "fig2", numeros, [
    E.RAIZ / "manifesto_features_46.json", E.RAIZ / "contagem_arestas.json",
    E.RAIZ / "results" / "ofat_suavfina_b4s035.json",
    E.RAIZ / "auditar_paridade_capacidade.json",
    E.RAIZ / "folha_de_fatos_acdsa.json"])
