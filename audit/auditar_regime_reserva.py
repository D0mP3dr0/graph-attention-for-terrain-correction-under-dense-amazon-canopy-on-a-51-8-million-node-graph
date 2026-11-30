# -*- coding: utf-8 -*-
"""S1: error by surface regime on the union of the spatial reserves, adopted recipe (b4s035), GATv2 vs MLP
paired by seed.

Reads the per-quadrant regime metrics of the training records, aggregates MAE over the union of the four
reserves (n-weighted), reports per-class MAE with 95% intervals (t, 4 d.f.) and the seed-paired contrast for the
diagnostic classes (dense and sparse canopy). Non-diagnostic classes are taken from S6 (auditar_predicao_nula)
and S2 (auditar_regime_congelado). Writes auditar_regime_reserva.json.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parent
sys.path.insert(0, str(RAIZ))
import proveniencia as PROV          # noqa: E402

FONTES = {
    "gatv2": RAIZ / "results" / "ofat_suavfina_b4s035.json",
    "mlp": RAIZ / "results" / "baseline_mlp_b4s035.json",
}
S2_JSON = RAIZ / "auditar_regime_congelado.json"
S6_JSON = RAIZ / "auditar_predicao_nula.json"
SPLIT = "reserva_final"
QUADS = ("Q1", "Q2", "Q3", "Q4")
SEEDS = (7, 31, 42, 123, 2024)
CLASSES = ("agua", "solo_exposto", "dossel_denso", "dossel_esparso")
DIAGNOSTICAS = ("dossel_denso", "dossel_esparso")
NAO_DIAGNOSTICAS = ("agua", "solo_exposto")
N_MIN = 30
LIMIAR_DEGENERADO = 0.99
LIMIAR_G2B = 1e-4
T_975_GL4 = 2.7764451051977987


def log(m=""):
    print(m, flush=True)


def ic95(vals: list[float]) -> dict:
    v = np.asarray(vals, dtype=float)
    n = len(v)
    if n != len(SEEDS):
        raise RuntimeError(f"esperava {len(SEEDS)} valores, veio {n}")
    m = float(v.mean())
    dp = float(v.std(ddof=1))
    half = T_975_GL4 * dp / math.sqrt(n)
    return {"media": m, "dp": dp, "ic95": [m - half, m + half], "n_sementes": n}


def runs_por_semente(dados: dict) -> dict[int, str]:
    out = {}
    for seed in SEEDS:
        ks = [k for k, v in dados.items()
              if isinstance(v, dict) and f"seed{seed}" in k
              and "quadrantes" in v]
        if len(ks) != 1:
            raise RuntimeError(f"esperava 1 run para seed{seed}; achei "
                               f"{len(ks)}: {ks[:6]}")
        out[seed] = ks[0]
    return out


def classes_de(dados: dict, run: str, quad: str) -> dict:
    no = dados[run]["quadrantes"][quad].get(SPLIT, {})
    ii = no.get("II_por_regime", {}).get("classes")
    if not ii:
        raise RuntimeError(f"{run}/{quad}/{SPLIT}: sem II_por_regime.classes")
    return ii


def carregar_s2() -> tuple[dict, str]:
    d = json.loads(S2_JSON.read_text(encoding="utf-8"))
    ver = d.get("veredito")
    if not isinstance(ver, dict):
        raise RuntimeError(f"{S2_JSON.name}: sem bloco 'veredito'")
    for nome in NAO_DIAGNOSTICAS:
        v = ver.get(nome)
        if not isinstance(v, dict) or not {"veredito", "tier_acionador",
                                           "por_quadrante",
                                           "unanime"} <= set(v):
            raise RuntimeError(
                f"{S2_JSON.name}: veredito[{nome!r}] fora do esquema v3 "
                f"{{veredito, tier_acionador, por_quadrante, unanime}} — "
                f"S2 de outra geracao? Reexecute o S2 antes deste script")
    crit = d.get("criterio", {}).get("SUPRIMIDO_post_hoc")
    if not crit:
        raise RuntimeError(f"{S2_JSON.name}: sem criterio.SUPRIMIDO_post_hoc "
                           f"— esquema de outra geracao")
    return ver, str(crit)


def carregar_s6() -> tuple[dict, dict]:
    d = json.loads(S6_JSON.read_text(encoding="utf-8"))
    ver = d.get("veredito")
    if not isinstance(ver, dict):
        raise RuntimeError(f"{S6_JSON.name}: sem bloco 'veredito'")
    celulas = set()
    por_classe = {}
    for nome in CLASSES:
        v = ver.get(nome)
        if not isinstance(v, dict) or not {"veredito", "celulas_nula",
                                           "celulas_nao_nula",
                                           "unanime"} <= set(v):
            raise RuntimeError(
                f"{S6_JSON.name}: veredito[{nome!r}] fora do esquema "
                f"{{veredito, celulas_nula, celulas_nao_nula, unanime}}")
        cs = set(v["celulas_nula"]) | set(v["celulas_nao_nula"])
        celulas |= cs
        por_classe[nome] = {
            "quadrantes": sorted({c.split("/")[0] for c in cs}),
            "runs": sorted({c.split("/", 1)[1] for c in cs}),
            "n_celulas_medidas": len(cs),
        }
    if not celulas:
        raise RuntimeError(f"{S6_JSON.name}: nenhuma celula medida no "
                           f"veredito — escopo vazio")
    ruins = [q for q in {c.split("/")[0] for c in celulas} if q not in QUADS]
    if ruins:
        raise RuntimeError(f"{S6_JSON.name}: quadrantes fora do vocabulario: "
                           f"{ruins}")
    escopo = {
        "por_classe": por_classe,
        "uniao_das_classes": {
            "quadrantes": sorted({c.split("/")[0] for c in celulas}),
            "runs": sorted({c.split("/", 1)[1] for c in celulas}),
            "n_celulas_medidas": len(celulas),
            "nota": ("uniao sobre as 4 classes — NAO usar como escopo de "
                     "uma classe especifica (B-c)")},
    }
    return ver, escopo


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--saida", default="auditar_regime_reserva.json")
    a = ap.parse_args()

    veredito_s2, criterio_suprimido_s2 = carregar_s2()
    veredito_s6, escopo_s6_meta = carregar_s6()
    escopo_classe = escopo_s6_meta["por_classe"]

    for nome in DIAGNOSTICAS:
        v6 = veredito_s6[nome]["veredito"]
        if v6 != "NAO_NULA":
            raise RuntimeError(
                f"G2: {nome} com veredito {v6!r} em {S6_JSON.name} — classe "
                f"reportada como diagnostica nao pode ser NULA/MISTA no "
                f"criterio fisico; veredito nao emitido")

    brutos = {fam: json.loads(p.read_text(encoding="utf-8"))
              for fam, p in FONTES.items()}
    runs = {fam: runs_por_semente(d) for fam, d in brutos.items()}

    n_ref: dict[tuple, int] = {}
    fracoes_q1 = []
    for fam, d in brutos.items():
        for seed in SEEDS:
            for quad in QUADS:
                cls = classes_de(d, runs[fam][seed], quad)
                for nome in CLASSES:
                    if nome not in cls:
                        continue
                    chave = (quad, nome)
                    n = int(cls[nome]["n"])
                    if chave in n_ref and n_ref[chave] != n:
                        raise RuntimeError(
                            f"G1: n de {chave} difere: {n_ref[chave]} vs {n} "
                            f"({fam} seed{seed}) — populacao nao casada")
                    n_ref[chave] = n
                if quad == "Q1" and "dossel_denso" in cls:
                    fracoes_q1.append(float(cls["dossel_denso"]["fracao"]))

    q1_degenerado = bool(fracoes_q1 and min(fracoes_q1) > LIMIAR_DEGENERADO)

    quads_usados = {nome: [q for q in QUADS
                           if n_ref.get((q, nome), 0) >= N_MIN]
                    for nome in CLASSES}
    excluidos_pelo_piso = {}
    for nome in CLASSES:
        exc = {}
        for q in QUADS:
            n = n_ref.get((q, nome))
            if n is None:
                exc[q] = "ausente (classe sem entrada no II_por_regime)"
            elif n < N_MIN:
                exc[q] = f"abaixo_do_piso (n={n})"
        if exc:
            excluidos_pelo_piso[nome] = exc

    uniao = {fam: {nome: [] for nome in CLASSES} for fam in FONTES}
    por_quadrante = {fam: {} for fam in FONTES}
    for fam, d in brutos.items():
        for nome in CLASSES:
            qs = quads_usados[nome]
            if not qs:
                continue
            for seed in SEEDS:
                num, den = 0.0, 0
                for quad in qs:
                    c = classes_de(d, runs[fam][seed], quad)[nome]
                    num += float(c["mae"]) * int(c["n"])
                    den += int(c["n"])
                uniao[fam][nome].append(num / den)
        for quad in QUADS:
            reg = {"degenerado": bool(quad == "Q1" and q1_degenerado)}
            for nome in CLASSES:
                if n_ref.get((quad, nome), 0) < N_MIN:
                    continue
                maes = [float(classes_de(d, runs[fam][s], quad)[nome]["mae"])
                        for s in SEEDS]
                reg[nome] = ic95(maes) | {"n_nos": n_ref[(quad, nome)]}
            por_quadrante[fam][quad] = reg

    saida_classes = {}
    for nome in CLASSES:
        bloco = {"quadrantes_na_uniao": quads_usados[nome],
                 "n_nos_uniao": int(sum(n_ref[(q, nome)]
                                        for q in quads_usados[nome]))}
        for fam in FONTES:
            vals = uniao[fam][nome]
            if not vals:
                continue
            est = ic95(vals)
            bloco[f"mae_uniao_{fam}"] = est
            bloco[f"mae_uniao_{fam}"]["por_semente"] = {
                str(s): v for s, v in zip(SEEDS, vals)}
        if uniao["gatv2"][nome] and uniao["mlp"][nome]:
            difs = [g - m for g, m in zip(uniao["gatv2"][nome],
                                          uniao["mlp"][nome])]
            bloco["contraste_pareado_gatv2_menos_mlp_m"] = ic95(difs)
        saida_classes[nome] = bloco

    for nome in DIAGNOSTICAS:
        for fam in FONTES:
            vals = uniao[fam][nome]
            if not vals:
                continue
            est = ic95(vals)
            rel = est["dp"] / abs(est["media"]) if est["media"] else 0.0
            if rel < LIMIAR_G2B:
                raise RuntimeError(
                    f"G2b: {nome}/{fam} com dp/media = {rel:.2e} < "
                    f"{LIMIAR_G2B} entre sementes no MAE da uniao — "
                    f"testemunha morta (o MAE nao responde a semente); "
                    f"veredito nao emitido")

    leitura = {"_natureza": (
        "DESCRICAO verificada a posteriori sobre 5 sementes; NAO e teste "
        "pre-registrado, NAO autoriza frase de superioridade e NAO e "
        "numero-manchete (o piso da casa para manchete e >=10 sementes). "
        "Contraste = MAE(gatv2) - MAE(mlp) na uniao, pareado por semente: "
        "positivo significa erro MAIOR do GATv2.")}
    for nome in DIAGNOSTICAS:
        c = saida_classes.get(nome, {}).get(
            "contraste_pareado_gatv2_menos_mlp_m")
        if not c:
            continue
        lo, hi = c["ic95"]
        if lo <= 0.0 <= hi:
            frase = ("contraste nao decidido: IC95 do contraste pareado "
                     "cruza zero (ver _natureza)")
        elif lo > 0.0:
            frase = ("contraste positivo com IC95 inteiro acima de zero: o "
                     "MLP tem MAE menor nesta classe nesta descricao a "
                     "posteriori (ver _natureza; nao e claim pre-registrado)")
        else:
            frase = ("contraste negativo com IC95 inteiro abaixo de zero: o "
                     "GATv2 tem MAE menor nesta classe nesta descricao a "
                     "posteriori (ver _natureza; nao e claim pre-registrado)")
        leitura[nome] = {"contraste_m": c["media"], "ic95": c["ic95"],
                         "frase": frase}

    saida = {
        "split": SPLIT, "sementes": list(SEEDS),
        "agregacao": ("MAE da uniao = media por quadrante ponderada por n "
                      "(regra de reserva_uniao.nota do artefato-fonte); IC95 "
                      f"t(4 gl)={T_975_GL4}"),
        "piso_n_min_aplicado": N_MIN,
        "quadrantes_excluidos_pelo_piso": excluidos_pelo_piso,
        "limiar_degenerado_aplicado": LIMIAR_DEGENERADO,
        "q1_degenerado": q1_degenerado,
        "nota_q1": ("Q1 entra na uniao e em por_quadrante (C3); a flag "
                    "degenerado marca fracao dossel_denso > "
                    f"{LIMIAR_DEGENERADO} na reserva — "
                    "a leitura POR QUADRANTE de Q1 descreve um recorte 99% "
                    "monoclasse"),
        "guarda_g2_criterio_fisico": {
            "regra": ("classe diagnostica tem de ser NAO_NULA em "
                      f"{S6_JSON.name}; NULA/MISTA aborta (C1)"),
            "escopo": escopo_s6_meta,
            "veredito_s6_diagnosticas": {
                nome: (f"{veredito_s6[nome]['veredito']} no escopo medido "
                       f"({'+'.join(escopo_classe[nome]['quadrantes'])}/"
                       f"{SPLIT}/{len(escopo_classe[nome]['runs'])} runs, "
                       f"{escopo_classe[nome]['n_celulas_medidas']} celulas; "
                       f"fracao da populacao da uniao coberta: "
                       + format(sum(n_ref.get((q, nome), 0)
                                    for q in escopo_classe[nome]["quadrantes"]
                                    if q in quads_usados[nome])
                                / sum(n_ref[(q, nome)]
                                      for q in quads_usados[nome]), ".4f")
                       + ")")
                for nome in DIAGNOSTICAS},
        },
        "escopo_s6": {
            "por_classe": escopo_classe,
            "uniao_das_classes": escopo_s6_meta["uniao_das_classes"],
            "nota": ("escopo DERIVADO das celulas listadas no veredito do "
                     "S6, POR CLASSE (v5/B-c); a fracao abaixo diz quanto "
                     "da populacao da uniao deste artefato o criterio "
                     "fisico do S6 cobriu de fato na propria classe"),
            "fracao_da_uniao_coberta_por_classe": {
                nome: (sum(n_ref.get((q, nome), 0)
                           for q in escopo_classe[nome]["quadrantes"]
                           if q in quads_usados[nome])
                       / sum(n_ref[(q, nome)] for q in quads_usados[nome]))
                for nome in CLASSES if quads_usados[nome]},
        },
        "classes_diagnosticas": {k: saida_classes[k] for k in DIAGNOSTICAS
                                 if k in saida_classes},
        "leitura": leitura,
        "classes_nao_diagnosticas": {
            "quais": [k for k in NAO_DIAGNOSTICAS if k in saida_classes],
            "fonte_citavel": (
                f"{S6_JSON.name} (S6, criterio fisico pre-registrado; "
                f"escopo POR CLASSE — ver escopo_s6): "
                + "; ".join(
                    f"{nome}: {veredito_s6[nome]['veredito']} no escopo "
                    f"medido ("
                    f"{'+'.join(escopo_classe[nome]['quadrantes'])}/{SPLIT}/"
                    f"{len(escopo_classe[nome]['runs'])} runs, "
                    f"{escopo_classe[nome]['n_celulas_medidas']} celulas)"
                    + ("" if veredito_s6[nome]["unanime"] else
                       f" (celulas discordantes: "
                       f"{veredito_s6[nome]['celulas_nao_nula']})")
                    for nome in NAO_DIAGNOSTICAS)),
            "por_que_s2_diagnostico": {
                "texto_literal_criterio_SUPRIMIDO_post_hoc": criterio_suprimido_s2,
                "nota": ("o S2 e diagnostico de invariancia; o rotulo "
                         "NAO-DIAGNOSTICA dele repousa no tier post-hoc e "
                         "NAO e a fonte citavel — a fonte citavel e o S6 "
                         "acima. Valores abaixo reportados so para "
                         "transparencia, NAO citaveis como erro do modelo."),
            },
            "veredito_s2": veredito_s2,
            "valores": {k: saida_classes[k] for k in NAO_DIAGNOSTICAS
                        if k in saida_classes},
        },
        "por_quadrante": por_quadrante,
    }

    PROV.gravar(RAIZ / a.saida, saida,
                fontes_lidas=list(FONTES.values()) + [S2_JSON, S6_JSON],
                script=__file__)
    for nome in DIAGNOSTICAS:
        b = saida_classes.get(nome, {})
        g, m = b.get("mae_uniao_gatv2"), b.get("mae_uniao_mlp")
        c = b.get("contraste_pareado_gatv2_menos_mlp_m")
        if g and m:
            log(f"{nome} (uniao {b['n_nos_uniao']:,} nos, quads "
                f"{b['quadrantes_na_uniao']}): gatv2 {g['media']:.3f} "
                f"[{g['ic95'][0]:.3f},{g['ic95'][1]:.3f}] | mlp "
                f"{m['media']:.3f} [{m['ic95'][0]:.3f},{m['ic95'][1]:.3f}] | "
                f"pareado {c['media']:+.3f} [{c['ic95'][0]:+.3f},"
                f"{c['ic95'][1]:+.3f}] | {leitura.get(nome, {}).get('frase')}")
    log(f"q1_degenerado={q1_degenerado}")
    log(f"gravado: {a.saida}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
