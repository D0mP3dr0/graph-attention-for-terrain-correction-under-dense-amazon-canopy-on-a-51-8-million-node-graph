# -*- coding: utf-8 -*-
"""S8: architecture, training schedule, interval method and statistical test of the adopted recipe (b4s035).

Instantiates the GATv2 and MLP classes of b1_kriging_indutivo, reads optimiser, scheduler and constants from the
source of b2_transferencia.py, the fan-out and batch size from the two logs, the per-stage schedule from the run
records, reproduces the 95% intervals of S5 and the p-value of the E5 guard. Writes auditar_hiperparametros_s8.json.
"""
from __future__ import annotations

import argparse
import ast
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
from scipy import stats

RAIZ = Path(__file__).resolve().parent
sys.path.insert(0, str(RAIZ))
import proveniencia as PROV          # noqa: E402

B1 = RAIZ / "b1_kriging_indutivo.py"
B2 = RAIZ / "b2_transferencia.py"
S1_PY = RAIZ / "auditar_regime_reserva.py"
S5_JSON = RAIZ / "auditar_tradeoff_suavidade_x1.json"
E5_JSON = RAIZ / "auditar_e2_e5.json"
S3_JSON = RAIZ / "auditar_paridade_capacidade.json"
FAMILIAS = {
    "gatv2": {"log": RAIZ / "logs" / "ponto_s035.log",
              "json": RAIZ / "results" / "ofat_suavfina_b4s035.json",
              "braco": "gatv2_2_semobs"},
    "mlp":   {"log": RAIZ / "logs" / "baseline_mlp.log",
              "json": RAIZ / "results" / "baseline_mlp_b4s035.json",
              "braco": "mlp_semobs"},
}
D_IN = 46
TAG = "b4s035"
QUADS = ("Q1", "Q2", "Q3", "Q4")


def log(m=""):
    print(m, flush=True)


def _achar(o, braco: str, trilha: str = ""):
    if isinstance(o, dict):
        for k, v in o.items():
            t = f"{trilha}/{k}"
            if k == "parametros_treinaveis" and braco in trilha and isinstance(v, (int, float)):
                yield t, v
            else:
                yield from _achar(v, braco, t)
    elif isinstance(o, list):
        for i, v in enumerate(o):
            yield from _achar(v, braco, f"{trilha}[{i}]")


def arquitetura() -> dict:
    import torch
    from torch_geometric.nn import GATv2Conv
    import b1_kriging_indutivo as b1
    g = b1.GATv2(D_IN, 2)
    m = b1.MLP(D_IN)
    convs = [c for c in g.modules() if isinstance(c, GATv2Conv)]
    heads = {c.heads for c in convs}
    por_cabeca = {c.out_channels for c in convs}
    if len(heads) != 1 or len(por_cabeca) != 1:
        raise RuntimeError("GATv2: camadas com cabecas/canais diferentes")
    drops = {d.p for d in g.modules() if isinstance(d, torch.nn.Dropout)}
    lin_mlp = [l for l in m.modules() if isinstance(l, torch.nn.Linear)]
    drops_mlp = {d.p for d in m.modules() if isinstance(d, torch.nn.Dropout)}
    n_par = lambda mod: sum(p.numel() for p in mod.parameters() if p.requires_grad)  # noqa: E731
    return {"gatv2": {"camadas_gatv2conv": len(convs), "cabecas": heads.pop(),
                      "canais_por_cabeca": por_cabeca.pop(),
                      "largura_oculta": b1.HIDDEN, "dropout": drops.pop() if len(drops) == 1 else sorted(drops),
                      "cabeca_saida": "Linear(largura_oculta, 1)",
                      "parametros_treinaveis": n_par(g)},
            "mlp": {"blocos_lineares_ocultos": len(lin_mlp) - 1, "largura_oculta": b1.HIDDEN,
                    "ativacao": "ReLU", "dropout": drops_mlp.pop() if len(drops_mlp) == 1 else sorted(drops_mlp),
                    "parametros_treinaveis": n_par(m)}}


def constantes_b2() -> dict:
    src = B2.read_text(encoding="utf-8", errors="replace")
    def const(nome):
        m = re.search(rf"^{nome}\s*=\s*([^\s#]+)", src, re.M)
        if not m:
            raise RuntimeError(f"G5: constante {nome} nao encontrada em b2_transferencia.py")
        return ast.literal_eval(m.group(1))
    out = {"lote": const("BATCH_V23"), "weight_decay_matrizes": const("DECAIMENTO"),
           "lr_min": const("LR_MIN"), "viz_exata_default": const("VIZ_EXATA")}
    if not re.search(r"torch\.optim\.AdamW\(", src):
        raise RuntimeError("G5: AdamW nao encontrado")
    if not re.search(r"CosineAnnealingLR\(", src):
        raise RuntimeError("G5: CosineAnnealingLR nao encontrado")
    out["otimizador"] = "AdamW"
    out["agendador"] = "CosineAnnealingLR (por etapa, eta_min = lr_min)"
    if not re.search(r'"weight_decay":\s*0\.0', src):
        raise RuntimeError("G5: grupo sem decaimento nao encontrado")
    if not re.search(r"par\.ndim\s*<=\s*1", src):
        raise RuntimeError("G5: criterio 'par.ndim <= 1' do grupo sem decaimento nao encontrado")
    out["weight_decay_escopo"] = ("sem decaimento: tensores com ndim <= 1 (vieses) e a matriz de "
                                  "porta '.A' (ausente nos dois bracos); tudo o mais decai, "
                                  "inclusive o vetor de atencao (1,8,32); nao ha normalizacao")
    return out


def ler_run(p: Path, braco: str) -> dict:
    d = json.loads(p.read_text(encoding="utf-8"))
    runs = {k: v for k, v in d.items() if k.startswith("amazonia_") and braco in k and TAG in k}
    if len(runs) != 5:
        raise RuntimeError(f"{p.name}: {len(runs)} corridas, esperado 5")
    por_etapa = None
    execucao = []
    for k, r in runs.items():
        seed = int(re.search(r"seed(\d+)", k).group(1))
        e = []
        for i, q in enumerate(QUADS):
            t = r["quadrantes"][q]["treino"]
            e.append({"lr_inicial": t["lr_inicial"], "paciencia": t["paciencia"],
                      "epocas_teto": t["epocas_teto"], "precisao": t["precisao"],
                      "janela": list(t["janela"])})
            execucao.append({"seed": seed, "etapa": i + 1, "epocas_usadas": t["epocas_usadas"],
                             "parou_antes": bool(t["parou_antes"]), "lr_final": t["lr_final"]})
        if por_etapa is None:
            por_etapa = e
        elif e != por_etapa:
            raise RuntimeError(f"G3: {p.name}: etapas divergem em {k}")
    n_piso = sum(1 for x in execucao if abs(x["lr_final"] - 1e-6) <= 1e-12)
    return {"json": p.name, "por_etapa": por_etapa, "execucao_por_etapa_corrida": execucao,
            "n_etapa_corridas": len(execucao),
            "n_chegaram_ao_piso_lr": n_piso,
            "n_parada_antecipada": sum(1 for x in execucao if x["parou_antes"]),
            "lr_final_max": max(x["lr_final"] for x in execucao)}


def ler_log(p: Path) -> dict:
    txt = p.read_text(encoding="utf-8", errors="replace")
    m = re.search(r"lr \[([^\]]+)\]", txt)
    if not m:
        raise RuntimeError(f"G4: {p.name} sem linha 'lr [...]'")
    lrs = [float(x) for x in m.group(1).split(",")]
    fo_todos = re.findall(r"fan_out \[([^\]]+)\]", txt)
    fo = set(fo_todos)
    if len(fo) != 1:
        raise RuntimeError(f"G2: {p.name}: fan_out nao unico: {fo}")
    fan = [int(x) for x in fo.pop().split(",")]
    mb = re.findall(r"BATCH do vetor V23: ([\d,]+) nos-alvo por lote", txt)
    if len(mb) != 1:
        raise RuntimeError(f"G8: {p.name}: {len(mb)} linhas de BATCH (esperada 1)")
    return {"log": p.name, "lr_por_etapa_log": lrs, "fan_out": fan,
            "n_linhas_fan_out": len(fo_todos), "lote_log": int(mb[0].replace(",", ""))}


def verificar_ic_s5() -> dict:
    d = json.loads(S5_JSON.read_text(encoding="utf-8"))
    n_ok = 0
    for pt in d["pontos"]:
        v = np.asarray(pt["skill_por_semente"], float)
        n = len(v)
        half = stats.t.ppf(0.975, n - 1) * v.std(ddof=1) / math.sqrt(n)
        rec = [v.mean() - half, v.mean() + half]
        if max(abs(rec[0] - pt["skill_ic95"][0]), abs(rec[1] - pt["skill_ic95"][1])) > 1e-9:
            raise RuntimeError(f"G6: IC de S5 nao reproduzido em {pt['familia']} l{pt['lambda']}")
        n_ok += 1
    src = S1_PY.read_text(encoding="utf-8", errors="replace")
    if "T_975_GL4" not in src or "ddof=1" not in src:
        raise RuntimeError("S1: metodo do IC nao reconhecido no script")
    return {"s5_pontos_reproduzidos": n_ok,
            "metodo": "media +- t(0.975, n-1) * dp(ddof=1) / sqrt(n), n = 5 sementes (t com 4 gl)",
            "s1_metodo_no_script": "ic95(): T_975_GL4 * dp(ddof=1) / sqrt(5); contraste pareado por semente com o mesmo IC"}


def verificar_teste_e5() -> dict:
    d = json.loads(E5_JSON.read_text(encoding="utf-8"))
    g = d["e5_guarda_g2"]
    ps = g["por_semente"]
    seeds = sorted(ps)
    dif = np.array([ps[s]["ligado_skill"] - ps[s]["controle_skill"] for s in seeds], float)
    t, p = stats.ttest_1samp(dif, 0.0)
    p_art = g["pareado_skill"]["p"]
    if abs(p - p_art) > 1e-9:
        raise RuntimeError(f"G7: p recomputado {p} != artefato {p_art}")
    return {"teste": "t de uma amostra sobre as diferencas pareadas por semente (ligado - controle), bicaudal, 4 gl",
            "n": len(dif), "t": float(t), "p": float(p), "p_artefato": p_art}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--saida", default="auditar_hiperparametros_s8.json")
    a = ap.parse_args()
    s3 = json.loads(S3_JSON.read_text(encoding="utf-8"))
    ref = {}
    for fam, braco in (("gatv2", "gatv2_2_semobs"), ("mlp", "mlp_semobs")):
        f3 = s3["familias"][braco]
        vals = {int(f3["params_treinaveis"])} | {int(v) for v in f3["m1_treinaveis_por_semente"].values()}
        if len(vals) != 1:
            raise RuntimeError(f"G1: S3 sem contagem unica para {braco}: {vals}")
        ref[fam] = vals.pop()

    arq = arquitetura()
    if arq["gatv2"]["parametros_treinaveis"] != ref["gatv2"]:
        raise RuntimeError("G1: parametros GATv2 != S3")
    if arq["mlp"]["parametros_treinaveis"] != ref["mlp"]:
        raise RuntimeError("G1: parametros MLP != S3")
    b2 = constantes_b2()
    fams = {}
    fan_ref = None
    etapas_ref = None
    for fam, cfg in FAMILIAS.items():
        R = ler_run(cfg["json"], cfg["braco"])
        L = ler_log(cfg["log"])
        lr_json = [e["lr_inicial"] for e in R["por_etapa"]]
        if lr_json != L["lr_por_etapa_log"]:
            raise RuntimeError(f"G4: {fam}: lr json {lr_json} != log {L['lr_por_etapa_log']}")
        if fam == "gatv2":
            if L["fan_out"] != [8, 8] or L["n_linhas_fan_out"] != 25:
                raise RuntimeError(f"G2: grafo: fan_out {L['fan_out']} x{L['n_linhas_fan_out']} "
                                   f"(esperado [8, 8] x25 = 5 sementes x 5 amostradores)")
            fan_ref = L["fan_out"]
        elif L["fan_out"] != [-1] or L["n_linhas_fan_out"] != 5:
            raise RuntimeError(f"G2: MLP: fan_out {L['fan_out']} x{L['n_linhas_fan_out']} "
                               f"(esperado [-1] x5)")
        if L["lote_log"] != b2["lote"]:
            raise RuntimeError(f"G8: {fam}: lote do log {L['lote_log']} != BATCH_V23 {b2['lote']}")
        if etapas_ref is None:
            etapas_ref = R["por_etapa"]
        elif R["por_etapa"] != etapas_ref:
            raise RuntimeError("G3: etapas diferem entre familias")
        fams[fam] = {**R, **L}
    if b2["viz_exata_default"] is not False:
        raise RuntimeError("fan_out lido do log pressupoe VIZ_EXATA=False")
    exec_tot = {fam: {k: f[k] for k in ("n_etapa_corridas", "n_chegaram_ao_piso_lr",
                                        "n_parada_antecipada", "lr_final_max")}
                for fam, f in fams.items()}
    out = {"tag": TAG, "d_in": D_IN, "arquitetura": arq, "treino": {
               **b2, "fan_out_por_camada": fan_ref,
               "lote_testemunha_logs": {fam: f["lote_log"] for fam, f in fams.items()},
               "agendador_execucao": exec_tot,
               "agendador_nota": ("cosseno CONFIGURADO sobre o teto da etapa ate lr_min; a parada "
                                  "antecipada corta a curva, e o lr final so chega ao piso nas "
                                  "etapa-corridas que esgotam o teto (ver agendador_execucao)"),
               "etapas": [{"etapa": i + 1, "janela": e["janela"], "epocas_teto": e["epocas_teto"],
                           "lr_inicial": e["lr_inicial"], "paciencia": e["paciencia"],
                           "precisao": e["precisao"]} for i, e in enumerate(etapas_ref)],
               "criterio_melhor_epoca": "val_mae_melhor no conjunto de validacao (blocos) da janela"},
           "intervalos": verificar_ic_s5(), "teste_e5": verificar_teste_e5(),
           "familias": fams}
    log(f"  GATv2: {arq['gatv2']['camadas_gatv2conv']} camadas x {arq['gatv2']['cabecas']} cabecas x "
        f"{arq['gatv2']['canais_por_cabeca']} canais (oculta {arq['gatv2']['largura_oculta']}), dropout "
        f"{arq['gatv2']['dropout']} | MLP: {arq['mlp']['blocos_lineares_ocultos']} blocos de "
        f"{arq['mlp']['largura_oculta']} | fan_out {fan_ref} | lote {b2['lote']} | AdamW wd {b2['weight_decay_matrizes']} "
        f"| lr {[e['lr_inicial'] for e in etapas_ref]} | IC S5 ok {out['intervalos']['s5_pontos_reproduzidos']}/8 "
        f"| p E5 {out['teste_e5']['p']:.4g}")
    fontes = [B1, B2, S1_PY, S5_JSON, E5_JSON, S3_JSON] + [cfg[k] for cfg in FAMILIAS.values() for k in ("log", "json")]
    PROV.gravar(RAIZ / a.saida, out, fontes_lidas=fontes, script=__file__)
    log(f"gravado {a.saida}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
