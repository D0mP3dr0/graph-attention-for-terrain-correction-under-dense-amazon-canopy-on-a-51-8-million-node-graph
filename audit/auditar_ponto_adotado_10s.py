"""Adopted point (lambda = 0.35, nominal cap) with 10 paired seeds (7, 31, 42, 123, 2024, 100-500).

No training. For the extra MLP seeds without a saved Delta field, runs inference from the checkpoints
(superficie_v23.inferir_quadrante). Computes the TOST of the aggregate skill with the +-0.010 margin (TOL_SKILL of
comparar_ofat_suavidade.py), per-class MAE on the union of the reserves and the seed-paired contrast, and the exact
admissibility count over the whole mosaic. Writes auditar_ponto_adotado_10s.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

RAIZ = Path(__file__).resolve().parent
sys.path.insert(0, str(RAIZ))
import proveniencia as PROV  # noqa: E402
import auditar_regime_reserva as AR  # noqa: E402  (classes_de, QUADS, N_MIN)

SEEDS_ORIG = [7, 31, 42, 123, 2024]
SEEDS_EXTRA = [100, 200, 300, 400, 500]
SEEDS = SEEDS_ORIG + SEEDS_EXTRA
QUADS = list(AR.QUADS)
GRID = 3600
PERT_MIN, LIMIARES = 0.5, {"1m": 1.0, "10cm": 0.1}
MARGEM_SKILL, ALFA = 0.010, 0.05
FAM = {
    "gatv2": ("results/ofat_suavfina_b4s035.json", "results/ofat_suavfina_b4s035_ms2.json", "b4s035",
              "gatv2_2_semobs", "ampliacao_b4s035"),
    "mlp": ("results/baseline_mlp_b4s035.json", "results/baseline_mlp_b4s035_ms2.json", "b4s035_mlp_semobs",
            "mlp_semobs", "ampliacao_b4s035"),
}
REF_CLASSES = RAIZ / "auditar_regime_reserva.json"
REF_SKILL = RAIZ / "auditar_tradeoff_suavidade_x1.json"
REF_ADM = RAIZ / "auditar_admissibilidade_exata.json"
PRE_REGISTRO = RAIZ / "comparar_ofat_suavidade.py"
SUP, CKPT = RAIZ / "superficies", RAIZ / "checkpoints_b2"


def log(m=""):
    print(m, flush=True)


def escopos(fam: str) -> dict:
    orig, extra, _, braco, modo = FAM[fam]
    out = {}
    for arq in (orig, extra):
        d = json.loads((RAIZ / arq).read_text(encoding="utf-8"))
        for k, v in d.items():
            if isinstance(v, dict) and "quadrantes" in v and v.get("seed") in SEEDS:
                if (v["braco"], v["modo"], v["vetor"]) != (braco, modo, "v23"):
                    raise RuntimeError(f"{arq}:{k} escopo {v['braco']}/{v['modo']}")
                if v["seed"] in out:
                    raise RuntimeError(f"{fam}: semente {v['seed']} repetida")
                out[v["seed"]] = (arq, k, v)
    if sorted(out) != sorted(SEEDS):
        raise RuntimeError(f"{fam}: sementes {sorted(out)}")
    tolerado = {"seeds", "saida", "vazio_km", "suavizar_features"}
    ref = None
    for arq in (orig, extra):
        cfg = json.loads((RAIZ / arq).read_text(encoding="utf-8"))["config"]
        for k in ("vazio_km", "suavizar_features"):
            if cfg.get(k) not in (None, 0, 0.0):
                raise RuntimeError(f"{arq}: flag {k} ativa ({cfg[k]})")
        corpo = {k: v for k, v in cfg.items() if k not in tolerado}
        if ref is None:
            ref = corpo
        elif corpo != ref:
            dif = sorted(k for k in set(ref) | set(corpo) if ref.get(k) != corpo.get(k))
            raise RuntimeError(f"{fam}: receita difere entre levas em {dif}")
    return out


def resumo(x: np.ndarray, alfa_bi=0.05) -> dict:
    n = x.size
    m, se = float(x.mean()), float(x.std(ddof=1) / np.sqrt(n))
    t95, t90 = stats.t.ppf(1 - alfa_bi / 2, n - 1), stats.t.ppf(1 - ALFA, n - 1)
    return {"n": n, "media": m, "dp": float(x.std(ddof=1)), "ic95": [m - t95 * se, m + t95 * se],
            "ic90": [m - t90 * se, m + t90 * se]}


def tost(x: np.ndarray, margem: float) -> dict:
    n, m, se = x.size, x.mean(), x.std(ddof=1) / np.sqrt(x.size)
    p = max(1 - stats.t.cdf((m + margem) / se, n - 1), stats.t.cdf((m - margem) / se, n - 1))
    return {"margem": margem, "p_tost": float(p), "equivalente_a_alfa_005": bool(p < ALFA)}


def campo_delta(fam: str, s: int) -> Path:
    tag, braco, modo = FAM[fam][2], FAM[fam][3], FAM[fam][4]
    p = SUP / f"delta_amazonia_ampliacao_{tag}_seed{s}.npz"
    if p.exists():
        return p
    if fam != "mlp" or s not in SEEDS_EXTRA:
        raise FileNotFoundError(p)
    import torch
    import superficie_v23 as S
    ck_path = CKPT / f"amazonia_seed{s}_{braco}_v23_{modo}_ateQ4.pt"
    ck = torch.load(ck_path, map_location="cpu", weights_only=False)
    np.savez_compressed(p, **{q: S.inferir_quadrante("amazonia", q, ck, log).astype(np.float32) for q in QUADS})
    p.with_suffix(".json").write_text(json.dumps(
        {"checkpoint": str(ck_path.relative_to(RAIZ)), "sha256_checkpoint": PROV.sha256(ck_path),
         "gerado_por": Path(__file__).name, "conteudo": "Delta (m) por no, ordem raster 3600x3600, Q1..Q4"},
        indent=2, ensure_ascii=False), encoding="utf-8")
    log(f"  gerado {p.name}")
    return p


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--saida", default="auditar_ponto_adotado_10s.json")
    a = ap.parse_args()
    if "TOL_SKILL = 0.010" not in PRE_REGISTRO.read_text(encoding="utf-8"):
        raise RuntimeError("TOL_SKILL = 0.010 nao encontrado em comparar_ofat_suavidade.py")
    esc = {fam: escopos(fam) for fam in FAM}

    skill = {fam: np.array([esc[fam][s][2]["reserva_uniao"]["skill_media_ponderada_por_n"] for s in SEEDS])
             for fam in FAM}
    ref_sk = {p["familia"]: p["skill_por_semente"] for p in json.loads(REF_SKILL.read_text(encoding="utf-8"))["pontos"]
              if p["teto"] == "x1" and float(p["lambda"]) == 0.35}
    for fam in FAM:
        if not np.allclose(skill[fam][:5], ref_sk[fam], atol=1e-12):
            raise RuntimeError(f"GUARDA skill {fam}: 5 originais nao reproduzem o recorte x1")

    ref_cl = json.loads(REF_CLASSES.read_text(encoding="utf-8"))["classes_diagnosticas"]
    classes = {}
    for nome in ("dossel_denso", "dossel_esparso"):
        qs = ref_cl[nome]["quadrantes_na_uniao"]
        n_ref = {}
        mae = {}
        for fam in FAM:
            vals = []
            for s in SEEDS:
                _, run, v = esc[fam][s]
                num = den = 0
                for q in qs:
                    c = AR.classes_de({run: v}, run, q)[nome]
                    if n_ref.setdefault(q, int(c["n"])) != int(c["n"]):
                        raise RuntimeError(f"GUARDA populacao: {nome} {q} {fam} s{s}")
                    num += float(c["mae"]) * int(c["n"])
                    den += int(c["n"])
                vals.append(num / den)
            mae[fam] = np.array(vals)
            orig = [ref_cl[nome][f"mae_uniao_{fam}"]["por_semente"][str(s)] for s in SEEDS_ORIG]
            if not np.allclose(mae[fam][:5], orig, atol=1e-9):
                raise RuntimeError(f"GUARDA classe {nome} {fam}: 5 originais nao reproduzem")
        d = mae["gatv2"] - mae["mlp"]
        classes[nome] = {"n_nos_uniao": int(sum(n_ref.values())), "quadrantes": qs,
                         "mae_gatv2": resumo(mae["gatv2"]) | {"por_semente": dict(zip(map(str, SEEDS), mae["gatv2"].tolist()))},
                         "mae_mlp": resumo(mae["mlp"]) | {"por_semente": dict(zip(map(str, SEEDS), mae["mlp"].tolist()))},
                         "contraste_gatv2_menos_mlp_m": resumo(d) | {
                             "por_semente": dict(zip(map(str, SEEDS), d.tolist())),
                             "n_sementes_grafo_melhor": int((d < 0).sum())}}

    d_sk = skill["gatv2"] - skill["mlp"]
    confirmatorio = {"contraste": "skill grafo - skill MLP, pareado por semente, uniao das reservas",
                     "sementes": SEEDS, "diferencas": dict(zip(map(str, SEEDS), d_sk.tolist())),
                     **resumo(d_sk), "tost": tost(d_sk, MARGEM_SKILL),
                     "skill_gatv2": resumo(skill["gatv2"]), "skill_mlp": resumo(skill["mlp"]),
                     "fonte_da_margem": f"{PRE_REGISTRO.name}: TOL_SKILL, tolerancia de skill da regra do lambda (commit de 09/08/2026)"}

    import vetor_v23 as V
    i_d = V.NOMES_REGIME.index("dossel_denso")
    caminhos = {fam: {s: campo_delta(fam, s) for s in SEEDS} for fam in FAM}
    for fam in FAM:
        braco, modo = FAM[fam][3], FAM[fam][4]
        for s in SEEDS:
            ck = Path(json.loads(caminhos[fam][s].with_suffix(".json").read_text(encoding="utf-8"))["checkpoint"]
                      .replace("\\", "/")).name
            if ck != f"amazonia_seed{s}_{braco}_v23_{modo}_ateQ4.pt":
                raise RuntimeError(f"{fam} s{s}: campo de {ck}")
    cont = {fam: {s: {k: 0 for k in LIMIARES} | {"pior_m": 0.0} for s in SEEDS} for fam in FAM}
    conf = {"celulas": 0, "iguais": 0, "desvios": []}
    for q in QUADS:
        _, reg, _ = V.optico_e_regime("amazonia", q, GRID * GRID)
        dossel = np.clip(reg[:, i_d].astype(np.float32), 0, 1) >= PERT_MIN
        del reg
        for fam in FAM:
            for s in SEEDS:
                with np.load(caminhos[fam][s]) as z:
                    dd = z[q].astype(np.float32)
                nd = (dd < 0) & dossel
                v = -dd[nd]
                for k, t in LIMIARES.items():
                    cont[fam][s][k] += int((v > t).sum())
                if v.size:
                    cont[fam][s]["pior_m"] = max(cont[fam][s]["pior_m"], float(v.max()))
                fd = esc[fam][s][2]["G_raiox"][q]["F_dossel"]
                conf["celulas"] += 1
                if ("n_violacoes_dossel" in fd) != bool(nd.any()):
                    raise RuntimeError(f"GUARDA treino: {fam} s{s} {q} chave x negativas")
                if "n_violacoes_dossel" in fd:
                    dif = int(nd.sum()) - int(fd["n_violacoes_dossel"])
                    if abs(dif) > 1:
                        raise RuntimeError(f"GUARDA treino: {fam} s{s} {q}: {int(nd.sum())} x {fd['n_violacoes_dossel']}")
                    if dif:
                        conf["desvios"].append(f"{fam} s{s} {q} ({dif:+d})")
                    else:
                        conf["iguais"] += 1
                del dd, nd, v
        del dossel
        log(f"  {q} ok")
    ref_adm = {(c["familia"], float(c["lambda"])): c for c in json.loads(REF_ADM.read_text(encoding="utf-8"))["configuracoes"]}
    admiss = {}
    for fam in FAM:
        por = {k: [cont[fam][s][k] for s in SEEDS] for k in LIMIARES}
        for k in LIMIARES:
            if por[k][:5] != ref_adm[(fam, 0.35)]["por_semente_dominio"][k]:
                raise RuntimeError(f"GUARDA admissibilidade {fam} {k}: originais nao reproduzem")
        admiss[fam] = {"por_semente": {k: dict(zip(map(str, SEEDS), v)) for k, v in por.items()},
                       "media_por_semente_dominio": {k: float(np.mean(v)) for k, v in por.items()},
                       "faixa_por_semente_dominio": {k: [min(v), max(v)] for k, v in por.items()},
                       "n_sementes_com_zero": {k: int(sum(x == 0 for x in v)) for k, v in por.items()},
                       "pior_violacao_m": max(cont[fam][s]["pior_m"] for s in SEEDS)}

    fontes = [REF_SKILL, REF_CLASSES, REF_ADM, PRE_REGISTRO] + [RAIZ / FAM[f][i] for f in FAM for i in (0, 1)]
    fontes += [p for f in caminhos for p in caminhos[f].values()]
    fontes += [CKPT / f"amazonia_seed{s}_mlp_semobs_v23_ampliacao_b4s035_ateQ4.pt" for s in SEEDS_EXTRA]
    PROV.gravar(RAIZ / a.saida, {
        "pergunta": "Com 10 sementes pareadas no ponto adotado, o empate, o contraste por classe e a admissibilidade se mantem?",
        "configuracao": "lambda = 0,35, teto nominal x1, receita adotada; sementes " + str(SEEDS),
        "INTERNAL_seed_release": "2026-10-10: sementes 100-500 liberadas para este contraste",
        "confirmatorio_skill": confirmatorio, "classes": classes, "admissibilidade": admiss,
        "conferencia_contra_o_treino": conf,
    }, fontes_lidas=fontes, script=__file__)
    c = confirmatorio
    log(f"skill G-P: {c['media']:+.5f} IC90 [{c['ic90'][0]:+.5f}, {c['ic90'][1]:+.5f}] p_TOST(0,010) {c['tost']['p_tost']:.5f}")
    log(f"skill G {c['skill_gatv2']['media']:.4f} {c['skill_gatv2']['ic95']}  P {c['skill_mlp']['media']:.4f} {c['skill_mlp']['ic95']}")
    for nome, b in classes.items():
        k = b["contraste_gatv2_menos_mlp_m"]
        log(f"{nome} ({b['n_nos_uniao']}): G {b['mae_gatv2']['media']:.3f} {np.round(b['mae_gatv2']['ic95'],3)}  "
            f"P {b['mae_mlp']['media']:.3f} {np.round(b['mae_mlp']['ic95'],3)}  G-P {k['media']:+.4f} "
            f"IC95 [{k['ic95'][0]:+.4f}, {k['ic95'][1]:+.4f}] IC90 [{k['ic90'][0]:+.4f}, {k['ic90'][1]:+.4f}] grafo melhor {k['n_sementes_grafo_melhor']}/10")
    for fam, r in admiss.items():
        log(f"{fam}: >1m media {r['media_por_semente_dominio']['1m']:.1f} faixa {r['faixa_por_semente_dominio']['1m']}  "
            f">10cm media {r['media_por_semente_dominio']['10cm']:.1f} faixa {r['faixa_por_semente_dominio']['10cm']}  pior {r['pior_violacao_m']:.4f} m")
    log(f"conferencia: {conf['celulas']} celulas, {conf['iguais']} iguais, desvios {conf['desvios']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
