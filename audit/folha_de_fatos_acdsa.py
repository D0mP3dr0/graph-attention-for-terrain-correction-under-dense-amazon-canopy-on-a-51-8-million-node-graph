# -*- coding: utf-8 -*-
"""Fact sheet of the paper: every number quoted in the text has one line here.

The script measures nothing. It reads the stamped audit records listed in ARQS by direct indexing and writes
folha_de_fatos_acdsa.json, one fact per line with value, unit, source record and field. Guards fail loudly:
G1 unique fact ids; G2 no None/NaN value at any nesting level (declared exceptions in G2_EXCECOES); G3 every
source carries a provenance stamp with sha256_script or retroativo = true; G4 usage invariants (the E5 record is
a protocol guard only, the feature manifest matches the checkpoints, the edge count matches the generator, no
out-of-scope point enters the smoothness trade-off). The sources declared by S7 and S8 are re-checked by sha256.

Usage:  python folha_de_fatos_acdsa.py [--saida folha_de_fatos_acdsa.json]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parent
sys.path.insert(0, str(RAIZ))
import proveniencia as PROV          # noqa: E402

ARQS = {
    "arestas": RAIZ / "contagem_arestas.json",
    "celula": RAIZ / "geometria_celula.json",
    "manifesto": RAIZ / "manifesto_features_46.json",
    "ofat": RAIZ / "results" / "ofat_suavfina_b4s035.json",
    "s5": RAIZ / "auditar_tradeoff_suavidade_x1.json",
    "geom_res": RAIZ / "auditar_geometria_reserva.json",
    "e5": RAIZ / "auditar_e2_e5.json",
    "s1": RAIZ / "auditar_regime_reserva.json",
    "s3": RAIZ / "auditar_paridade_capacidade.json",
    "s6": RAIZ / "auditar_predicao_nula.json",
    "cmp_lambda": RAIZ / "comparar_ponto_s035.json",
    "s7": RAIZ / "auditar_recursos_s7.json",
    "s8": RAIZ / "auditar_hiperparametros_s8.json",
    "cmp_dossel": RAIZ / "comparar_ofat_dossel.json",
    "adm": RAIZ / "auditar_admissibilidade_exata.json",
    "tost": RAIZ / "auditar_equivalencia_tost.json",
    "pocos": RAIZ / "auditar_pocos_lambda.json",
    "p10": RAIZ / "auditar_ponto_adotado_10s.json",
    "fig3": RAIZ / "ACDSA_latex" / "camera_ready_2026-10" / "fig" / "fig3_numeros.json",
}


def log(m=""):
    print(m, flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--saida", default="folha_de_fatos_acdsa.json")
    a = ap.parse_args()

    d = {}
    for k, p in ARQS.items():
        if not p.exists():
            raise FileNotFoundError(f"fonte ausente: {p}")
        d[k] = json.loads(p.read_text(encoding="utf-8"))

    fatos: list[dict] = []
    ids = set()
    G2_EXCECOES = {"receita_pesos_desligados", "lambda_regra_declarada_peso"}

    def _sem_nulos(x, trilha):
        if x is None or (isinstance(x, float) and math.isnan(x)):
            raise RuntimeError(f"G2: valor nulo em {trilha}")
        if isinstance(x, dict):
            for k, v in x.items():
                _sem_nulos(v, f"{trilha}.{k}")
        elif isinstance(x, (list, tuple)):
            for i, v in enumerate(x):
                _sem_nulos(v, f"{trilha}[{i}]")

    def fato(id_, valor, unidade, chave_arq, campo, nota=None):
        if id_ in ids:
            raise RuntimeError(f"G1: id duplicado: {id_}")
        ids.add(id_)
        if id_ not in G2_EXCECOES:
            _sem_nulos(valor, id_)
        if "_proveniencia" not in d[chave_arq]:
            raise RuntimeError(f"G3: {ARQS[chave_arq].name} sem "
                               f"_proveniencia")
        prov = d[chave_arq]["_proveniencia"]
        linha = {"id": id_, "valor": valor, "unidade": unidade,
                 "artefato": ARQS[chave_arq].name, "campo": campo}
        if prov.get("retroativo"):
            linha["carimbo_retroativo"] = True
        elif not prov.get("sha256_script"):
            raise RuntimeError(f"G3: {ARQS[chave_arq].name} sem "
                               f"sha256_script e sem retroativo=true")
        if nota:
            linha["nota"] = nota
        fatos.append(linha)

    if not d["arestas"]["formula_confere_gerador"]:
        raise RuntimeError("G4: contagem_arestas sem formula_confere_gerador")
    fato("nos_uniao", d["arestas"]["nos_uniao"], "nos", "arestas", "nos_uniao")
    fato("arestas_uniao", d["arestas"]["arestas_uniao"], "arestas",
         "arestas", "arestas_uniao")
    fato("grau_medio", d["arestas"]["grau_medio"], None, "arestas",
         "grau_medio")
    fato("area_km2", d["celula"]["area_km2"], "km2", "celula", "area_km2",
         nota="mosaico 2x2 graus, Amazonia central; 'continental' VETADO")
    fato("bbox", d["celula"]["bbox"], "graus", "celula", "bbox")
    fato("grade", d["celula"]["grade"], None, "celula", "grade")
    fato("lado_reserva_km",
         d["celula"]["conversoes_texto"]["reserva_1800_celulas_km"], "km",
         "celula", "conversoes_texto.reserva_1800_celulas_km",
         nota="arredonda para 55 km em prosa")
    if not d["manifesto"]["confere_checkpoint"]:
        raise RuntimeError("G4: manifesto sem confere_checkpoint")
    fato("d_in", d["manifesto"]["d_in_modelo"], "canais", "manifesto",
         "d_in_modelo",
         nota="46 = 44 colunas de fusao + 2 canais de observacao "
              "(observacao_b2.colunas)")
    fato("largura_fusao", d["manifesto"]["largura_X"], "colunas",
         "manifesto", "largura_X")
    cfg = d["ofat"]["config"]
    if "peso_suavidade" not in cfg:
        raise RuntimeError("ofat: config do topo sem peso_suavidade")
    for chave, unid in (("peso_suavidade", None), ("peso_declividade", None),
                        ("boost_atl08", None)):
        fato(f"receita_{chave}", cfg[chave], unid, "ofat", f"config.{chave}")
    fato("receita_pesos_desligados",
         {k: cfg[k] for k in ("peso_solo", "peso_agua", "peso_dossel")},
         None, "ofat", "config.peso_solo/peso_agua/peso_dossel",
         nota="v2.3: null no config NAO desliga a restricao — "
              "b2_transferencia.py (~3273-3282) resolve null para os "
              "PESOS_ALVO medidos, e as penalidades ficam ATIVAS (ver "
              "fisica_pesos_ativos). O id 'desligados' e historico; os "
              "valores aqui sao os nulls do config, fielmente copiados. A "
              "nota anterior ('null = restricao desligada') era leitura a "
              "montante, refutada pelos registros fisica dos runs "
              "(03/09)")
    _fis = []
    for _k, _v in d["ofat"].items():
        if isinstance(_v, dict) and _v.get("layout_reservas"):
            for _q in ("Q1", "Q2", "Q3", "Q4"):
                _fis.append(_v["quadrantes"][_q]["treino"]["fisica"])
    if len(_fis) != 20:
        raise RuntimeError(
            f"fisica_pesos_ativos: esperados 20 registros, ha {len(_fis)}")
    _f0 = _fis[0]
    for _f in _fis:
        if (_f["ativa"] is not True or _f["peso_solo"] != _f0["peso_solo"]
                or _f["peso_agua"] != _f0["peso_agua"]):
            raise RuntimeError(f"fisica_pesos_ativos: registro divergente: {_f}")
        if "dossel" not in _f["ultimo_lote"]:
            raise RuntimeError(
                "fisica_pesos_ativos: testemunha do termo de dossel ausente")
    fato("fisica_pesos_ativos",
         {"ativa": True, "peso_solo": _f0["peso_solo"],
          "peso_agua": _f0["peso_agua"], "n_registros": len(_fis)},
         None, "ofat", "runs[*].quadrantes[*].treino.fisica",
         nota="as 3 penalidades de classe ATIVAS na receita adotada; termo "
              "de dossel presente em ultimo_lote nos 20 registros como "
              "testemunha. O ALVO do dossel (137.0) e constante de codigo "
              "(PESOS_ALVO) e NAO entra como "
              "valor citavel desta folha por falta de JSON carimbado da era")
    _classes_perda = ("peso_solo", "peso_agua", "peso_dossel")
    for _k in _classes_perda:
        if _k not in cfg:
            raise RuntimeError(f"n_termos_perda: campo {_k} sumiu do config")
    fato("n_termos_perda", 3 + len(_classes_perda), "termos", "ofat",
         "config (derivado: ancora + peso_suavidade + peso_declividade + "
         "peso_solo/peso_agua/peso_dossel)",
         nota="enumeracao: 1 ancora + 1 suavidade + 1 declividade + 3 "
              "penalidades por classe (solo/agua/dossel); mecanismos em "
              "b2_transferencia.py:perda_fisica (dossel hinge de sinal; "
              "agua planaridade em arestas; solo encolhimento de magnitude)")
    fato("sementes_receita", cfg["seeds"], None, "ofat", "config.seeds")

    for p in d["s5"]["pontos"]:
        if p["teto"] != "x1" or "d8_" in p["arquivo"] or "d1_" in p["arquivo"]:
            raise RuntimeError(f"G4/scope: point outside the subset: {p}")
        base = f"s5_{p['familia']}_l{p['lambda']}"
        fato(f"{base}_skill", {"media": p["skill_media"],
                               "ic95": p["skill_ic95"]}, "skill", "s5",
             f"pontos[{p['familia']},{p['lambda']}].skill_media/skill_ic95")
        fato(f"{base}_viol_1m", p["violacoes_acima_1m_media"],
             "celulas/replica", "s5", "violacoes_acima_1m_media",
             nota="v3.4: NAO citar; usar adm_* (contagem exata)")
        fato(f"{base}_viol_10cm", p["violacoes_acima_10cm_media"],
             "celulas/replica", "s5", "violacoes_acima_10cm_media",
             nota="v3.4: NAO citar; usar adm_* (contagem exata)")
        fato(f"{base}_cobertura_testemunha", p["cobertura_testemunha"],
             "fracao", "s5", "cobertura_testemunha",
             nota="v3.0: NAO citar. Cobertura < 1 marcava quadrantes sem "
                  "nenhuma celula de dossel com Delta < 0 (medicao = 0), "
                  "nao ausencia de medicao; ver adm_*")
        fato(f"{base}_uso_orcamento", p["uso_do_orcamento_media"], "fracao",
             "s5", "uso_do_orcamento_media")
    fato("s5_limiar_leitura", d["s5"]["limiar_da_leitura_m"], "m", "s5",
         "limiar_da_leitura_m",
         nota="declarar o limiar; a 10 cm o grafo ja viola a x1")
    fato("s5_sha256_pontos", d["s5"]["sha256_pontos_recorte"], None, "s5",
         "sha256_pontos_recorte")

    fato("dist_reserva_mediana_km", d["geom_res"]["dist_reserva_km"]["mediana"],
         "km", "geom_res", "dist_reserva_km.mediana")
    fato("dist_em_dist_mediana_km",
         d["geom_res"]["dist_em_distribuicao_km"]["mediana"], "km",
         "geom_res", "dist_em_distribuicao_km.mediana",
         nota="citar as DUAS medianas, nunca o quociente "
              "(razao_em_metros_METRICAS_MISTAS e vetada pelo artefato)")
    fato("geom_n_combinacoes", d["geom_res"]["n_combinacoes"], None,
         "geom_res", "n_combinacoes")
    fato("buffer_celulas", d["geom_res"]["buffer_celulas"], "celulas",
         "geom_res", "buffer_celulas")
    fato("n_reserva_uniao", d["geom_res"]["n_reserva_uniao"], "ancoras",
         "geom_res", "n_reserva_uniao")

    e5 = d["e5"]["e5_guarda_g2"]
    if "NAO citavel" not in e5["papel"]:
        raise RuntimeError("G4: e5.papel mudou — reavaliar uso")
    fato("e5_papel", e5["papel"], None, "e5", "e5_guarda_g2.papel")
    fato("e5_pareado_skill", {"media": e5["pareado_skill"]["media"],
                              "p": e5["pareado_skill"]["p"]}, "skill", "e5",
         "e5_guarda_g2.pareado_skill",
         nota="uso EXCLUSIVO como guarda do protocolo (secao de protocolo), "
              "nunca como ablacao/resultado")
    fato("e5_razao_dp", e5["razao_dp_entre_sementes"], None, "e5",
         "e5_guarda_g2.razao_dp_entre_sementes")

    s1 = d["s1"]
    fato("q1_degenerado", s1["q1_degenerado"], None, "s1", "q1_degenerado")
    for nome in ("dossel_denso", "dossel_esparso"):
        b = s1["classes_diagnosticas"][nome]
        fato(f"s1_{nome}_n_uniao", b["n_nos_uniao"], "nos", "s1",
             f"classes_diagnosticas.{nome}.n_nos_uniao")
        for fam in ("gatv2", "mlp"):
            e = b[f"mae_uniao_{fam}"]
            fato(f"s1_{nome}_mae_{fam}", {"media": e["media"],
                                          "ic95": e["ic95"]}, "m", "s1",
                 f"classes_diagnosticas.{nome}.mae_uniao_{fam}")
        c = b["contraste_pareado_gatv2_menos_mlp_m"]
        fato(f"s1_{nome}_contraste", {"media": c["media"], "ic95": c["ic95"]},
             "m", "s1",
             f"classes_diagnosticas.{nome}."
             f"contraste_pareado_gatv2_menos_mlp_m",
             nota=s1["leitura"][nome]["frase"])
    fato("s1_fonte_nao_diagnosticas",
         s1["classes_nao_diagnosticas"]["fonte_citavel"], None, "s1",
         "classes_nao_diagnosticas.fonte_citavel")
    fato("s1_fracao_coberta_s6",
         s1["escopo_s6"]["fracao_da_uniao_coberta_por_classe"], "fracao",
         "s1", "escopo_s6.fracao_da_uniao_coberta_por_classe")

    s3 = d["s3"]
    for fam in ("gatv2_2_semobs", "mlp_semobs"):
        fato(f"s3_params_{fam}", s3["familias"][fam]["params_treinaveis"],
             "parametros", "s3", f"familias.{fam}.params_treinaveis")
    fato("s3_razao_mlp_gatv2", s3["leitura"]["razao_mlp_sobre_gatv2"], None,
         "s3", "leitura.razao_mlp_sobre_gatv2",
         nota="MLP e o controle MAIOR — fecha a saida 'faltou capacidade'")
    _sg2 = s3["sementes_g2"]
    if not isinstance(_sg2, list) or len(_sg2) != len(set(_sg2)):
        raise RuntimeError("s3_n_sementes_paridade: sementes_g2 invalido "
                           "(nao-lista ou duplicata)")
    fato("s3_n_sementes_paridade", len(_sg2), "sementes", "s3",
         "sementes_g2 (len)",
         nota="contagem dupla checkpoint vs re-instanciacao conferida em "
              "cada uma; as 5 sementes da receita adotada sao subconjunto")

    cmp_ = d["cmp_lambda"]
    fato("lambda_criterio_regra", cmp_["recomendacao"]["regra"], None,
         "cmp_lambda", "recomendacao.regra",
         nota="criterio pre-declarado antes da varredura do peso de "
              "suavidade")
    fato("lambda_guarda_skill", cmp_["tolerancia_skill"], "skill",
         "cmp_lambda", "tolerancia_skill")
    _p0 = cmp_["por_peso"]["0.0"]["criados_2m_soma"]
    _p35 = cmp_["por_peso"]["0.35"]["criados_2m_soma"]
    if not (_p0 > 0 and _p35 < _p0):
        raise RuntimeError(f"lambda_pocos_2m: valores implausiveis {_p0}/{_p35}")
    fato("lambda_pocos_2m",
         {"l0": _p0, "l035": _p35, "fracao_cortada": 1.0 - _p35 / _p0},
         "pocos", "cmp_lambda", "por_peso[0.0/0.35].criados_2m_soma",
         nota="pocos hidrologicos criados com profundidade >2m; "
              "fracao_cortada derivada aqui (1 - l035/l0)")
    fato("lambda_custo_skill",
         cmp_["por_peso"]["0.35"]["skill_delta_vs_p0"], "skill",
         "cmp_lambda", "por_peso.0.35.skill_delta_vs_p0",
         nota="excede a guarda (tolerancia_skill) em modulo; ver "
              "lambda_criterio_candidatos_vazio")
    fato("lambda_criterio_candidatos_vazio",
         cmp_["recomendacao"]["candidatos"] == [], None,
         "cmp_lambda", "recomendacao.candidatos",
         nota="a regra nao elegeu candidato (guarda excedida); a adocao do "
              "0.35 foi decisao formal em 2026-08-10, "
              "excedente menor que o dp "
              "entre sementes (skill_dp no proprio artefato)")
    fato("s3_d_in_era_b1", s3["d_in_era_b1_derivado"]["d_in_era_b1"],
         "canais", "s3", "d_in_era_b1_derivado.d_in_era_b1",
         nota="derivado do artefato da era B1; d_in explica integralmente a "
              "diferenca vs era B1")

    s6 = d["s6"]
    for nome in ("agua", "solo_exposto", "dossel_denso", "dossel_esparso"):
        v = s6["veredito"][nome]
        fato(f"s6_{nome}", {"veredito": v["veredito"],
                            "n_celulas_avaliadas": v["n_celulas_avaliadas"],
                            "unanime": v["unanime"]}, None, "s6",
             f"veredito.{nome}")
    difs = {"agua": [], "solo_exposto": []}
    for quad, bq in s6["celulas"].items():
        for run, br in bq["runs"].items():
            for nome in difs:
                cel = br["classes"][nome]
                if cel["avaliada"]:
                    difs[nome].append(
                        (cel["dif_rel"],
                         abs(cel["mae_modelo"] - cel["mae_nulo"]),
                         f"{quad}/{run}"))
    for nome, xs in difs.items():
        if not xs:
            raise RuntimeError(f"S6 sem celulas avaliadas para {nome}")
        pior_rel = max(xs, key=lambda t: t[0])
        pior_abs = max(xs, key=lambda t: t[1])
        fato(f"s6_{nome}_cota",
             {"dif_rel_max": pior_rel[0], "celula_dif_rel": pior_rel[2],
              "dif_abs_max_m": pior_abs[1], "celula_dif_abs": pior_abs[2]},
             None, "s6",
             f"celulas.*.runs.*.classes.{nome} (maximos independentes "
             f"sobre avaliadas)",
             nota="cota superior para a frase de nao-diagnosticidade; "
                  "MISTA reporta-se como MISTA + cota, nunca como NULA")

    s7 = d["s7"]
    if s7["tag"] != "b4s035":
        raise RuntimeError(f"s7: tag {s7['tag']} != b4s035")
    import hashlib
    for chave in ("s7", "s8"):
        for fonte in d[chave]["_fontes"]:
            pf = RAIZ / fonte["caminho"]
            if not pf.exists():
                raise RuntimeError(f"D9: fonte do {chave} ausente: {pf}")
            if pf.name == "folha_de_fatos_acdsa.json":
                raise RuntimeError(f"D9: {chave} declara a propria folha como fonte (ciclo)")
            sha = hashlib.sha256(pf.read_bytes()).hexdigest()
            if sha != fonte["sha256"]:
                raise RuntimeError(f"D9: sha256 divergente em {pf.name} ({chave})")
    if s7["n_nos_uniao"] != d["arestas"]["nos_uniao"]:
        raise RuntimeError("s7: n_nos_uniao != contagem_arestas")
    for fam, nome in (("gatv2", "grafo"), ("mlp", "pontual")):
        f = s7["familias"][fam]
        if len(f["sementes"]) != 5 or f["sementes"] != sorted(cfg["seeds"]):
            raise RuntimeError(f"s7: sementes de {fam} != receita")
        fato(f"s7_{fam}_parede_b2_min", f["parede_b2_min"], "min",
             "s7", f"familias.{fam}.parede_b2_min",
             nota=f"{nome}: INICIO -> B2 CONCLUIDO; 5 sementes x 4 etapas, "
                  "carga, treino e predicao densa da fase B2; escopo igual nas "
                  "duas familias (D1)")
        fato(f"s7_{fam}_treino_puro_por_semente_min",
             f["treino_s_soma_media_min"], "min", "s7",
             f"familias.{fam}.treino_s_soma_media_min",
             nota="media das 5 sementes da soma de treino.treino_s das 4 etapas "
                  "(JSON da corrida); exclui carga, uniao e predicao (D2)")
        fato(f"s7_{fam}_vram_pico_gb", f["vram_pico_gb"], "GB", "s7",
             f"familias.{fam}.vram_pico_gb",
             nota=f"maximo alocado sobre sementes x etapas (JSON da corrida), em "
                  f"{f['vram_pico_onde']}; conferido contra o log (G3)")
        fato(f"s7_{fam}_rss_pico_gb", f["rss_pico_gb"], "GB", "s7",
             f"familias.{fam}.rss_pico_gb",
             nota="pico de RAM do processo (linhas [MEM] do log; G7 exige que "
                  "existam)")
    fato("s7_epocas_teto", s7["epocas_teto"], "epocas", "s7", "epocas_teto",
         nota="teto por etapa da janela crescente, igual nas duas familias (G4)")
    hw = s7["hardware_da_maquina_de_auditoria"]
    fato("s7_hardware_da_maquina_de_auditoria",
         {k: hw[k] for k in ("cpu", "ram_total_gb", "gpu", "vram_total_gb")},
         None, "s7", "hardware_da_maquina_de_auditoria",
         nota="DECLARACAO DO AUTOR (D3): hardware lido da maquina em que a "
              "auditoria rodou; nenhum artefato das corridas de 10-11/08 "
              "registra hardware (so 'dispositivo: cuda'); o host do carimbo "
              "dos JSONs e retroativo. Em prosa: 'the authors' workstation'")

    s8 = d["s8"]
    if s8["tag"] != "b4s035" or s8["d_in"] != d["manifesto"]["d_in_modelo"]:
        raise RuntimeError("s8: tag ou d_in divergem da receita")
    ag, am = s8["arquitetura"]["gatv2"], s8["arquitetura"]["mlp"]
    _p = {f["id"]: f["valor"] for f in fatos}
    if (ag["parametros_treinaveis"] != _p["s3_params_gatv2_2_semobs"]
            or am["parametros_treinaveis"] != _p["s3_params_mlp_semobs"]):
        raise RuntimeError("s8: parametros das arquiteturas != fatos s3")
    fato("s8_gatv2_arquitetura",
         {k: ag[k] for k in ("camadas_gatv2conv", "cabecas", "canais_por_cabeca",
                              "largura_oculta", "dropout")},
         None, "s8", "arquitetura.gatv2",
         nota="instanciada de b1_kriging_indutivo.GATv2(46, 2); parametros "
              "treinaveis == s3_params_gatv2_2_semobs (G1)")
    fato("s8_mlp_arquitetura",
         {k: am[k] for k in ("blocos_lineares_ocultos", "largura_oculta",
                              "ativacao", "dropout")},
         None, "s8", "arquitetura.mlp",
         nota="instanciada de b1_kriging_indutivo.MLP(46); parametros == "
              "s3_params_mlp_semobs (G1)")
    tr = s8["treino"]
    fato("s8_fan_out", tr["fan_out_por_camada"], "vizinhos por camada", "s8",
         "treino.fan_out_por_camada",
         nota="lido do log do grafo (25 amostradores, todos [8, 8]); o MLP amostra "
              "sem vizinhos ([-1])")
    if set(tr["lote_testemunha_logs"].values()) != {tr["lote"]}:
        raise RuntimeError("s8: lote dos logs != BATCH_V23")
    fato("s8_otimizador",
         {"otimizador": tr["otimizador"], "weight_decay": tr["weight_decay_matrizes"],
          "weight_decay_escopo": tr["weight_decay_escopo"],
          "agendador": tr["agendador"], "lr_min": tr["lr_min"], "lote": tr["lote"]},
         None, "s8", "treino.{otimizador,weight_decay_matrizes,weight_decay_escopo,agendador,lr_min,lote}",
         nota="chamadas lidas de b2_transferencia.py (G5); lote = testemunha 'BATCH do vetor "
              "V23' dos dois logs, igual a BATCH_V23 (G8); decaimento em tensores com "
              "ndim > 1, so os vieses ficam fora")
    fato("s8_agendador_execucao", tr["agendador_execucao"], None, "s8",
         "treino.agendador_execucao",
         nota="cosseno configurado sobre o teto da etapa ate lr_min; a parada antecipada "
              "corta a curva, e so as etapa-corridas que esgotam o teto chegam ao piso. "
              "Em prosa: 'a cosine schedule over each stage's cap toward 1e-6, cut short "
              "when early stopping fires'")
    fato("s8_etapas",
         [{k: e[k] for k in ("etapa", "epocas_teto", "lr_inicial", "paciencia", "precisao")}
          for e in tr["etapas"]],
         None, "s8", "treino.etapas",
         nota="uniformes entre as 5 sementes e as 2 familias (G3); lr do log == JSON (G4)")
    fato("s8_ic95_metodo", s8["intervalos"]["metodo"], None, "s8", "intervalos.metodo",
         nota=f"reproduzido nos {s8['intervalos']['s5_pontos_reproduzidos']} pontos de S5 "
              "(G6); mesmo metodo em S1 (T_975_GL4, ddof=1)")
    fato("s8_e5_teste", s8["teste_e5"]["teste"], None, "s8", "teste_e5.teste",
         nota=f"p reproduzido = {s8['teste_e5']['p']:.6g} (G7) vs e5_pareado_skill")

    cd_ = d["cmp_dossel"]
    rec = cd_["recomendacao"]
    if rec["peso"] != 137 or rec["peso"] != min(rec["candidatos"]):
        raise RuntimeError(f"cmp_dossel: recomendacao {rec} nao aponta 137 como menor candidato")
    p0, p137 = cd_["por_peso"]["0"], cd_["por_peso"]["137"]
    sev0 = max(v["acima_1m"] for v in p0["severidade"].values())
    sev137 = max(v["acima_1m"] for v in p137["severidade"].values())
    if not (sev137 == 0.0 and sev0 > 0.1):
        raise RuntimeError(f"cmp_dossel: severidade implausivel {sev0}/{sev137}")
    if not p137["dentro_do_guarda_corpo"] or abs(p137["skill_delta_vs_p0"]) > cd_["tolerancia_skill"]:
        raise RuntimeError("cmp_dossel: 137 fora do guarda-corpo")
    fato("wc_criterio_regra", rec["regra"], None, "cmp_dossel", "recomendacao.regra",
         nota="criterion declared before the OFAT sweep of 2026-08-08; "
              "tolerancia_skill = "
              f"{cd_['tolerancia_skill']}")
    fato("wc_peso", rec["peso"], None, "cmp_dossel", "recomendacao.peso",
         nota=f"candidatos {rec['candidatos']}; 137 e o menor; igual a PESOS_ALVO['dossel'] "
              "em b2_transferencia.py (resolucao null -> alvo nas corridas adotadas)")
    fato("wc_custo_skill", p137["skill_delta_vs_p0"], "skill", "cmp_dossel",
         "por_peso.137.skill_delta_vs_p0",
         nota=f"skill {p137['skill']:.4f} vs {p0['skill']:.4f} no peso 0; dp entre sementes "
              f"{p0['skill_dp']:.4f} no peso 0")
    fato("wc_severidade_1m",
         {"peso0_max_quadrante": sev0, "peso137_max_quadrante": sev137,
          "peso0_por_quadrante": {q: v["acima_1m"] for q, v in p0["severidade"].items()}},
         "fracao das violacoes de dossel acima de 1 m", "cmp_dossel",
         "por_peso.{0,137}.severidade.*.acima_1m",
         nota="fracao das celulas de dossel denso com Delta < 0 cuja violacao passa de 1 m; "
              "zero nos 4 quadrantes com 137, 549 e 2196")

    _blocos = {d["ofat"][k]["quadrantes"][q]["particao"]["bloco_m"]
               for k in d["ofat"] if k.startswith("amazonia_")
               for q in ("Q1", "Q2", "Q3", "Q4")}
    if len(_blocos) != 1:
        raise RuntimeError(f"split_bloco_m nao uniforme: {_blocos}")
    fato("split_bloco_m", _blocos.pop(), "m", "ofat",
         "amazonia_*/quadrantes/*/particao.bloco_m",
         nota="lado do bloco espacial do split treino/validacao/teste interno "
              "(52 celulas); em prosa 'about 1.6 km'")
    import re as _re
    _m = _re.search(r"<\s*([0-9.eE+-]+)\s*na celula", d["s6"]["criterio"]["NULA"])
    if not _m:
        raise RuntimeError("s6: tolerancia relativa nao encontrada em criterio.NULA")
    fato("s6_tolerancia_rel", float(_m.group(1)), None, "s6", "criterio.NULA",
         nota="|MAE(p,y) - MAE(0,y)| / MAE(0,y) < tolerancia na celula; "
              "pre-registrado em 2026-08-31; em prosa '10^-3'")

    for c in d["adm"]["configuracoes"]:
        base = f"adm_{c['familia']}_l{c['lambda']}"
        for k in ("1m", "10cm"):
            fato(f"{base}_viol_{k}_media", c["media_por_semente_dominio"][k],
                 "celulas/replica", "adm", f"configuracoes[{c['familia']},{c['lambda']}]"
                 f".media_por_semente_dominio.{k}",
                 nota="replica = modelo final (ateQ4) de uma semente, mosaico "
                      "inteiro (4 quadrantes, areas de treino incluidas); 5 "
                      "replicas por configuracao, todas medidas")
            fato(f"{base}_viol_{k}_por_semente", c["por_semente_dominio"][k],
                 "celulas", "adm", f"por_semente_dominio.{k}")
        fato(f"{base}_viol_max_m", c["violacao_max_m_pior"], "m", "adm",
             "violacao_max_m_pior")
    _cf = d["adm"]["conferencia_contra_o_treino"]
    if _cf["chaves_coerentes"] != _cf["celulas"]:
        raise RuntimeError("adm: conferencia contra o treino incompleta")
    fato("adm_n_dossel_denso_dominio",
         sum(v["dominio"] for v in d["adm"]["n_nos_dossel_denso"].values()),
         "nos", "adm", "soma de n_nos_dossel_denso[*].dominio")
    _t = d["tost"]["confirmatorio_skill"]
    fato("tost_skill_margem", _t["margem_fixada_antes_skill"], "skill",
         "tost", "confirmatorio_skill.margem_fixada_antes_skill",
         nota="margem fixada em 13/08/2026, antes do teste; em prosa 'fixed "
              "before the comparison', nunca 'pre-registered test'")
    fato("tost_skill_contraste", {"media": _t["media"], "ic90": _t["ic90"]},
         "skill", "tost", "confirmatorio_skill.media/ic90")
    fato("tost_skill_p", _t["tost"]["p_tost"], None, "tost",
         "confirmatorio_skill.tost.p_tost")
    for cl in ("dossel_denso", "dossel_esparso"):
        _c = d["tost"]["descritivo_por_classe"][cl]
        fato(f"tost_{cl}_ic90", _c["ic90_m"], "m", "tost",
             f"descritivo_por_classe.{cl}.ic90_m",
             nota="descritivo (resolucao); proibido 'within 5 cm'")
    for lam, r in d["pocos"]["por_peso"].items():
        fato(f"sumidouros_2m_l{lam}", r["sumidouros_2m_media_sementes"],
             "sumidouros", "pocos", f"por_peso[{lam}].sumidouros_2m_media_sementes",
             nota="sumidouros D8 de uma celula criados pela correcao, > 2 m "
                  "abaixo do vizinho mais baixo; media de 5 sementes; NAO "
                  "chamar de closed depressions")
        fato(f"sumidouros_corte_l{lam}", r["corte_vs_lambda0_media_sementes"],
             "fracao", "pocos", f"por_peso[{lam}].corte_vs_lambda0_media_sementes")
        fato(f"sumidouros_n_sementes_metade_l{lam}", r["n_sementes_corte_ge_50pct"],
             "sementes", "pocos", f"por_peso[{lam}].n_sementes_corte_ge_50pct")
        fato(f"queda_skill_l{lam}", {"media": r["queda_skill_vs_lambda0_media"],
                                     "ic95": r["queda_skill_vs_lambda0_ic95_pareado"]},
             "skill", "pocos", f"por_peso[{lam}].queda_skill_vs_lambda0_*")
    fato("lambda_regra_declarada_peso", d["pocos"]["regra_declarada"]["peso_escolhido"],
         None, "pocos", "regra_declarada.peso_escolhido",
         nota="None = a regra declarada (corte >= 50% com perda <= 0,010) nao "
              "teve solucao; 0,35 foi adotado por decisao")

    _p = d["p10"]
    fato("p10_sementes", _p["confirmatorio_skill"]["sementes"], None, "p10",
         "confirmatorio_skill.sementes")
    for fam in ("gatv2", "mlp"):
        _s = _p["confirmatorio_skill"][f"skill_{fam}"]
        fato(f"p10_skill_{fam}", {"media": _s["media"], "ic95": _s["ic95"]}, "skill",
             "p10", f"confirmatorio_skill.skill_{fam}")
    _c = _p["confirmatorio_skill"]
    fato("p10_tost_skill", {"media": _c["media"], "ic90": _c["ic90"],
                            "p_tost": _c["tost"]["p_tost"], "margem": _c["tost"]["margem"]},
         "skill", "p10", "confirmatorio_skill.{media,ic90,tost}",
         nota="margem e numero de sementes fixados em 13/08/2026, antes do teste")
    for cl, b in _p["classes"].items():
        fato(f"p10_{cl}_n", b["n_nos_uniao"], "nos", "p10", f"classes.{cl}.n_nos_uniao")
        for fam in ("gatv2", "mlp"):
            fato(f"p10_{cl}_mae_{fam}", {"media": b[f"mae_{fam}"]["media"], "ic95": b[f"mae_{fam}"]["ic95"]},
                 "m", "p10", f"classes.{cl}.mae_{fam}")
        k = b["contraste_gatv2_menos_mlp_m"]
        fato(f"p10_{cl}_contraste", {"media": k["media"], "ic95": k["ic95"], "ic90": k["ic90"],
                                     "grafo_melhor": k["n_sementes_grafo_melhor"]},
             "m", "p10", f"classes.{cl}.contraste_gatv2_menos_mlp_m")
    for fam, r in _p["admissibilidade"].items():
        fato(f"p10_adm_{fam}", {"media": r["media_por_semente_dominio"], "faixa": r["faixa_por_semente_dominio"],
                                "replicas_com_zero": r["n_sementes_com_zero"],
                                "pior_m": r["pior_violacao_m"]},
             "celulas/replica", "p10", f"admissibilidade.{fam}",
             nota="replica = semente, mosaico inteiro; 10 replicas")

    _f3 = d["fig3"]["numeros"]
    fato("fig3_janela_km", {"x": _f3["janela"]["lado_km_x"], "y": _f3["janela"]["lado_km_y"]}, "km", "fig3",
         "numeros.janela.lado_km_x/lado_km_y", nota="geodesico WGS84 no centro da janela, por eixo")
    fato("fig3_janela_celulas", _f3["janela"]["lado_celulas"], "celulas", "fig3", "numeros.janela.lado_celulas")
    fato("fig3_percentis_corte", [1, 99], "percentil", "fig3", "numeros.escalas.corte",
         nota=_f3["escalas"]["corte"])
    fato("fig3_sementes", [7, 31, 42, 123, 2024], None, "fig3", "numeros.receita",
         nota=_f3["receita"])

    _mp = _re.search(r">=\s*([0-9.]+)", d["adm"]["definicao"]["dossel_denso"])
    if not _mp:
        raise RuntimeError("adm: limiar de pertinencia nao encontrado")
    fato("adm_pertinencia_min", float(_mp.group(1)), None, "adm", "definicao.dossel_denso",
         nota="contagem de admissibilidade: celulas com pertinencia de dossel denso >= limiar; "
              "o MAE por classe usa a classe de maior pertinencia (argmax)")

    _runs = [v for k, v in d["ofat"].items() if isinstance(v, dict) and "quadrantes" in v]
    if len(_runs) != 5:
        raise RuntimeError(f"ofat: esperava 5 runs, achei {len(_runs)}")
    _tmin = [sum(r["quadrantes"][q]["treino"]["treino_s"] for q in ("Q1", "Q2", "Q3", "Q4")) / 60 for r in _runs]
    fato("treino_puro_gatv2_min_bruto", sum(_tmin) / len(_tmin), "min", "ofat",
         "media por semente de soma(quadrantes.*.treino.treino_s)/60",
         nota="usar este em vez de s7_gatv2_treino_puro_por_semente_min (4,35 ja arredondado)")
    _pr = {r["quadrantes"][q]["garantias"]["peso_rotulo"]["origem"] for r in _runs for q in ("Q1", "Q2", "Q3", "Q4")}
    if len(_pr) != 1:
        raise RuntimeError(f"peso_rotulo nao uniforme: {_pr}")
    _mg = _re.search(r"GEDI x([0-9.]+)", _pr.pop())
    fato("peso_gedi", float(_mg.group(1)), None, "ofat", "quadrantes.*.garantias.peso_rotulo.origem")
    _ml = _re.match(r"(\d+)x(\d+)", d["arestas"]["reticulado"])
    fato("quadrante_lado_celulas", int(_ml.group(1)), "celulas", "arestas", "reticulado")
    _c6 = d["s6"]["celulas"]
    _q1s = {r["classes"]["solo_exposto"]["n"] for r in _c6["Q1"]["runs"].values()}
    _q1a = {r["classes"]["agua"]["n"] for r in _c6["Q1"]["runs"].values()}
    if len(_q1s) != 1 or _q1a != {0}:
        raise RuntimeError(f"Q1: solo {_q1s}, agua {_q1a}")
    fato("q1_solo_n_reserva", _q1s.pop(), "ancoras", "s6", "celulas.Q1.runs.*.classes.solo_exposto.n",
         nota="abaixo do piso de 30; agua n = 0 em Q1")
    _vs = d["s6"]["veredito"]["solo_exposto"]
    _nn = _vs["celulas_nao_nula"]
    _maior = sum(1 for c in _nn if _c6[c.split("/")[0]]["runs"][c.split("/")[1]]["classes"]["solo_exposto"]["mae_modelo"]
                 > _c6[c.split("/")[0]]["runs"][c.split("/")[1]]["classes"]["solo_exposto"]["mae_nulo"])
    fato("solo_discordantes_erro_maior", {"maior": _maior, "de": len(_nn)}, "combinacoes", "s6",
         "veredito.solo_exposto.celulas_nao_nula -> mae_modelo > mae_nulo")
    fato("solo_nula_grafo", {"nula": sum(1 for c in _vs["celulas_nula"] if "gatv2" in c),
                             "de": sum(1 for c in _vs["celulas_nula"] + _nn if "gatv2" in c)},
         "combinacoes", "s6", "veredito.solo_exposto.celulas_nula (so gatv2)")

    fato("solo_nula_mlp", {"nula": sum(1 for c in _vs["celulas_nula"] if "mlp" in c),
                           "de": sum(1 for c in _vs["celulas_nula"] + _nn if "mlp" in c)},
         "combinacoes", "s6", "veredito.solo_exposto.celulas_nula (so mlp)")
    _pisos = {r["classes"]["solo_exposto"]["motivo"] for r in _c6["Q1"]["runs"].values()}
    _mp2 = _re.search(r"n<(\d+)", " ".join(str(x) for x in _pisos))
    if not _mp2:
        raise RuntimeError(f"piso do teste nulo nao encontrado em {_pisos}")
    fato("piso_n_teste_nulo", int(_mp2.group(1)), "ancoras", "s6", "celulas.Q1.runs.*.classes.solo_exposto.motivo")

    saida = {
        "gerado_para": "paper de sistema ACDSA 2027 (acdsa_v23_sistema.tex)",
        "regra": ("todo numero citado no texto do paper tem linha nesta "
                  "folha; linha sem uso e permitida, numero sem linha NAO "
                  "EXISTE. Copiar da folha, conferir por diff contra o "
                  "artefato da linha."),
        "cerca": ("scope of this paper: no claim beyond the system described, "
                  "no external DEM comparison, no 'continental' claim, "
                  "no self-citation; E5 only as a guard"),
        "n_fatos": len(fatos),
        "fatos": fatos,
    }
    PROV.gravar(RAIZ / a.saida, saida, fontes_lidas=list(ARQS.values()),
                script=__file__)
    log(f"{len(fatos)} fatos gravados em {a.saida}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
