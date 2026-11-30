# Graph Attention for Terrain Correction Under Dense Amazon Canopy on a 51.8-Million-Node Graph

Code and records for the paper by Luis Felipe Comodo Seelig and Ronaldo Moreira Salles, published in the proceedings
of the International Conference on Artificial Intelligence, Computer, Data Sciences and Applications (ACDSA 2027,
IEEE).

Repository: https://github.com/D0mP3dr0/graph-attention-for-terrain-correction-under-dense-amazon-canopy-on-a-51-8-million-node-graph

The repository holds the code that produces every number in the paper and the JSON records that code reads and
writes. The central piece is the fact sheet, `audit/folha_de_fatos_acdsa.py`, and its output
`audit/folha_de_fatos_acdsa.json`: every number quoted in the text has one line in the fact sheet, pointing to a
stamped record and a field. Every record carries a provenance stamp (`_proveniencia`: script, sha256 of the
script, library versions) and the list of files it read (`_fontes`, with their sha256). Rasters, dense predictions
and checkpoints are not distributed here; they are listed with their sha256 in `manifest/data_manifest.csv` and
are available on request.

## Layout

- `audit/` is the working root of the experiment; every script resolves its inputs relative to its own folder,
  so the relative layout is kept as it was run.
  - `folha_de_fatos_acdsa.py`, `proveniencia.py`: fact sheet and provenance stamp.
  - `auditar_*.py`, `comparar_*.py`, `contar_arestas.py`, `geometria_celula.py`, `manifesto_features.py`,
    `poco_herdado_ou_criado.py`: the audit scripts, each next to the record it writes (`*.json`).
  - `b2_transferencia.py` (training on the growing window of quadrants), `b1_kriging_indutivo.py` (model classes),
    `vetor_v23.py`, `superficie_v23.py`, `grade_v23.py`, `metricas_v23.py`, `regime.py`, `topo_v23.py`,
    `raiox_geomorfologico.py`: the training and inference code that wrote `results/` and the dense surfaces.
  - `results/`: the training records read by the audits (adopted recipe, the MLP baseline, the extra seeds
    100-500, the smoothness and canopy-weight sweeps, the observation-channel run, the B1-era references).
  - `logs/`: the two training logs of the adopted recipe, parsed by S7 and S8.
  - `ACDSA_latex/camera_ready_2026-10/fig/`: generators of Figs. 1-3, shared style, the `figN_numeros.json`
    sidecars (every drawn value with the digest of its source) and the PDFs.
  - `extract_e5_block.py`: writes the excerpt `auditar_e2_e5.json` (see PROVENANCE.md).
- `manifest/data_manifest.csv`: data files read by the scripts and not distributed, with sha256.
- `PROVENANCE.md`, `SHA256SUMS`, `CODE_AST_SHA256`, `PAYLOAD_SHA256`, `verify_code.py`, `verify_payload.py`.

## What was changed for publication, and how to check it

Comments were removed from the Python sources, notes in the JSON records were translated into English, and local
paths and machine names were neutralised. Nothing executable and no number changed, and this can be checked:

    sha256sum -c SHA256SUMS          # every file as published
    python3.11 verify_code.py        # code identical to the original scripts (syntax-tree digest)
    python3.11 verify_payload.py     # numbers, keys and structure identical to the original records

`PROVENANCE.md` lists, for every file, the sha256 of the original and of the published copy and the check that
applies. Digests recorded inside the records (`sha256_script`, `_fontes`) refer to the original files.

## Re-running

Requires Python 3.11 with numpy 2.4, scipy 1.17, pandas 2.3 and matplotlib 3.10; the training and inference code
also needs torch 2.10 (CUDA) and torch_geometric 2.8, and Fig. 3 needs pyproj. The versions used are recorded in
every `_proveniencia.versoes`.

These scripts run from the contents of this repository alone (run them from `audit/`; pass `--saida <file>` to
avoid overwriting the published record) and reproduce the published values:
`auditar_geometria_reserva.py`, `auditar_regime_reserva.py`, `auditar_hiperparametros_s8.py`,
`comparar_ofat_dossel.py`, `auditar_pocos_lambda.py`, `auditar_equivalencia_tost.py`, `geometria_celula.py`, `auditar_recursos_s7.py` (its hardware
block describes the machine it runs on) and the figure generators `ACDSA_latex/camera_ready_2026-10/fig/gerar_fig1_cr.py` and `gerar_fig2_cr.py`.

Two kinds of script do not complete from this repository alone:

- Scripts that read rasters, dense predictions or checkpoints (`b2_transferencia.py`, `superficie_v23.py`,
  `manifesto_features.py`, `contar_arestas.py`, `poco_herdado_ou_criado.py`, `auditar_paridade_capacidade.py`,
  `auditar_predicao_nula.py`, `auditar_regime_congelado.py`, `auditar_admissibilidade_exata.py`,
  `auditar_ponto_adotado_10s.py`, `gerar_fig3_mapa.py`). Their inputs are listed in `manifest/data_manifest.csv`;
  set `V23_LATDIR`, `V23_RAIZ` and `V23_GRAFOS` to the data folders.
- Scripts with guards that compare digests or text of files that are not distributed or that changed bytes on
  publication. The fact sheet re-checks the sha256 of every file that S7 and S8 declare to have read (guard D9),
  and those digests refer to the original files. `auditar_tradeoff_suavidade_x1.py` subsets
  `auditar_tradeoff_suavidade.json`, a record of a wider sweep that is not distributed. For these, the
  published records and `verify_payload.py` are the check.

## Licence and citation

MIT licence; see `LICENSE`. Citation metadata is in `CITATION.cff`.
