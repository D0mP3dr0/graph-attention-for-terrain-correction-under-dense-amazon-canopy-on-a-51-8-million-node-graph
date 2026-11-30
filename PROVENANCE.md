# Provenance

This file lists the SHA-256 of every file in the repository next to the SHA-256 of the copy in the authors'
working tree, and states what differs between the two. `SHA256SUMS` carries the published digests in the
format read by `sha256sum -c`.

## What differs from the working tree

- **Python sources.** Comments and docstrings were removed and a short English module docstring was added.
  A few string literals of four or more words (log messages, help texts and notes written into the records)
  were reworded in English; local data directories were replaced by neutral paths under `DATA_ROOT/`
  (each can be overridden by the environment variable read next to it: `V23_LATDIR`, `V23_RAIZ`,
  `V23_GRAFOS`); one variable and one constant were renamed with the neutral prefix `INTERNAL_`. The
  executable code is otherwise unchanged: `verify_code.py` recomputes the digest of each script's syntax tree
  with those parts masked and compares it with the digest of the original, listed in `CODE_AST_SHA256` and in
  the last column below.
- **Redacted constant.** Constants of a disabled option (airborne-reference transect centroids) are redacted;
  the option is off in every run reported. In `audit/b2_transferencia.py` the constant
  `INTERNAL_REDACTED_TRANSECT_CENTROIDS` holds an empty tuple; `verify_code.py` masks the value assigned to any
  name starting with `INTERNAL_REDACTED_`, and only that value.
- **JSON records.** Free-text notes were translated into English; local data paths were replaced by neutral
  paths under `DATA_ROOT/`; the machine name in the provenance stamps (`host`, `host_carimbo`) was replaced
  by `workstation`; one key was renamed with the prefix `INTERNAL_`. No number, boolean, other key, structure,
  short label, identifier, relative data path or sha256 changed: `verify_payload.py` recomputes the payload
  digest of each record and compares it with the digest of the original, listed in `PAYLOAD_SHA256` and in the
  last column below. Records marked byte-identical had nothing to translate.
- **Text kept in the original language.** Three pieces of prose were left exactly as written because a
  script or a recorded digest depends on them:
  audit/auditar_tradeoff_suavidade_x1.json: `pontos` (the notes inside it are covered by `sha256_pontos_recorte`);
  audit/auditar_e2_e5.json: `e5_guarda_g2.papel` (the fact sheet checks this text);
  audit/auditar_predicao_nula.json: `criterio.NULA` (the fact sheet reads the tolerance from this text);
  the two training logs under `audit/logs/` are byte-identical (S7 and S8 parse them).
  The note inside `pontos` of `auditar_tradeoff_suavidade_x1.json` reads, in English: "fraction of the 20
  cells (quadrant x seed) with an admissibility witness actually recorded; a zero violation outside this
  coverage is an absence of measurement, not physical conformity". The exact recount
  (`auditar_admissibilidade_exata.json`) later showed that a coverage below 1 marked a measurement equal to
  zero, not a missing measurement; the fact sheet says so in the notes of the `s5_*_cobertura_testemunha` facts.
- **`audit/auditar_e2_e5.json` is an excerpt.** The full record written by `auditar_e2_e5.py` holds a second
  block that belongs to a separate analysis outside the scope of this paper. `audit/extract_e5_block.py` kept
  the provenance stamp, the `e5_guarda_g2` block unchanged and the two `_fontes` entries that block reads, and
  recorded the sha256 of the full record (`1851e27769f646127b5e6a7716a0dd6e96fa13142faf418ab6b8b1d653fa3871`) under `_extract`. `auditar_e2_e5.py` is not distributed.
  The "original" column below for this record is the excerpt before translation.
- **CSV file** written for this package: `manifest/data_manifest.csv`.

Because the bytes of the scripts and of the translated records changed, a `sha256_script` recorded inside a
stamp, a `sha256` in a `_fontes` list, the truncated digests in the `figN_numeros.json` sidecars, and the
digests that the fact sheet (D9) and S8 assert on other files all refer to the ORIGINAL files; the second
column below gives those.

## Every file

| file | sha256 of the original | sha256 published here | check |
|---|---|---|---|
| `.gitattributes` | n/a (written for this package) | `228a562cf32d161f89df10a08b31e61a33671aedf942ad36dd0f27a3153ea989` | new file |
| `CITATION.cff` | n/a (written for this package) | `08666182cb4a82b98b5398dc1352370d8ceb19759821834fa297fb2f7854ba92` | new file |
| `LICENSE` | n/a (written for this package) | `01c48ede86b2049553698a5d8d945654451833ded27587f79d6b849e9b304b3b` | new file |
| `README.md` | n/a (written for this package) | `4e29d4c8e7a05ddca77114b2e118307c5950f700cf535a089c5c5e7eafb24b48` | new file |
| `audit/ACDSA_latex/camera_ready_2026-10/fig/estilo_acdsa.py` | `245d8431dd97f4dd5acbc117e58ab5d1e93a75074e6ea7adf3aa8d16b92f4ac3` | `17f8451e87cfe26bc35cc2b5765eaaa7c7804d2b0a921c4ffb2a376ecc235b0b` | code digest `219707ca20a491f00fdc56746e0586d384fe8665b4cb2dea6bc34801dd7ecb7f` |
| `audit/ACDSA_latex/camera_ready_2026-10/fig/fig1.pdf` | `504f30b654262bf793c512d52963022f51f5bbe8ebb72dda5b35cc087e6c6655` | `504f30b654262bf793c512d52963022f51f5bbe8ebb72dda5b35cc087e6c6655` | byte-identical |
| `audit/ACDSA_latex/camera_ready_2026-10/fig/fig1_numeros.json` | `a19a0283eea26cad7b5e2ef98691aba7a6f38a54b271ad598c4e3a01ec04cb7c` | `a19a0283eea26cad7b5e2ef98691aba7a6f38a54b271ad598c4e3a01ec04cb7c` | byte-identical |
| `audit/ACDSA_latex/camera_ready_2026-10/fig/fig2.pdf` | `2552226d2b8bf5ab4d3a0698fab284cede606150636574c703250d6bdcdb609c` | `2552226d2b8bf5ab4d3a0698fab284cede606150636574c703250d6bdcdb609c` | byte-identical |
| `audit/ACDSA_latex/camera_ready_2026-10/fig/fig2_numeros.json` | `705d7e0d20843333272060b91d14e51d90753a95242c3a8fa76ba7bd58f1cd09` | `d68fb2edada962fc517c7d50f3a3db8f383db04813ba0b3c30f7076f883abadd` | payload digest `51276546655090036339577daf0be38e2594f0c48932ab3f78be2b6e2031c6e1` |
| `audit/ACDSA_latex/camera_ready_2026-10/fig/fig3.pdf` | `4c502272cfdf6f5cbf61c54fae6f5f76e34dcbd9524bb06e463be6f0a42bedd1` | `4c502272cfdf6f5cbf61c54fae6f5f76e34dcbd9524bb06e463be6f0a42bedd1` | byte-identical |
| `audit/ACDSA_latex/camera_ready_2026-10/fig/fig3_numeros.json` | `8b9634dd5de93013c5d898f56ee11e84053591aadafab14fb6c9792cfa1173b4` | `4da94bd9614341886d750cf6006cfc394d22686674ee4bc47dab7879ced133fd` | payload digest `6446dbe83a51fc75a758c8def6d76c62a5e0a4c24fbdc5e6fdf7b25aa96944f6` |
| `audit/ACDSA_latex/camera_ready_2026-10/fig/gerar_fig1_cr.py` | `525cde2f6752ff4a4662eebf7ed4c82076955c7794868dc1525b5ea87d208401` | `6958f9fcac25272a9ce69cf661d0098290958c5b0bcdae928cde84cdf3603e6f` | code digest `218187fdf42e887431f29454a74b2c019730226fd3775f8a06eebd07bc6ce3b2` |
| `audit/ACDSA_latex/camera_ready_2026-10/fig/gerar_fig2_cr.py` | `f8aaaf5aed544474c0d77fe106dfc8d6b6a0df6a1881a996a3e75b2b2238bb2c` | `9aa1f80d1c520346dfa619a322807fe333f79afc6fb8f27b4aab8ad45745072c` | code digest `cee1e3aba6171590f466333c383074c8cfc801e308732a8f83f18a31038f0c6e` |
| `audit/ACDSA_latex/camera_ready_2026-10/fig/gerar_fig3_mapa.py` | `aad725bbe868c4d111dcdfaddb05327f242f586fa2ff8dd03519e5b3aa03485f` | `a4ab771d2d800554d996903ce835f342c86d6a0ef6a6bd12ba6c89d8b39fe7bf` | code digest `ea18ccc238293653e0764cf2d003075ff8ebcccf5371ecd8ad194b6505ed036c` |
| `audit/auditar_admissibilidade_exata.json` | `7ae55630f738ec9e78f589229b7cd0ee77a7877bfbdb20c2829f98171012dde1` | `b535ea2f660a084cfca8f0f2f6c70765b40ff6c8eb4a7f86dc7f425806e526f4` | payload digest `a1b68a1cbda870eef4e9170c60b83754467707bbe280bebd277abcd80815a146` |
| `audit/auditar_admissibilidade_exata.py` | `e6cac16998cb1f563908907efa154b4188f5b2693dcaa27d0cc3e37cc9b758f9` | `59107740a90892323cde665d87b34df62cdda6066a99d0ef8c56f22717b4c536` | code digest `b6e9ec4c23285145efdf4965c4bf10d94baf660724d723d1bab1551848b8a061` |
| `audit/auditar_e2_e5.json` | `d44c0c2a29547a4c0395970bb29189721691881b958a3fe482d411167ae55809` | `62d601a49da02a7fe251757311a504439f88a50c87984d79ba625636e6dccdd1` | payload digest `d3130d18ee562c47590518c1a9c89a6de023b793d0076bbdc9a6b0573f7198ac` |
| `audit/auditar_equivalencia_tost.json` | `d7549b72d34f531a0c469da058b0c296d63271958a936ae2f00a57828e80d054` | `f4e4238e571a8a6e693b778d2034f5fd4e415aa9d214c96ff140a34397ceca44` | payload digest `9e7b80af41115a0123adb75b41b368d9a54ca8bf95b95e2c8cbbf06840af573f` |
| `audit/auditar_equivalencia_tost.py` | `e6f2377bd2f2a3769cbfd81f92aa15d704c805a18b47b2570f38a39bae808356` | `5baffe996ce2c784751a5a27fa3ae2a8bb539d2b891f44d27eb24434f5e0dd87` | code digest `4ffc05841f054c4744d771408ca865122386a507cc709c12b2d238356ffe777c` |
| `audit/auditar_geometria_reserva.json` | `a04180c78039f14121157a430f157b0ac75e6de28fe71d4fe6ce76cd868fd282` | `cb6156e03ba0fdec8fa4a32540ce3c343cfc38d7a9e340e1fcce079af297d9dc` | payload digest `fc293dbd9ee87ccbd9366759300ff9add410205fc2a2bf909942e3c5bcce31f1` |
| `audit/auditar_geometria_reserva.py` | `26811f222e130583d27b7f5bc059f81da962fdcabab241619843cb75b33acd14` | `fa16d1c923783d8ff5dc212f13a74a8c39f65497b0562a6721abc920755a0662` | code digest `c988097bb9c9c380e953fac969c3a725ed75b5595f97bf78c89f9524958570f1` |
| `audit/auditar_hiperparametros_s8.json` | `736d3d84e0ea8ad2ff6a8883e66beaf9e1eb3196647dd79aa495bae7edcc48a9` | `ebb099c38a302c9b1b3df50bbf99f6baf600f0ad14baa35977a615a2f6eec318` | payload digest `fd6422556a0fdb0224f677de42258917cb8292229a733bc1271410af26fac501` |
| `audit/auditar_hiperparametros_s8.py` | `b74539155e7c7602fbc565be8c6dbb8042f5cd6791b0102c6186afc9f8934c84` | `7c9bc456b6774e06ab2a477275cc1204c5b69cfbda08966806cfbe39a6e7a9b0` | code digest `fee6b67a7dd122fdcc352087e5bc9da8f138d97b3e5bfb87b0d8bb91343c00c2` |
| `audit/auditar_paridade_capacidade.json` | `448bedb643f8dd1355bd06d3fd123a78c904111e6c30ffe6410e2593c207d3a2` | `1a5d0cdbb3b54f7987b629e39e2714865bff0ab6e527d9940f3b9745aa801cc8` | payload digest `c093ea9a1fbe02e7b34bd4ed75974819e78c8130611aa8406b430a4e0f8c8056` |
| `audit/auditar_paridade_capacidade.py` | `313bf2a136cad9ff56840b2377076e4917a47e78572d81678d3d8e8e224c0a4f` | `a24b53d33165a2d1886b036b04b81ad35174c4b3557a6f591b46b9cf1ca284c9` | code digest `5d6042f75d4e1c42385ff61a68de693457a506cd054cb80b280ed7a470465e34` |
| `audit/auditar_pocos_lambda.json` | `1c3ec52aa4e67e92528cdce234976b95410682b3d7056ce96d07c35d3ef60bd0` | `497ac95bc56110940b228296bf3bfc9040a6e690b898a760a685050dd34251e5` | payload digest `e77245642c2929fde4cc9431a2069cb4d1a2b7aa866e16bd0136d93345c5b0df` |
| `audit/auditar_pocos_lambda.py` | `4f2866364315ca8551ec756cbfb51ec8c9ec5c8066ba4a9282831a7b64da4d43` | `0cc5d49059e50e72c313ae7ac99b6d20ff867c01783142ef552659a5a95084fd` | code digest `da881144019a6fb434d3e68aeffde456921172a84803f92dbae3af215327817f` |
| `audit/auditar_ponto_adotado_10s.json` | `dc13e1bd8882b4790896adffadfe54530313ac01c075f7fd2ca53ee2e0023f40` | `fe7592e0c9c52f1ba9900496f6b8e77d94beae829afced34ee36228919cf9b0e` | payload digest `9d89bbdc87864a253de35033060ce146b52ca654713670f1ca44d4f40a275232` |
| `audit/auditar_ponto_adotado_10s.py` | `e9bf9bbdb61bf69adba1a240c060b64645d17fdd23c7389cc9f0655811e60086` | `eca5363a1a2060861e39826d3d0574730bf1991a9282dd8164ca51861abb8158` | code digest `7230533be80f6cc5617b44b85ec77a4d651013b1c9b534d192520f9a02659cd4` |
| `audit/auditar_predicao_nula.json` | `481517e366d770d88cd9754db0b32a3f21b77f42e7f91e73bf13de2859ed8d5f` | `9ce00615a4f23af675137af7a45076c3278e18554fed8f4976c5cd1d79ac3ed6` | payload digest `a5e76d838ae99224314895d767ecb97de6141ec3eba4086514219a9e05acf596` |
| `audit/auditar_predicao_nula.py` | `ef6f0b24561494fd8eee3ff8288f9ff3fc36fdfa07954991f809d008ffb079c3` | `8f2213b355ca210bffbc3302dc35dd2b7eb6d75c39edf6aa975be2dd1d172f63` | code digest `abd0cc0f2de1853819b2ee1580a29ed89d58d5e8dc75865e781ae15af1568518` |
| `audit/auditar_recursos_s7.json` | `93a96efff7bcb49cf1eb05583dfff5f51fd02bbab6dcecb512161f2e8e44e986` | `0e5334440fc9e92319e199ca58a5000853f5f219642da153c6f7badcbbf3560a` | payload digest `b83e71ac79f19d80eaccfa5b6e91a785f2b99a9257daa0ede6e019248c78ddb2` |
| `audit/auditar_recursos_s7.py` | `32daadcc9a3e36be73fec020beba8b1e99882dbcf3db17aa09a00ae054089bbc` | `abdc86121794935da45e3c227a6e6351aa1a82a9119af3200c3fd754b0ea7e92` | code digest `b258a1ecc6963056753e53efd92a4d9c4a1c7f05f5f356e665bf430df1e4dcc0` |
| `audit/auditar_regime_congelado.json` | `3c4170a916101c0d5fe7021fe3855c9ef3a77144e2e9c19f3cab2024c0ae1dd9` | `e9e68914db0cea1f710d33d4c00934ba0e02d616883189210fa9e801f01f71c5` | payload digest `db40f4b101e88b82bfc0ddbb986629f0d65b232ca3dc69313210e1937f08022a` |
| `audit/auditar_regime_congelado.py` | `db912f533757b36bcf1a183cd8be1ca7c4dca0122b4bf47dd0d4ccf438d4f13f` | `e6372acc40b8ef6a559e4e9a416b0b78180d8bf417dfbc0027a64b276666a77f` | code digest `93acab1f0f98ca1a90dbece665c52574bfc11872ed96e170d7d7cfe50654c4fd` |
| `audit/auditar_regime_reserva.json` | `d496d85e000542f04a414dc69bf24fc260b204bd90f54243437ba34fb08c34bd` | `810a3e4580498aaac9d12dc908e33c9e7adcb8b896caad97ae18ed302bac6164` | payload digest `4519c483298c9356dc57de8832e297b47345fc681b8f73c7a945b16cf4d7f243` |
| `audit/auditar_regime_reserva.py` | `e18d9ae333459bc2ad8b4629b0e1d8412558d0b3f1dc0ccec6d1e9a557f6a7e7` | `c58dfb2ad79e82af211e6894981fc31fafd767983bfb9efe592fc211b44edb2b` | code digest `9bd162b38a1402d146af4bfb4588e7af1814ff21dd5f1f32522d59a136e52529` |
| `audit/auditar_tradeoff_suavidade_x1.json` | `366a2d5a4e61de98b73692d3622b06ab7725d771b3d96249ec39886ca066801b` | `2990768fbd27c0ffb6d8d9c0e96f95c474e2def95244f6ba62da618910aa8ff3` | payload digest `e66a8e013dbf916d111fded8bf47038825e4af12f50d047051d05c9443b4850c` |
| `audit/auditar_tradeoff_suavidade_x1.py` | `44c042b12f5304c6865a68b77c7c4b7e1dee127773d67da516671fc1a8dff825` | `1027e3dd11d624d173a1d1225b7415c79f5042f7f3fef269046a032ac3979d6e` | code digest `3dfe40fd34e04d8923fee65a279d9b2e9adfb33cfdd8a7d4ff594483b577e77a` |
| `audit/b1_kriging_indutivo.py` | `823b6a014c572d7696b27988a500b1111fbbc5c09478ed22ad74440330e922ea` | `e0fc4cffc5a62326b644d03215053cb9df108a42c5dd513ad651fd795505b462` | code digest `618600ee9a3755da6ee694e2d3c3cdc67464d90093898a56b89223d6150da4d9` |
| `audit/b2_transferencia.py` | `aad40bb59cc7c5bf57dbc0ac789434fedc029803b97ebe445f48d6a95749d389` | `7b62ad9e787eca26be19415147983c00b660297ba6013b81ef59a15200a4856d` | code digest `994b5aa6aa88cd7734875daf77847c16be889ed722daa3aaae325fb21bcbd7cb` |
| `audit/comparar_ofat_dossel.json` | `3daff51c05232849e6475fbc1dd1635e2368a90b6b9ffb0fd45e34c32f4a9fec` | `5985e1cf3cf228d580b9f80278cc4507dac1eb4da7344a1700063cf4f67e0937` | payload digest `e016fba9da1722707306b50a2a86c3f4f7e9ea1215a647c17d38713f0c81adf9` |
| `audit/comparar_ofat_dossel.py` | `9748e340305b6bac8e176e929de6b8b48bade3c2f5d545a45d28933e47440a17` | `f599903c855b0b50437fcc2141fd4e37dd26605a883444e174e33274ec1c8862` | code digest `e4f47f2b323caf67a91a214356f0a2dec6382f49b1319ef47406369943cb774b` |
| `audit/comparar_ofat_suavidade.py` | `b33d626e6ca23d6afa05877bf6b14e48514d2f2322526e5c594ef0a79dadd43e` | `f61e8236ddb0457a9a283ff71077dbc75f6bb0781e93f46cbc74fa45d955ddd3` | code digest `6b4b9b39e067bfa772c290fd9c2ebf2f49ce962de1f4cc3ea58c78c4c82fe9fc` |
| `audit/comparar_ponto_s035.json` | `8b86c87ada3738d85ce5f369e5dfb74f5bfc0c21626d58a5f9722efb2432fba2` | `b5e56184e94093a40c42a09bfe9f54b4a6613a397e7713ad022ed028e333e1e0` | payload digest `11eecb3a1feff8579b9ce8d7e180e5fff52908e906eb31eac69fe449f45d1f2c` |
| `audit/comparar_suavidade_fina_ba4.json` | `dd860227c347f4b73ae227aef9aaf2348dd875ea7f3bfeb1450fa8e2996d7378` | `7973c33f4ac44dc0d087b1476aae054c1f654f87c592343cd32e00c1753e83fb` | payload digest `dfae2b3195830dfe987a953c9516d7aeec8a5b5f084f8e11a11f6e3691833291` |
| `audit/contagem_arestas.json` | `701a483db07f9c73b2b3fdba3101a29f95f5767498c3110b91c79ae6e92c0f4b` | `3794348525245d1308e4e091a682beb76a432579e62b4e0de1840bc6bfb1ff3a` | payload digest `b74ebbd5f61ea3999f326d6c6a39c8e799a084c7dd400bbcab4ca9fbe3faeea3` |
| `audit/contar_arestas.py` | `323861f742cfccfffd7cce532451a141ea5eb602fd54e95beb3c02b01d79147b` | `dc55cae4be5d4ef2633723527c0c729552b1b82e5317c95bd7c1a20cb6577a50` | code digest `3de45028fb43258a1bb21e878d8a59ee056a8503927cf7e508c666d86602726e` |
| `audit/extract_e5_block.py` | n/a (written for this package) | `6e7dab38c9d4235357c3c18ea4eef9117be8d0a9e4ed3ad9dc4396a6b1e03c6a` | new file (code digest of itself) |
| `audit/folha_de_fatos_acdsa.json` | `cd4fabdd3c43239ee1c62a8ba7beeb9388f376c38342cbbe7a32f9ab810fb56f` | `7524a4217425aad6ae76f4adf7a3d64c1eaa46626c4cf8e54648912d43f79cfa` | payload digest `fc20eee5bc38b56a54d538aeda2a722a11fc74e6ea1a86b01da31c8732baa887` |
| `audit/folha_de_fatos_acdsa.py` | `e5678128989f6300ac385f057e7e40c1ca445f7a6567b6816de7935607609173` | `374fa56982b215f64b6c0c05cacf39cada1f6e87750aae275c87ffff29ba22e5` | code digest `9db18d3d5fa66288ef8ab61e77a3f5b4a0280ed813b6bdbf9c41d8bda190f323` |
| `audit/geometria_celula.json` | `02c116803207b295f88dc230a571e6814b7a872929025c1a5e8d11938a58b0b5` | `f2083999152b78f247cb1029380d78e71dfedd5a3853f344f6d065094bea42e7` | payload digest `a8f31f3eec4ee40896f83f1913d231cbbea7bd0433164d5b12465a385993e355` |
| `audit/geometria_celula.py` | `a415a6d335298918a9c57dfb8798234b7fdcadef73a01e1efe22f4159c0fc6a3` | `ce5e9d5bd1ee636a2130f984cfbb965b2f2f9647fcec52bdf740ad4e8234f817` | code digest `7d33dfa08d484613834ae277b2a7a36e8b6b4cda803d9bab27b4cc49c6d50c38` |
| `audit/grade_v23.py` | `b5765a4047899145075b69dbe856a75421cd363a74e2fbb4426d913368f4d2df` | `8ac65d26416a341f3f4df336fbd48a3537c7dd155abc978ab6b3053c51f3502d` | code digest `6abd497b1a14e05970a753b7ac8dd79c327b9dbfaae8a46f0482a04e81f8649e` |
| `audit/logs/baseline_mlp.log` | `b428a83e3569c698eb0f9728b8cee420d9a3c70f0a7ee23635437a3615313b2b` | `b428a83e3569c698eb0f9728b8cee420d9a3c70f0a7ee23635437a3615313b2b` | byte-identical |
| `audit/logs/ponto_s035.log` | `7a3d0c23d9c1b20208a166dcaf235688c2c409d9f9321da6eb6af31ca7d8086a` | `7a3d0c23d9c1b20208a166dcaf235688c2c409d9f9321da6eb6af31ca7d8086a` | byte-identical |
| `audit/manifesto_features.py` | `2fc3fdd55ee75122e05cd5397cb637e5ae9c3aa51b9b1f2d24655fc907084620` | `ddae70db598f6bd146fad2fbe8cc0073fabe9285cb06aaf4cb15dc359f63cd65` | code digest `77f33e096d5aec88c50b75bb16cf2d0838ecac03a457a968ec2bf509b81633d9` |
| `audit/manifesto_features_46.json` | `b4e33cff9d6dfc4d37b591f6cf87fe5fbdb1396b3dbe37474578be026ab09d44` | `390be5f24fa32d1e7f0af9c2a4cf8bd001aa8d98f6212fd4b478073a64bc55dc` | payload digest `3ffd73b6e052c308e007664559389eb0c3ff4d34cb0b8e1eea074968ad9cfdc1` |
| `audit/metricas_v23.py` | `a210646acc993259138396f4fa2ccb2ebeb15fa5c81162fd1b92da687f354f63` | `c730a9fa42570ecd0b92c070cb75c47658749db088fcf86d90fb8262726df255` | code digest `bd68cc09080423a0418a0a99c6b74406a44c5bf804a1833badc7697e421f195d` |
| `audit/poco_herdado_ou_criado.py` | `ecdc7627b6710cc7ab54cc2ddcf36c18e6ec362eed957f5105ddd8c6b7814d7f` | `89ba92c9a1fb9cfbe47941b852dc78242bcd7ff19866cd6416ca99fca5849eb7` | code digest `9cea3843b8a0eac47b5a37346722d49dfe09d368f127e1dd1e2ffd3bffd9a4e9` |
| `audit/poco_ponto_s035.json` | `0fba1562e16296894ebc62a471142a91d6f7bc3cbb8a1b15fb8bd5a26cca1e7c` | `0fba1562e16296894ebc62a471142a91d6f7bc3cbb8a1b15fb8bd5a26cca1e7c` | byte-identical |
| `audit/poco_suavidade_fina_ba4.json` | `f9a0ffb058a5080a2a4b680daff4e3070a36c938ba66cce529c8e9ae0124ccc5` | `f9a0ffb058a5080a2a4b680daff4e3070a36c938ba66cce529c8e9ae0124ccc5` | byte-identical |
| `audit/proveniencia.py` | `3f5716c109e53039ef1c74c345f5935fed4581278789b690c7993be3a86918fe` | `0df4945ede47bba3f77939a7393c1f4bdc9574fc8a00d89a437ca4a76730a9d2` | code digest `5459b510ab66d00075f42013ef6945d43bf8b6b7ed6da59ba1afda7f53e73ad0` |
| `audit/raiox_geomorfologico.py` | `9b866f3a56d7e91ac7223291c5d4bdae26dadd2b94d4c59a037182b65e7833bd` | `557c6e466b7ad56b19535f200510d3882b049412d7d1dbc1c68ceec9638eb5b0` | code digest `83fef30523ae7b4f91f01a14f5671211fbdc384852b00b117645d7840131f583` |
| `audit/regime.py` | `b7e68338e02c5e4c602f68def091e1e63f0842963d1b4f594f37091156423566` | `2e4211997c1a879207fdf46bca82e22fb4b49667953398ff2e0674073d40dac5` | code digest `6b7f7969eea982bc9158f87f0549cf2f71b8d8ed8195a1d30df2ef9be93281b5` |
| `audit/results/b1_gatv2_bloco_bioma.json` | `559ec358e00c2e3ccd3ddc9eca61c70683e01031600fbded24ceba1cf02b37f2` | `78982610c3185b0cefd4690fe7a1a4d878eb458a91b322a96aca149cf25421fd` | payload digest `3c5b8a864793fbf8d2d09fb24e448532ef0accf1ffa902c9c308e71703f03254` |
| `audit/results/b1_referencia.json` | `29af3815e151796610603c7421e8bd6a67bc021cb263c8c890d690d8210c45b2` | `260a41bc12d0bc29ecb2048ba74d8ac103ca9ac4ad1479c371beb7f97f338466` | payload digest `463edc0e01db5beaaa7c48bfd4c9192879e1f70ce3b739aa3512789490bb35af` |
| `audit/results/baseline_mlp_b4s035.json` | `e70c0d3bf5b7eaeb9760fbfe02811de9e7cb8541bb95524dc20879a6faa2ca84` | `0a3827ec595c75233200701cb827e870cb734057c23f2741aa8f6eddb57ef3b2` | payload digest `66391bfd21407c87b267ca127133bbf1538a59ac404603252f712b00dfbea7f0` |
| `audit/results/baseline_mlp_b4s035_ms2.json` | `d5306b34384d7f44f01743821b7017f1c08e99dd73ad999c1cde10cdd5a17a77` | `ed3ec41f99a7e90812bad0faf613e7561a39cdcddb370eec4d5da13e82019a52` | payload digest `c7c1c0802b2377d1327f9f87eac15a66332fd2212920695c9e84b63d79135e7a` |
| `audit/results/noite_canal_obs_ligado.json` | `f1e12756c10f9ace247526a5524c8261d52e0741c8e9cb71ae3c73e5e8581381` | `bef581eb9bf940261bf9658d4c00ad255c65810b8a760d719357ebe5c355beff` | payload digest `f6001c4f8441945a1ccfb4079649474c1b3a5e9bb41931d8b35295ea2e6094b4` |
| `audit/results/noite_mlp_boost4_suave0.json` | `8c603469372dec8cfbe8438ce8074abcffa299100fc8b77983a6bf09186e10b5` | `02642b04c5a14203a12beee9e22ebb5f99e1217cf2b4baf07bcacfd9d103f882` | payload digest `c9fb712c9773f0752e4b1defeca2c4e669baf3c0fb253d89789a9b6ac811288f` |
| `audit/results/ofat_boost_ba4.json` | `2b16594822059650225e63e6551a3c26039dbcddd8b1bb1986dc7f466e6ec68f` | `b1733c59cfeaf1e441d33d6f5931a339bcd213ba3574c7989fe67fd083425614` | payload digest `3d3bfeebd3009ec95900dddca2590d69544c743fec4dc3d81fdc63a2bccc0294` |
| `audit/results/ofat_dossel_pd0.json` | `3ed34eb4cdb28a7e7d082c3db40bce0866c1e18dbfd7024e19d57feeb2b4ba64` | `5529975272680fb29c3b901669df5bbb05d0ef3d579381dbe7cbeec99e1f4720` | payload digest `4a8d412f765d12527ea2880fdf49fb3f29eff692edada432cd7b6d0b0eaa7a7f` |
| `audit/results/ofat_dossel_pd137.json` | `fccf02b417e0e75ab3f344f74768c69af2515f879537a97ba74606f58f346c05` | `3277a8b6784cb28239e59846d460749e3553ad23c30941f69a2cc74eea5746ad` | payload digest `c0df8e1519a5625fb86040a91d88852c689c6020241deddf9ab1b76bfa6c9dc4` |
| `audit/results/ofat_dossel_pd2196.json` | `90b7085a169f4fa3da57ffd3f8e42c8f667530e81e62ed53ca72075555b5f623` | `635805265c6d0e72d725cf4b85c8903e2c240a92d111c39e1412118e72ea2198` | payload digest `47dccda214fc83778b1aee234612168eaed877df1b1b451e31bd0a801e738c2f` |
| `audit/results/ofat_dossel_pd549.json` | `3bff264a6f893afc6f7b3ba5afbc20a790dc5bf6c59659978f9c43e1fc2103f0` | `721a64e59a64a983bb62ac16321e4ddaa76dc15e88992c0b46b2d46a55fce669` | payload digest `57045b5a07eb0ce5d1ad18196e718edb1195a2ab97be90ad82837fcf54ec679c` |
| `audit/results/ofat_suavfina_b4s025.json` | `1a6fd30f06651f5cf557cb96ba89810719a93baa5a6c7a202c062d99a9d4445b` | `19009b46009b44d63e249e71dd7d56d265fe60aee2b50f9f90aa4bcaca297f22` | payload digest `9495665338ac792172b91548a28d05cf5f89de47a39e665da71d9a7e8c365fbb` |
| `audit/results/ofat_suavfina_b4s035.json` | `345f448bdf52a29ed2f43706724746131cf370b845ad5811b7f83e67938b0bc8` | `01e0cd1fb18af802e0c930cd5bc641a8d4a3813ba767216f6fbc3bebe335516b` | payload digest `a93d274916b3be8f9b0eea4424950ba26525a5d162f12ddb709c240057c104f2` |
| `audit/results/ofat_suavfina_b4s035_ms2.json` | `5e69d3bf9515f56b68f0c62c665bcf043a3d921a6811a63f387c33e3617c6015` | `9879c6a52f7ee9d554fed8794551edf5bb8a7ec9c77fccc1ae4b20fe2f1e63ca` | payload digest `cae8d5a0e531dc05286e15f775f95dd335c7ee177779a0cc842da72a9c4f4f08` |
| `audit/results/ofat_suavfina_b4s05.json` | `07b60dd10a590910b5095782e49144223a5fb61cdceca16026ecbe120b0765a3` | `e7681064c2e124a2fb0d9e4212e447eef6421fe2a37eef41cd52f283f69684ba` | payload digest `7f99f88daeec5f60f4679153842035c64d4fda10ab3ba88adc873b06f1b063fb` |
| `audit/superficie_v23.py` | `90c35a00ac3e70eb9a9dcb4fb9fd4588cd74115543faa53f3f8b51fe8d54f809` | `d333a6beaa3ee9cd2bc68af97cfab9d2affa2b2de0af4c5f5e6457767d9555df` | code digest `c6ed04181e4fe0f072788cb5616d2cf5e98321f2e38c5ecd722a7db4587f1ecb` |
| `audit/topo_v23.py` | `9b85234dc6a4ea3b629f5268c25fd6dc5ce29cf4b809c1a0567523b482e44507` | `6ddba1504a88d21b86563d8191599b6a22a0dc7bc12d64cc042dbb5e76fca8d7` | code digest `15d4637869c150a1d3f31d8f17205c20c96194556292a3f69b5060ad4c72173e` |
| `audit/vetor_v23.py` | `743e6e3a76580d5362b6c21e2c623fba76f8b2b305563845a6bcef78348f1985` | `8cfd63935fd3f5f2e9636a67909143617c767a89eb28a2604c5c1c43cef26c39` | code digest `696a763e8b4888464e44b9be4e286057f262a4dee82f1da2fdfbceb2fcb18db8` |
| `manifest/data_manifest.csv` | n/a (written for this package) | `51a8999d6703e7f084369c948598f2fb6e6f60dbcd0402dd413bc7d29787fa23` | new file |
| `verify_code.py` | n/a (written for this package) | `9b9b0580bb02571c7bd9426dbe4e89e2a33a6a4fa0b5f0f05f749f6bfbeccf5e` | new file |
| `verify_payload.py` | n/a (written for this package) | `71f35af360d8f10ada92c1a14d8fc85ba83dd576ec80982c4830b0817d68d5d1` | new file |
