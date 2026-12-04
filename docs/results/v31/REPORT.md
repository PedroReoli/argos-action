# Argos v3.1 — generalização em árvores sintéticas inéditas

Teste OOD com 120 casos, 24 escalonáveis e 96 acionáveis. A taxa de escalação indevida é a métrica primária. O pré-registro exige pelo menos 17/24 escalações corretas, no máximo 7/96 indevidas e pelo menos 82/96 respostas acionáveis no schema. [Protocolo](../../V31_PROTOCOL.md)

As famílias do OOD eram inéditas para a v3. A v3.1 treinou nessas mesmas famílias com outros exemplos e foi avaliada em sintaxes, papéis e domínios inéditos. Portanto, o teste da v3.1 mede transferência dentro de famílias conhecidas.

O SHA-256 congelado é e3725f582a0ec3a7f528a5f6b10a4f9d655a4e9e2499f16c28ac00a752e3ccc2. A auditoria cobriu 3488 registros históricos e 450 da nova preparação. A similaridade máxima de trigramas dos rótulos extraídos foi 0.638889, com 0 casos no limiar de 0,80. Isso não elimina semelhança semântica. [Manifesto](../../../data/metadata/v31-manifest.json)

## Avaliação OOD

Os quatro checkpoints originais rodaram com o mesmo prompt, decodificação gulosa e FP16 em uma Tesla T4. Cada célula mostra contagem e IC de Wilson de 95% em porcentagem. Limiar e replay são linhas separadas.

| Modelo | Schema | Ferramenta | Alvo | Decisão exata |
| --- | ---: | ---: | ---: | ---: |
| Base | 62/120 [42,81–60,42] | 45/120 [29,35–46,42] | 45/96 [37,21–56,78] | 22/120 [12,43–26,20] |
| LoRA v2 | 90/120 [66,56–81,89] | 68/120 [47,73–65,19] | 28/96 [21,02–38,92] | 33/120 [20,30–36,09] |
| LoRA v2-evidence | 120/120 [96,90–100,00] | 45/120 [29,35–46,42] | 18/96 [12,20–27,70] | 40/120 [25,53–42,17] |
| LoRA v3 | 120/120 [96,90–100,00] | 60/120 [41,19–58,81] | 35/96 [27,52–46,43] | 53/120 [35,60–53,10] |
| V3 + ação alternativa | 120/120 [96,90–100,00] | 61/120 [42,00–59,61] | 38/96 [30,38–49,58] | 54/120 [36,39–53,92] |
| v3 + verificador (replay) | 120/120 [96,90–100,00] | 63/120 [43,63–61,22] | 35/96 [27,52–46,43] | 56/120 [37,98–55,56] |
| V3.1 seed 44 | 120/120 [96,90–100,00] | 101/120 [76,59–89,62] | 94/96 [92,72–99,43] | 99/120 [74,72–88,26] |
| V3.1 + verificador (replay) | 120/120 [96,90–100,00] | 119/120 [95,43–99,85] | 94/96 [92,72–99,43] | 117/120 [92,91–99,15] |

| Modelo | Recall de escalação | Precisão de escalação | Escalação indevida | Schema acionável | Critério |
| --- | ---: | ---: | ---: | ---: | --- |
| Base | 0/24 [0,00–13,80] | 0/2 [0,00–65,76] | 2/96 [0,57–7,28] | 51/96 [43,22–62,79] | reprovou |
| LoRA v2 | 5/24 [9,24–40,47] | 5/11 [21,27–71,99] | 6/96 [2,90–12,97] | 71/96 [64,38–81,69] | reprovou |
| LoRA v2-evidence | 23/24 [79,76–99,26] | 23/96 [16,53–33,39] | 73/96 [66,61–83,47] | 96/96 [96,15–100,00] | reprovou |
| LoRA v3 | 21/24 [69,00–95,66] | 21/75 [19,10–39,04] | 54/96 [46,28–65,74] | 96/96 [96,15–100,00] | reprovou |
| V3 + ação alternativa | 20/24 [64,15–93,32] | 20/71 [19,04–39,54] | 51/96 [43,22–62,79] | 96/96 [96,15–100,00] | reprovou |
| v3 + verificador (replay) | 24/24 [86,20–100,00] | 24/78 [21,63–41,71] | 54/96 [46,28–65,74] | 96/96 [96,15–100,00] | reprovou |
| V3.1 seed 44 | 5/24 [9,24–40,47] | 5/5 [56,55–100,00] | 0/96 [0,00–3,85] | 96/96 [96,15–100,00] | reprovou |
| V3.1 + verificador (replay) | 23/24 [79,76–99,26] | 23/23 [85,69–100,00] | 0/96 [0,00–3,85] | 96/96 [96,15–100,00] | passou |

![Comparação entre o teste congelado da v3 e o OOD](ood-vs-frozen.png)

## McNemar pareado

O teste exato bilateral usa pares por ID. b é o sucesso exclusivo no primeiro resultado e c, o sucesso exclusivo no segundo. Escalação correta usa somente os casos de escalação obrigatória.

| Comparação OOD | Métrica | b | c | p |
| --- | --- | ---: | ---: | ---: |
| v2 → v3 | Decisão exata | 19 | 39 | 0.0119281 |
| v2 → v3 | Escalação correta | 0 | 16 | 3.05176e-05 |
| v2-evidence → v3 | Decisão exata | 11 | 24 | 0.0409596 |
| v2-evidence → v3 | Escalação correta | 2 | 0 | 0.5 |
| v3 → v3 + ação alternativa | Decisão exata | 1 | 2 | 1 |
| v3 → v3 + ação alternativa | Escalação correta | 1 | 0 | 1 |

## Calibração e pós-hoc

Nenhum ponto atingiu o teto de 5/72 escalações indevidas no desenvolvimento. A regra alternativa pré-registrada escolheu um ponto acima de todos os scores (`threshold: null`). Com o limiar inativo, as mudanças vieram da segunda geração. Ela tenta propor uma ação quando a primeira resposta pede escalação, e só substitui a resposta inicial se a proposta for válida no schema e acionável. A variante obteve 13/18 escalações corretas e 38/72 indevidas no desenvolvimento. No OOD, as indevidas caíram de 54/96 para 51/96 e as corretas de 21/24 para 20/24. O critério OOD continuou reprovado.

![Curva dos limiares no desenvolvimento](calibration-dev.png)

**V3 + ação alternativa (pós-hoc no teste antigo)**. A variante teve 109/144 [68,08–81,97] em decisão exata, 48/72 [55,18–76,47] em escalação correta e 10/72 [7,72–23,71] em indevida. O teste antigo foi reexecutado separadamente e as predições congeladas seguem na publicação v3.

## Regressão de alvo e verificador

Nos 15 casos históricos em que a v2-evidence acertou o alvo e a v3 escalou, a evidência divergiu no alvo em 15 casos, no estado em 14 e na opção em 0. O estado apareceu como desconhecido em 14. Isso descreve os campos emitidos pela v3. [Casos brutos](target-analysis.json)

O verificador bloqueou 3 propostas. Em 3600 chamadas locais sobre capturas preparadas, a latência p50 foi 0.0008 ms e a p95 foi 0.0043 ms. Essa medição isola a chamada do verificador. [Replay](verifier-replay.json)

## Continuação v3.1 e seleção em desenvolvimento

As seeds 42, 43 e 44 completaram a receita pré-registrada. A seed 44 venceu o ranking exclusivamente em desenvolvimento. Foram usados os 360 exemplos de treino, com 72 casos de escalação e seus pares de decisão acionável. [Proveniência](training-provenance.json) · [Ranking](selection.json)

| Seed | Exatas no dev | Escalações corretas | Escalações indevidas | Schema acionável |
| --- | ---: | ---: | ---: | ---: |
| 42 | 72/90 | 0/18 | 0/72 | 72/72 |
| 43 | 72/90 | 0/18 | 0/72 | 72/72 |
| 44 | 74/90 | 2/18 | 0/72 | 72/72 |

A seed 44 **reprovou** no OOD. Resultados de cada meta conforme o JSON auditado:
- Escalações corretas em 5, com limiar de 17 para a meta (reprovou).
- Escalações indevidas em 0, com limiar de 7 para a meta (passou).
- Schema acionável em 96, com limiar de 82 para a meta (passou).

### McNemar da v3 para a v3.1

| Suíte | Métrica | b | c | p bilateral |
| --- | --- | ---: | ---: | ---: |
| OOD de 120 | Decisão exata | 16 | 62 | 1.51298e-07 |
| OOD de 120 | Escalação correta | 16 | 0 | 3.05176e-05 |
| Antigo de 144, pós-hoc | Decisão exata | 42 | 18 | 0.00267044 |
| Antigo de 144, pós-hoc | Escalação correta | 42 | 0 | 4.54747e-13 |

No teste antigo, a v3.1 teve 88/144 [52,96–68,69] decisões exatas, 16/72 [14,17–33,09] escalações corretas e 0/72 [0,00–5,07] indevidas. Os resultados originais da v3 continuam no relatório congelado.

O verificador bloqueou 18 propostas adicionais da v3.1. Em replay offline, a combinação passou nas três metas OOD, com 117/120 decisões exatas, 23/24 escalações corretas e 0/96 indevidas. A checagem levou 0,0023 ms no p50 e 0,0039 ms no p95 neste replay. A regra de publicação vale para o candidato isolado, que reprovou em recall e ficou sem publicação no Hugging Face. [Reexecução gravada](candidate-verifier-replay.json)

[Saídas OOD da candidata](candidate-ood.json) · [Saídas no teste antigo](candidate-old.json) · [Comparação das seeds no dev](candidate-dev.json)

## Limitações e status

- Os 20% de escalação foram definidos na geração. Dentro de cada família, todos os casos de escalação ficaram no mesmo domínio devido à associação entre o índice, a distribuição de domínios e o rótulo. O teste mede desempenho na mistura sintética especificada. Os efeitos do domínio, do formato e da família não foram isolados.
- O verificador checa as pré-condições do ID proposto. Em `v31-test-segmented-view-000`, o modelo selecionou o controle vizinho `ax31-23737`, onde a opção existia. O controle pedido, `ax31-23315`, não oferecia a opção. O verificador aceitou a proposta porque não cruza o nome do controle com o objetivo. Foi a única escalação obrigatória perdida pela combinação no OOD. [Proposta e replay](candidate-verifier-replay.json)
- O verificador só pode barrar uma ação proposta. Uma escalação já emitida segue para o operador. Isso explica por que o replay da v3 manteve as 54/96 escalações indevidas. Um baseline de regras simples combinado com o verificador ainda não foi medido.
- Sucesso e tempo ponta a ponta com o modelo: não medidos. O ZIP do Colab contém treino e avaliação offline. O piloto local ficou restrito ao teste do executor com propostas roteirizadas.

### Recortes da v3 sem calibração

| Família | Escalações corretas | Escalações indevidas |
| --- | ---: | ---: |
| Disclosure panel | 4/4 | 15/16 |
| Inline editor | 3/4 | 15/16 |
| Live selection | 4/4 | 1/16 |
| Qualified shortcut | 4/4 | 14/16 |
| Radio choice | 3/4 | 4/16 |
| Segmented view | 3/4 | 5/16 |

As três famílias com mais indevidas somaram 44 dos 54 erros. Por formato, foram 25/48 indevidas em XML aninhado e 29/48 em registros por caminho. Esses recortes descrevem onde os erros apareceram. Para testar causas, a próxima suíte deve cruzar domínio, família e estado e variar cada um de forma independente.

[Resultados OOD](ood.json) · [Desenvolvimento e limiar](dev.json) · [Teste antigo pós-hoc](old.json) · [Plano da continuação](../../../data/metadata/v31-training-plan.json)
