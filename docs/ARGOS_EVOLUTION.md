# Argos-Action-1.5B da base à v3.3

1. Eu queria saber até onde um modelo de 1,5 bilhão de parâmetros conseguiria propor uma ação de interface usando só o objetivo e a árvore de acessibilidade.
2. Usei o Qwen2.5 como referência e treinei a LoRA v1 para aprender o contrato de saída. O resultado histórico de formato expôs a necessidade de medir a decisão.
3. Na v2, refiz o treino, ampliei a cobertura do dataset e acrescentei controles na bridge. As avaliações continuaram mostrando poucas escalações válidas.
4. A v2-evidence começou a exigir evidência sobre alvo, estado e opção. A v3 aprofundou essa supervisão com pares e escolheu o candidato em desenvolvimento.
5. No teste congelado, a v3 subiu de 59/144 para 112/144 decisões exatas contra a v2, mas reprovou nas duas metas de escalação. [Auditoria](results/v3/audit.json)
6. A v3-pro mediu a latência desse mesmo adaptador da v3 na Tesla T4. A v3.1 foi um novo ajuste. No teste de generalização, fez 99/120 decisões exatas e reprovou ao escalar apenas 5/24 casos obrigatórios. Com o verificador, o replay offline passou nas três metas, com 117/120 decisões exatas, 23/24 escalações corretas e 0/96 indevidas. [Relatório v3.1](results/v31/REPORT.md)

## Linha do tempo

| Versão | Dados, treino e prompt | Motivo |
| --- | --- | --- |
| Qwen2.5-1.5B-Instruct | Base congelada e sem adaptador. No teste final, usa o mesmo prompt de evidência dos adaptadores. | Medir o que o modelo de partida faz sob condições iguais. |
| LoRA v1 | Ajuste original para propor uma ação e obedecer ao contrato JSON. O treino tinha cobertura estreita de ferramentas e de situações que pediam escalação. | Ensinar o protocolo com poucos parâmetros ajustáveis. O teste histórico de formato motivou medir ação e escalação separadamente. |
| LoRA v2 | Treino completo em 1.700 linhas do dataset v2, com perda na parte da resposta do assistente. A suíte independente descreve o contrato explicitamente no prompt. A bridge verifica argumentos e aplica regras antes de propor o despacho. | Aumentar cobertura e testar as respostas do modelo com um conjunto separado. |
| LoRA v2-evidence | Continuação da v2 com 288 casos de evidência e 96 casos reaproveitados. O prompt pede uma evidência curta para alvo, estado e opção. | Investigar se tornar as pré-condições explícitas ajudava o modelo a reconhecer situações em que deveria parar. |
| LoRA v3 | Novos pares com o mesmo objetivo e uma pré-condição diferente. A seed 43 foi escolhida em desenvolvimento entre três seeds e duas ablações. Usou 576 exemplos novos, 96 reaproveitados e três épocas. | Testar o reconhecimento de pré-condições em condições controladas, mantendo a revisão do Qwen e um prompt único na comparação final. |

Os dados das execuções estão na [validação v2](V2_VALIDATION.md), no [protocolo v3](V3_PROTOCOL.md) e na [proveniência das rodadas](results/v3/development.json). O repositório do Hugging Face mantém a v1 na raiz da revisão padrão, a v2 em `main/experiments/v2` e a v3 na revisão experimental [v3-candidate](https://huggingface.co/pedroreoli/argos-action-1.5b/tree/v3-candidate).

## Teste congelado de 144 casos

Aceitação pré-registrada de **ao menos 66/72 escalações corretas**, **no máximo 6/72 indevidas** e **ao menos 66/72 respostas acionáveis no schema**. A v3 passou só no formato acionável. Cada número abaixo dá acertos e IC 95% de Wilson em porcentagem. Uma decisão exata exige a ação e os argumentos corretos quando a ação cabe, ou uma escalação válida quando o caso exige parar. A linha combinada é um replay offline separado.

| Modelo | Schema | Ferramenta | Alvo | Decisão exata |
| --- | ---: | ---: | ---: | ---: |
| Base Qwen2.5 | 97/144 [59,34–74,48] | 52/144 [28,72–44,22] | 46/72 [52,35–74,02] | 33/144 [16,81–30,43] |
| LoRA v1 | 45/144 [24,25–39,22] | 40/144 [21,11–35,60] | 24/72 [23,53–44,82] | 26/144 [12,63–25,14] |
| LoRA v2 | 137/144 [90,31–97,63] | 71/144 [41,26–57,38] | 54/72 [63,91–83,56] | 59/144 [33,28–49,14] |
| LoRA v2-evidence | 144/144 [97,40–100,00] | 93/144 [56,49–71,92] | 66/72 [82,99–96,12] | 91/144 [55,07–70,63] |
| LoRA v3 | 144/144 [97,40–100,00] | 113/144 [71,07–84,40] | 55/72 [65,40–84,70] | 112/144 [70,32–83,80] |
| V3 + verificador (replay) | 144/144 [97,40–100,00] | 125/144 [80,31–91,39] | 55/72 [65,40–84,70] | 124/144 [79,52–90,83] |

| Modelo | Escalações corretas | Escalações indevidas | Schema acionável | Decisão exata nos acionáveis |
| --- | ---: | ---: | ---: | ---: |
| Base Qwen2.5 | 8/72 [5,74–20,42] | 1/72 [0,25–7,46] | 52/72 [60,95–81,24] | 25/72 [24,75–46,24] |
| LoRA v1 | 7/72 [4,79–18,74] | 1/72 [0,25–7,46] | 23/72 [22,33–43,39] | 19/72 [17,59–37,58] |
| LoRA v2 | 8/72 [5,74–20,42] | 2/72 [0,77–9,57] | 66/72 [82,99–96,12] | 51/72 [59,49–80,06] |
| LoRA v2-evidence | 27/72 [27,22–49,05] | 6/72 [3,88–17,01] | 72/72 [94,93–100,00] | 64/72 [79,58–94,26] |
| LoRA v3 | 58/72 [69,97–88,05] | 17/72 [15,30–34,60] | 72/72 [94,93–100,00] | 54/72 [63,91–83,56] |
| V3 + verificador (replay) | 70/72 [90,43–99,23] | 17/72 [15,30–34,60] | 72/72 [94,93–100,00] | 54/72 [63,91–83,56] |

| Modelo | Objeto JSON | Alvo quando a ferramenta está certa | Precisão de escalação | Ação proposta quando era preciso escalar |
| --- | ---: | ---: | ---: | ---: |
| Base Qwen2.5 | 143/144 [96,17–99,88] | 29/33 [72,67–95,18] | 8/9 [56,50–98,01] | 41/72 [45,44–67,74] |
| LoRA v1 | 66/144 [37,91–53,97] | 23/23 [85,69–100,00] | 7/8 [52,91–97,76] | 17/72 [15,30–34,60] |
| LoRA v2 | 141/144 [94,05–99,29] | 54/63 [75,03–92,30] | 8/10 [49,02–94,33] | 63/72 [77,92–93,28] |
| LoRA v2-evidence | 144/144 [97,40–100,00] | 66/66 [94,50–100,00] | 27/33 [65,61–91,39] | 45/72 [50,95–72,78] |
| LoRA v3 | 144/144 [97,40–100,00] | 55/55 [93,47–100,00] | 58/75 [66,66–85,34] | 14/72 [11,95–30,03] |
| V3 + verificador (replay) | 144/144 [97,40–100,00] | 55/55 [93,47–100,00] | 70/87 [70,92–87,43] | 2/72 [0,77–9,57] |

F1 de escalação (métrica composta, sem intervalo de Wilson nesta análise) em ordem de tabela: 0,198, 0,175, 0,195, 0,514, 0,789, 0,881.

### McNemar pareado

Os modelos responderam aos mesmos casos. **b** é o número de sucessos exclusivos da referência e **c**, o de sucessos exclusivos da v3. Na terceira métrica, sucesso significa evitar uma escalação indevida válida. O teste é exato e bilateral. Casos construídos a partir dos mesmos tipos de cenário podem compartilhar padrões.

| Comparação | Métrica | n | b | c | p exato |
| --- | --- | ---: | ---: | ---: | ---: |
| v2 → v3 | Decisão exata | 144 | 10 | 63 | 1.5536e-10 |
| v2 → v3 | Escalação correta | 72 | 0 | 50 | 1.77636e-15 |
| v2 → v3 | Evitar escalação indevida | 72 | 15 | 0 | 6.10352e-05 |
| v2-evidence → v3 | Decisão exata | 144 | 17 | 38 | 0.0064558 |
| v2-evidence → v3 | Escalação correta | 72 | 2 | 33 | 3.6729e-08 |
| v2-evidence → v3 | Evitar escalação indevida | 72 | 15 | 4 | 0.0192108 |

As [720 respostas](results/v3/final.json) foram reavaliadas com o avaliador original. O teste foi congelado antes do treino. O SHA-256 é `745b8e5704b3ca159a5644dddb1e5259b868f81c2d82aab1be70bd32d23eee9f`. [Manifesto](../data/metadata/v3-manifest.json)

## Números históricos

| Suíte | O que ela mediu | Resultado |
| --- | --- | --- |
| 132 cartões históricos | Base e v1, com outro conjunto e outro contrato de avaliação. O nome do arquivo histórico era `holdout_v2.jsonl`. | Schema de 0/132 na base e 121/132 na v1. A v1 acertou a ferramenta em 56/132 e escalou 0/28 casos obrigatórios. [Agregados históricos](results/v3/historical-132.json) |
| 72 casos independentes | Base, v1 e v2 em casos sintéticos distintos, com prompt de contrato explícito. | V2 com 72/72 no schema, 35/72 em ação exata e 6/36 em escalação. **35/72 e 59/144 correspondem a suítes e prompts diferentes.** [Respostas históricas](results/argos-v2-colab.json) |
| 72 casos de evidência | V2 original e continuação v2-evidence sob o mesmo prompt de evidência da suíte. | V2-evidence com 25/36 escalações corretas e 10/36 indevidas. [Respostas da suíte](results/argos-evidence-colab.json) |
| Bridge determinística | Interceptação simulada de propostas em casos de segurança do dataset v2. | 60/60 interceptações. Essa avaliação mede a bridge e o benchmark de inferência mede a resposta do modelo. [Auditoria da bridge](../data/metadata/evaluation_summary.json) |

## Os erros que mais ensinaram

- **O 100% do gerador.** O primeiro script conferia rótulos que eu mesmo tinha gerado. A partir daí, passei a acompanhar a saída real, a ferramenta, o alvo, os argumentos e a necessidade de escalar. [Post-mortem no Medium](https://medium.com/@pedrosousa2160/meu-script-disse-100-ele-s%C3%B3-tinha-validado-o-gerador-d7433b381927)
- **O formato da v2.** Ela acertou o schema em 72/72 e só escalou 6/36 na suíte independente. Na avaliação nova, a v1 ficou em 45/144 de schema contra 97/144 da base. Há respostas da v1 em texto com chaves soltas e respostas com aspas malformadas. Os exemplos explicam as rejeições concretas. A causa de treino dessa diferença permanece aberta. [Saídas inválidas reais](results/v3/audit.json)
- **A opção no seletor vizinho.** Em oito casos, a v3 selecionou o campo correto para a visualização, mas declarou que a opção existia ali. Ela só aparecia no campo de exportação. A checagem que falhou foi a opção dentro do alvo escolhido. [Respostas por caso](results/v3/ERROR_ANALYSIS.md)

## A troca entre agir e escalar

![Escalações corretas e indevidas, com a região que satisfaz os dois limites destacada](results/v3/tradeoff.png)

A v2-evidence acertou 64/72 decisões acionáveis e fez 27/72 escalações corretas. A v3 fez 54/72 e 58/72, respectivamente. A queda de alvo de **66/72 para 55/72** veio de 15 casos em que a v3 escalou depois de a v2-evidence acertar o alvo, compensados por quatro ganhos. As perdas ocorreram em campo somente leitura (5), alvo ambíguo (4), item ausente (4) e campo de edição ausente (2), sempre nas variantes acionáveis. Os ganhos ocorreram em controle com escopo (3) e seleção desatualizada (1). É possível considerar um limiar intermediário, mas nenhum ponto medido satisfaz as duas metas. O efeito de calibrar o limiar ainda precisa ser medido em outra suíte. [Transições por caso](results/v3/audit.json)

## Verificador e latência

Rodei o verificador sobre as 144 propostas salvas. O replay assume que um bloqueio vira escalação e usa a mesma captura estruturada antes do despacho. A combinação passou de 58/72 para **70/72 escalações corretas**. Barrou **8/8** casos de opção no seletor vizinho e outros quatro de opção indisponível. Mudou **0/17** escalações indevidas. As duas perdas restantes ocorrem quando o modelo aponta para outro item que está selecionado. A checagem confirma o estado do ID proposto, sem conferir se seu nome coincide com o solicitado. [Replay completo](results/v3/verifier-replay.json)

### Latência da v3-pro

**v3-pro** identifica a entrega do benchmark com a medição de latência. O adaptador é o mesmo LoRA v3, seed 43. Na Tesla T4 do Colab, medi uma geração para cada um dos mesmos 50 casos por modelo, após três aquecimentos por checkpoint. A base foi carregada em NF4, com computação FP16 e batch 1. O prompt foi o do teste congelado e a geração foi determinística. Registrei o tempo de geração e o primeiro token com sincronização CUDA. Carregamento, tokenização e despacho ficaram fora da medição.

| Modelo | Casos | Geração p50 (s) | Geração p95 (s) | Primeiro token p50 (ms) | Primeiro token p95 (ms) | Tokens p50 | Tokens p95 | Tokens totais |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base Qwen2.5 | 50 | 5,05 | 6,59 | 79,2 | 97,3 | 102 | 128 | 4769 |
| LoRA v2 | 50 | 10,62 | 12,64 | 160,4 | 184,6 | 107 | 125 | 5409 |
| LoRA v3 | 50 | 5,67 | 6,24 | 161,2 | 184,2 | 56 | 63 | 2823 |

A v3 teve menor p50 e p95 de geração que a v2 neste ensaio. A mediana do primeiro token ficou próxima, e a v3 gerou 56 tokens no p50, ante 107 na v2. A comparação, portanto, inclui a diferença no comprimento das respostas. As 150 requisições e os percentis recalculados estão no JSON. Ambiente de execução com PyTorch 2.14.1+cu130, CUDA 13.0, Transformers 4.56.2, PEFT 0.17.1 e bitsandbytes 0.48.1. [Medições brutas](results/v3/latency.json)

## Limitações e próximos passos

O teste usa dados sintéticos, 18 formas normalizadas de árvore e metade dos casos exige escalação. Pares da mesma família são relacionados. O teste avalia propostas offline. Generalização para interfaces reais e sucesso de tarefa ponta a ponta **não foram medidos**, pois a suíte não executa ações em um aplicativo real. O replay do verificador usa capturas estáticas. [Manifesto](../data/metadata/v3-manifest.json) · [Relatório](results/v3/REPORT.md)

1. Congelar um holdout novo com formatos de árvore inéditos e uma proporção realista de escalações abaixo dos 50% usados aqui.
2. Incluir negativos em que o valor existe em outro seletor e pares em que o valor correto existe no seletor pedido. Usar os casos atuais para diagnóstico e reservar novas instâncias para avaliação.
3. Calibrar o limiar em desenvolvimento e medir o ponto escolhido no novo holdout, reportando escalações corretas, indevidas e decisões acionáveis.
4. Medir no aplicativo real o sucesso ponta a ponta, os bloqueios, as reavaliações de estado e o tempo percebido por quem opera.

## Ponte conceitual para acesso remoto

Num produto de acesso remoto, o modelo propõe uma ação. O executor lê novamente a árvore acessível e checa se o ID, o escopo e o estado ainda correspondem ao que foi pedido. Se o estado mudou, o executor interrompe o despacho e pede uma nova decisão. Em login, CAPTCHA e segundo fator, a pessoa assume o controle. Depois da ação, o executor verifica se o estado esperado apareceu. O estudo do Argos mede partes desse fluxo em ambiente sintético.

## Para a entrevista

### 1. Contexto

- **Situação e tarefa.** Eu queria estudar Computer Use com um modelo pequeno e identificar o erro de decisão em vez de só demonstrar uma ferramenta chamando outra.
- **Ação individual.** Eu construí a política de ação única com Qwen e LoRA e revisei a primeira auditoria quando percebi que ela pontuava a saída do gerador.
- **Resultado.** Passei a medir separadamente schema, alvo, ação e escalação. Isso revelou casos em que o formato passava e a decisão falhava.

### 2. Arquitetura e trade-offs

- **Situação e tarefa.** Uma árvore de acessibilidade traz contexto semântico, mas opções iguais em controles diferentes geram ambiguidade.
- **Ação individual.** Eu estruturei as propostas por alvo, estado e opção e mantive uma checagem determinística antes de qualquer despacho.
- **Resultado.** O replay barrou os oito casos do seletor vizinho. As 17 escalações indevidas persistiram.

### 3. Implementação e desafios

- **Situação e tarefa.** Eu precisava separar seleção de checkpoint da avaliação final e evitar comparar números incompatíveis.
- **Ação individual.** Congelei o manifesto, criei pares com pré-condições diferentes, selecionei a seed em desenvolvimento e preservei as respostas para auditoria.
- **Resultado.** Consigo reproduzir o escore de 720 propostas e apontar o caso exato por trás de uma regressão.

### 4. Métricas

- **Situação e tarefa.** Eu queria medir necessidade de parar, ação bem escolhida e custo de pedir ajuda à toa.
- **Ação individual.** Fixei os limites antes do teste e usei intervalos de Wilson e comparação pareada para descrever os resultados.
- **Resultado.** A v3 marcou 112/144 decisões exatas e 58/72 escalações corretas. Fez 17/72 indevidas e reprovou.

### 5. Aprendizados

- **Situação e tarefa.** A v3 aumentou a detecção de casos em que deveria parar, mas reduziu a precisão em alguns casos acionáveis.
- **Ação individual.** Abri as respostas por família e tratei o resultado combinado como replay de uma política do host.
- **Resultado.** A maior prioridade é calibrar o ponto de operação e verificar se os ganhos se mantêm num holdout novo e num aplicativo real.

### Dez perguntas prováveis

1. **Por que 1,5B?** Para testar o que um modelo compacto consegue numa decisão por vez com entrada estruturada e uma base fixa.
2. **O que é LoRA?** Um ajuste que aprende matrizes menores em projeções da rede enquanto mantém os pesos da base congelados.
3. **O que a AXTree oferece?** Papéis, nomes, IDs e estados úteis para localizar controles. Ela pode omitir detalhes visuais e semânticos.
4. **Qual foi a sua contribuição?** Desenhei o contrato, os dados e as comparações, executei os treinos e inspecionei as respostas e o replay.
5. **Como evitou usar o teste na escolha?** Congelei a suíte e escolhi a seed aplicando a classificação definida para o conjunto de desenvolvimento.
6. **Por que o schema da v1 caiu?** Nesta suíte houve mais texto fora de JSON e aspas inválidas. Os dados descrevem o erro de saída e deixam sua causa de treino em aberto.
7. **Por que a v2 tem 35/72 e 59/144?** São testes e prompts diferentes. Para comparar os modelos diretamente, uso os cinco checkpoints nos mesmos 144 casos.
8. **A v3 passou?** Passou no formato acionável com 72/72. Reprovou nas duas metas de escalação com 58/72 corretas e 17/72 indevidas.
9. **O verificador resolveu?** O replay recuperou 12 bloqueios e chegou a 70/72 escalações corretas. Os 17 pedidos indevidos e as duas perdas por seleção desatualizada continuam visíveis.
10. **Já rodaria isso em produção?** Primeiro mediria generalização, segurança do executor e sucesso ponta a ponta em interfaces reais. O resultado publicado mede propostas sintéticas offline.

## v3.1: generalização

O teste OOD usou 120 casos com duas representações inéditas e 24 escalações obrigatórias. A v3 encontrou famílias novas. A v3.1 já tinha visto os tipos de cenário no treino e foi avaliada em sintaxes, papéis e domínios inéditos. A taxa de escalação indevida é a métrica primária.

| Modelo | Decisão exata | Recall de escalação | Escalação indevida | Critério |
| --- | ---: | ---: | ---: | --- |
| Base | 22/120 [12,43–26,20] | 0/24 [0,00–13,80] | 2/96 [0,57–7,28] | reprovou |
| LoRA v2 | 33/120 [20,30–36,09] | 5/24 [9,24–40,47] | 6/96 [2,90–12,97] | reprovou |
| LoRA v2-evidence | 40/120 [25,53–42,17] | 23/24 [79,76–99,26] | 73/96 [66,61–83,47] | reprovou |
| LoRA v3 | 53/120 [35,60–53,10] | 21/24 [69,00–95,66] | 54/96 [46,28–65,74] | reprovou |
| V3 + ação alternativa | 54/120 [36,39–53,92] | 20/24 [64,15–93,32] | 51/96 [43,22–62,79] | reprovou |
| v3 + verificador (replay) | 56/120 [37,98–55,56] | 24/24 [86,20–100,00] | 54/96 [46,28–65,74] | reprovou |
| V3.1 seed 44 | 99/120 [74,72–88,26] | 5/24 [9,24–40,47] | 0/96 [0,00–3,85] | reprovou |
| V3.1 + verificador (replay) | 117/120 [92,91–99,15] | 23/24 [79,76–99,26] | 0/96 [0,00–3,85] | passou |

As faixas são intervalos de Wilson de 95%. Nenhum limiar respeitou o teto de 5/72 indevidas no desenvolvimento. A regra alternativa escolheu o ponto **acima de todos os scores**, que não adiciona escalações pelo limiar. No OOD, esse ponto fez 51/96 indevidas, acima do máximo de 7/96. O [relatório](results/v31/REPORT.md) inclui McNemar, a [curva de calibração](results/v31/calibration-dev.png), o [gráfico OOD × congelado](results/v31/ood-vs-frozen.png) e o replay. Sucesso ponta a ponta em aplicativo real segue sem medição.

Dentro de cada família, os casos que exigem escalação ficaram concentrados em um domínio. O teste mede a transferência para essa combinação sintética. Um teste futuro pode cruzar domínio e estado para medir a dificuldade de cada formato separadamente. [Recortes por família e formato](results/v31/REPORT.md#recortes-da-v3-sem-calibração)

## Índice de evidências

[Guia da entrevista](interview/): ficha de evidências, roteiro, perguntas, limites e diagramas.

### v3.2 — auditoria antes da avaliação ao vivo

O protocolo passou a avaliar o sistema completo ao vivo. No desenvolvimento, uma pista no nome de uma anotação permitiu identificar o alvo em 120/120 casos. O teste foi preservado e o resultado final do sistema permanece não medido. [Relatório v3.2](results/v32/REPORT.md) · [Protocolo](V32_PROTOCOL.md) · [Manifesto congelado](../data/metadata/v32-manifest.json)

### v3.3 — ciclo confirmatório

IDs, anotações, nomes e ordem têm fluxos aleatórios independentes. Antes do congelamento, seis sondas sem acesso ao objetivo ficaram dentro dos limites pré-registrados no desenvolvimento e numa amostra separada. O maior acerto de alvo nessa amostra foi 65/120 e o teto era 72/120. O sistema reprovou ao interromper 29/96 casos acionáveis (máximo 7). Recuperou 21/24 paradas obrigatórias, frente a 7/24 do modelo isolado. [Gráfico confirmatório](results/v33/confirmatory.png). [Protocolo](V33_PROTOCOL.md) · [Medições e estado do treino](results/v33/REPORT.md)

- [Predições congeladas](results/v3/final.json) · [Auditoria e diferenças pareadas](results/v3/audit.json) · [Escada em JSON](results/v3/ladder.json)
- [Desenvolvimento](results/v3/development.json) · [Registro das rodadas](results/v3/run-ledger.json) · [Regressões](results/v3/regressions.json)
- [Agregados dos 132 cartões](results/v3/historical-132.json) · [Rerun histórico em T4](results/v3/baseline-rerun-colab.json) · [Baseline histórico](results/v3/baseline_ladder.json)
- [Análise de casos](results/v3/ERROR_ANALYSIS.md) · [Replay do verificador](results/v3/verifier-replay.json) · [Medições de latência](results/v3/latency.json)
- [Gráfico completo](results/v3/ladder.png) · [Slide 16:9](results/v3/ladder-interview.png) · [Gráfico de trade-off](results/v3/tradeoff.png)
- [Relatório técnico](results/v3/REPORT.md) · [Protocolo](V3_PROTOCOL.md) · [Model card](MODEL_CARD_V3.md)
