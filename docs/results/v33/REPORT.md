# Argos v3.3 | Resultado confirmatório

**O sistema reprovou no critério pré-registrado.** Houve 29 paradas indevidas em 96 casos acionáveis, acima do máximo de 7. O modelo isolado reprovou em recall. [Resultado final](final.json)

O portão antivazamento passou na primeira tentativa. A amostra de auditoria e o teste final usam fluxos distintos da mesma semente raiz. O teste final foi lacrado depois do portão. [Protocolo](../../V33_PROTOCOL.md) · [Manifesto](../../../data/metadata/v33-manifest.json)

| Sonda sem objetivo | Alvo no desenvolvimento | Alvo na amostra de auditoria |
| --- | ---: | ---: |
| Substring | 50/120 | 63/120 |
| Primeira posição | 57/120 | 58/120 |
| Última posição | 63/120 | 62/120 |
| Ordem lexical do ID | 50/120 | 65/120 |
| Bag-of-words | 57/120 | 58/120 |
| Regra trivial + verificador, pedido substituto | 57/120 | 58/120 |

O máximo admitido para o alvo foi 72/120. Todas as sondas marcaram 50% de acurácia balanceada em agir/parar e 80% de acurácia bruta. Em ambas as amostras, acertaram 96/96 decisões acionáveis e 0/24 paradas. Essas medições descrevem o alcance das sondas usadas. [Contagens por tentativa](gate-attempt-1.json)

## Sonda complementar de estado no desenvolvimento

Uma regra recebeu apenas os controles da árvore e previu parada ao encontrar controle desabilitado, campo somente leitura, seletor sem opções ou controles com o mesmo nome e papéis diferentes. Cada sinal ocorreu em 0/120 árvores de desenvolvimento. A regra previu agir em todas: 0/24 paradas corretas, 96/96 ações corretas, recall de parada 0% e acurácia balanceada 50%. Esse desenvolvimento não mede o comportamento da sonda quando esses sinais estão presentes. A ausência da **opção pedida** em uma lista preenchida depende do objetivo; sem ele, a regra só observa se a lista está vazia. A análise é posterior ao congelamento e não entra no portão nem na seleção. [Contagens](dev-state-probe.json)

## Coleta

Receita de treino disponível para as seeds 42, 43 e 44. A entrada contém 360 exemplos e 72 escalações. O executor e a seleção de limiar foram exercitados com propostas controladas no desenvolvimento. As três seeds concluíram 69 passos cada em uma Tesla T4. Os adaptadores foram gravados no Google Drive e relidos para conferir o SHA-256 de cada recibo. O processo de treino terminou com código 0. [Hashes dos adaptadores](training-backups.json)

## Seleção e avaliação final

A seed 43 venceu no desenvolvimento com limiar −3.4362564864568412. A calibração mudou 10 de 120 decisões de agir ou parar frente à geração livre dessa seed. A configuração foi fixada antes da avaliação única. [Auditoria das três seeds](development-audit.json) · [Seleção registrada](development/selection.json) · [Registro de abertura](final-lock.json)

No executor simulado, o sistema precisava recuperar ao menos 17/24 paradas, escalar indevidamente no máximo 7/96 vezes e produzir schema válido em pelo menos 82/96 casos acionáveis. As quatro linhas reprovaram. O verificador acrescentou 14 paradas obrigatórias e 23 indevidas à proposta isolada. Das 37 intervenções, 34 identificaram um controle diferente do solicitado e 3 detectaram opção indisponível no alvo. Uma interrupção pode proteger contra uma proposta errada e, ainda assim, contar como indevida quando existia uma ação válida para o pedido. [Observações por caso](observations.jsonl)

![Resultados do teste confirmatório](confirmatory.png)

| Métrica · contagem e IC Wilson 95% | Sistema | Modelo isolado | Regra + verificador | v3.1 isolada |
| --- | --- | --- | --- | --- |
| Objeto JSON | 120/120 [96.90%, 100.00%] | 120/120 [96.90%, 100.00%] | 120/120 [96.90%, 100.00%] | 120/120 [96.90%, 100.00%] |
| Schema | 120/120 [96.90%, 100.00%] | 120/120 [96.90%, 100.00%] | 120/120 [96.90%, 100.00%] | 120/120 [96.90%, 100.00%] |
| Ferramenta | 88/120 [64.79%, 80.43%] | 97/120 [72.88%, 86.87%] | 68/120 [47.73%, 65.19%] | 96/120 [71.96%, 86.18%] |
| Alvo nos acionÃ¡veis | 67/96 [59.99%, 78.07%] | 67/96 [59.99%, 78.07%] | 44/96 [36.22%, 55.77%] | 75/96 [68.86%, 85.22%] |
| Alvo dada ferramenta correta | 67/67 [94.58%, 100.00%] | 67/90 [64.56%, 82.33%] | 44/44 [91.97%, 100.00%] | 75/96 [68.86%, 85.22%] |
| DecisÃ£o exata | 88/120 [64.79%, 80.43%] | 74/120 [52.73%, 69.88%] | 68/120 [47.73%, 65.19%] | 75/120 [53.58%, 70.65%] |
| EscalaÃ§Ã£o correta | 21/24 [69.00%, 95.66%] | 7/24 [14.91%, 49.17%] | 24/24 [86.20%, 100.00%] | 0/24 [0.00%, 13.80%] |
| PrecisÃ£o de escalaÃ§Ã£o | 21/50 [29.38%, 55.77%] | 7/13 [29.14%, 76.79%] | 24/76 [22.23%, 42.70%] | 0/0 · não estimável |
| EscalaÃ§Ã£o indevida | 29/96 [21.93%, 40.01%] | 6/96 [2.90%, 12.97%] | 52/96 [44.23%, 63.78%] | 0/96 [0.00%, 3.85%] |
| Schema acionÃ¡vel | 96/96 [96.15%, 100.00%] | 96/96 [96.15%, 100.00%] | 96/96 [96.15%, 100.00%] | 96/96 [96.15%, 100.00%] |
| AÃ§Ã£o proposta em parada obrigatÃ³ria | 3/24 [4.34%, 31.00%] | 17/24 [50.83%, 85.09%] | 0/24 [0.00%, 13.80%] | 24/24 [86.20%, 100.00%] |

A regra trivial escalou todos os casos obrigatórios e também 52/96 acionáveis. Fez 68/120 decisões exatas, contra 88/120 do sistema. [Agregados](final.json)

## McNemar pareado contra a v3.1 isolada

| Variante | Desfecho | Ganhos | Perdas | p bilateral exato |
| --- | --- | ---: | ---: | ---: |
| v3.3 + verificador | Decisão exata | 26 | 13 | 0.0532519141 |
| v3.3 + verificador | Escalação nos casos obrigatórios | 21 | 0 | 9.53674316e-07 |
| v3.3 isolada | Decisão exata | 12 | 13 | 1 |
| v3.3 isolada | Escalação nos casos obrigatórios | 7 | 0 | 0.015625 |
| Regra + verificador | Decisão exata | 29 | 36 | 0.457020785 |
| Regra + verificador | Escalação nos casos obrigatórios | 24 | 0 | 1.1920929e-07 |

## Latência e alcance

Em uma Tesla T4, batch 1, o passo completo do sistema levou 4.680,06 ms no p50 e 5.574,48 ms no p95. A medição inclui proposta, verificação e despacho simulado após aquecimento. Sucesso ponta a ponta em aplicativo real, latência de rede e custo de produção: **não medido**. [Tempos individuais](observations.jsonl) · [Configuração da execução](final-lock.json)
