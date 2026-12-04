# Argos v3.3 | Estado do ciclo confirmatório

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

| Linha na suíte final | Métricas com Wilson | Critério |
| --- | --- | --- |
| v3.3 + verificador ao vivo | Não medido | Pendente |
| v3.3 isolada | Não medido | Pendente |
| Regra trivial + verificador com objetivo real | Não medido | Pendente |
| v3.1 isolada | Não medido | Referência pendente |

Seleção de seed e limiar com scores reais, McNemar e latência p50/p95 do sistema: não medidos. A abertura única depende de uma seleção válida em desenvolvimento.
