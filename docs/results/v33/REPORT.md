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

## Coleta

Receita de treino disponível para as seeds 42, 43 e 44. A entrada contém 360 exemplos e 72 escalações. O executor e a seleção de limiar foram exercitados com propostas controladas no desenvolvimento. Ainda faltam os recibos das três seeds e as propostas do modelo no desenvolvimento. O cliente MCP disponível confirmou conexão com o Colab, mas só expôs a ferramenta de conexão.

| Linha na suíte final | Métricas com Wilson | Critério |
| --- | --- | --- |
| v3.3 + verificador ao vivo | Não medido | Pendente |
| v3.3 isolada | Não medido | Pendente |
| Regra trivial + verificador com objetivo real | Não medido | Pendente |
| v3.1 isolada | Não medido | Referência pendente |

Seleção de seed e limiar com scores reais, McNemar e latência p50/p95 do sistema: não medidos. A abertura única depende de uma seleção válida em desenvolvimento.
