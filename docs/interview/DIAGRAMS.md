# Diagramas para a apresentação

## Um passo de inferência e execução

```mermaid
flowchart LR
 G[Objetivo e AXTree atual] --> M[Qwen com adaptador LoRA]
 M --> J[thought / tool_call / verification_predicate]
 J --> V{Contrato válido?}
 V -->|Não| X[Registrar falha]
 V -->|Sim| E{Pedido de escalação?}
 E -->|Sim| H[Host suspende despacho para revisão humana]
 E -->|Não| P{Alvo, papel, escopo, estado e opção válidos?}
 P -->|Não| H
 P -->|Sim| B{Política da bridge permite?}
 B -->|Não| H
 B -->|Sim| C[Envelope MCP tools/call]
 C --> D[Executor aplica uma ação]
 D --> R[Observar o novo estado e conferir o efeito]
```

Arquitetura conceitual do host. O avaliador confirmatório usa um executor simulado. A bridge tem testes próprios de protocolo e segurança. Integração completa em host real: **não medido**. [argos_mcp_bridge.py @ f25d884](https://github.com/PedroReoli/argos-action/blob/f25d884ce586390a742729cc79e6af52abb91200/argos_mcp_bridge.py) [experiments/v33/live.py @ f25d884](https://github.com/PedroReoli/argos-action/blob/f25d884ce586390a742729cc79e6af52abb91200/experiments/v33/live.py)

## Onde uma hipótese pode ser rejeitada

```mermaid
flowchart LR
 A[Pré-registro] --> B[Gerador]
 B --> C{Sondas no dev e amostra cega}
 C -->|Falhou antes do congelamento| B
 C -->|Passou| D[Congelar teste e hash]
 D --> E[Treinar seeds]
 E --> F[Calibrar e selecionar só no dev]
 F -->|Sem candidata elegível| X[Encerrar com teste fechado]
 F -->|Elegível| G[Fixar candidata, limiar, código e runtime]
 G --> T[Avaliação única ao vivo]
 T --> O[Reportar sistema, modelo e regra simples]
```

O ciclo v3.2 terminou na auditoria de desenvolvimento. A v3.3 introduziu sondas anteriores ao congelamento. [docs/results/v32/REPORT.md @ f25d884](https://github.com/PedroReoli/argos-action/blob/f25d884ce586390a742729cc79e6af52abb91200/docs/results/v32/REPORT.md) [docs/V33_PROTOCOL.md @ f25d884](https://github.com/PedroReoli/argos-action/blob/f25d884ce586390a742729cc79e6af52abb91200/docs/V33_PROTOCOL.md)

## Escada de decisões

```mermaid
flowchart TD
 A[Base Qwen] --> B[v1 · contrato]
 B --> C[v2 · auditorias separadas]
 C --> D[v2-evidence · vínculo com o controle]
 D --> E[v3 · decisões contrastivas]
 E -. mesmo adaptador .-> L[v3-pro · latência T4]
 E --> F[v3.1 · transferência e replay]
 F --> G[v3.2 · pista detectada e ciclo interrompido]
 G --> H[v3.3 · gerador cego e reprovação ao vivo no simulador]
```

As setas contam a história da pesquisa. A continuação de treino da v3.3 parte da LoRA v3. Para o slide de desempenho, abra a [escada do teste congelado](../results/v3/ladder-interview.png). Para discutir transferência, abra [OOD e congelado](../results/v31/ood-vs-frozen.png). Leia os denominadores de cada suíte antes de comparar alturas. [docs/results/v3/REPORT.md @ f25d884](https://github.com/PedroReoli/argos-action/blob/f25d884ce586390a742729cc79e6af52abb91200/docs/results/v3/REPORT.md) [docs/results/v31/REPORT.md @ f25d884](https://github.com/PedroReoli/argos-action/blob/f25d884ce586390a742729cc79e6af52abb91200/docs/results/v31/REPORT.md) [docs/V33_PROTOCOL.md @ f25d884](https://github.com/PedroReoli/argos-action/blob/f25d884ce586390a742729cc79e6af52abb91200/docs/V33_PROTOCOL.md)
