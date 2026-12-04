# Perguntas difíceis de AI Engineering

Responda primeiro com a decisão, depois com a evidência. Para contagens e intervalos, consulte a [ficha](FACT_SHEET.md).

### Por que um modelo de 1,5B?

A hipótese era aprender uma política estreita para um passo de interface. A escolha torna mensurável o compromisso entre qualidade e tempo. Superioridade sobre modelos maiores: não medido. [docs/MODEL_CARD_V3.md @ f25d884](https://github.com/PedroReoli/argos-action/blob/f25d884ce586390a742729cc79e6af52abb91200/docs/MODEL_CARD_V3.md)

### Por que LoRA se posso melhorar o prompt?

A comparação usa a mesma entrada e decodificação nos checkpoints. LoRA altera um conjunto pequeno de parâmetros; a ablação de prompt mostra sensibilidade ao contrato. Não houve busca exaustiva pelo melhor prompt possível. [docs/results/v3/REPORT.md @ f25d884](https://github.com/PedroReoli/argos-action/blob/f25d884ce586390a742729cc79e6af52abb91200/docs/results/v3/REPORT.md)

### LoRA e NF4 resolvem o mesmo problema?

LoRA especifica quais parâmetros aprendem. NF4 quantiza os pesos-base. Ao citar velocidade, identifico a receita e o hardware daquela medição. [docs/MODEL_CARD_V3.md @ f25d884](https://github.com/PedroReoli/argos-action/blob/f25d884ce586390a742729cc79e6af52abb91200/docs/MODEL_CARD_V3.md)

### Por que a árvore de acessibilidade?

Ela expõe papel, nome, estado e identificador com os quais posso verificar uma proposta. Economia de tokens em páginas reais: não medido. [README.md @ f25d884](https://github.com/PedroReoli/argos-action/blob/f25d884ce586390a742729cc79e6af52abb91200/README.md)

### O campo thought prova que o modelo raciocinou assim?

Ele fornece uma justificativa observável. Avalio ferramenta, argumentos e efeitos separadamente; uma justificativa plausível pode acompanhar um alvo errado. [docs/results/v3/REPORT.md @ f25d884](https://github.com/PedroReoli/argos-action/blob/f25d884ce586390a742729cc79e6af52abb91200/docs/results/v3/REPORT.md)

### Como sabe que uma ferramenta existe?

A bridge restringe ferramentas e valida argumentos antes de produzir a chamada. Mesmo uma chamada válida precisa satisfazer as pré-condições do controle. [argos_mcp_bridge.py @ f25d884](https://github.com/PedroReoli/argos-action/blob/f25d884ce586390a742729cc79e6af52abb91200/argos_mcp_bridge.py)

### Quem efetivamente para o host?

O executor precisa honrar a parada, impedir o despacho e aguardar a decisão humana. Uma notificação sozinha só comunica o evento. [README.md @ f25d884](https://github.com/PedroReoli/argos-action/blob/f25d884ce586390a742729cc79e6af52abb91200/README.md)

### O playground roda inferência?

A demonstração estática expõe exemplos de protocolo e guardrail. As medições de modelo vêm dos benchmarks arquivados. [README.md @ f25d884](https://github.com/PedroReoli/argos-action/blob/f25d884ce586390a742729cc79e6af52abb91200/README.md)

### Por que não bastava testar JSON válido?

O primeiro censo media os rótulos escritos pelo gerador. Para avaliar o modelo, é preciso gerar respostas e medir schema e decisão contra o gabarito. [data/metadata/evaluation_summary.json @ f25d884](https://github.com/PedroReoli/argos-action/blob/f25d884ce586390a742729cc79e6af52abb91200/data/metadata/evaluation_summary.json)

### Por que a v1 ficou pior que a base em schema?

As respostas salvas exibem texto sem JSON e objetos malformados. Isso explica onde se perde a pontuação; a causa de treino não foi isolada. [docs/results/v3/REPORT.md @ f25d884](https://github.com/PedroReoli/argos-action/blob/f25d884ce586390a742729cc79e6af52abb91200/docs/results/v3/REPORT.md)

### Como evita vazamento entre treino e teste?

Confronto IDs e representações normalizadas, congelo o manifesto antes do treino e avalio atalhos dentro de cada exemplo. Disjunção de linhas sozinha não garante independência semântica. [docs/results/v32/REPORT.md @ f25d884](https://github.com/PedroReoli/argos-action/blob/f25d884ce586390a742729cc79e6af52abb91200/docs/results/v32/REPORT.md)

### O que o hash prova?

Permite detectar troca dos bytes em relação ao manifesto. Não detecta automaticamente uma pista semântica, um gabarito ruim nem leituras fora do fluxo controlado. [docs/V33_PROTOCOL.md @ f25d884](https://github.com/PedroReoli/argos-action/blob/f25d884ce586390a742729cc79e6af52abb91200/docs/V33_PROTOCOL.md)

### Por que escolher seed só no dev?

Comparar seeds no teste tornaria o próprio teste uma etapa de otimização. O ranking e o desempate são declarados antes da avaliação única. [docs/V33_PROTOCOL.md @ f25d884](https://github.com/PedroReoli/argos-action/blob/f25d884ce586390a742729cc79e6af52abb91200/docs/V33_PROTOCOL.md)

### Por que Wilson?

Uma taxa é estimada de uma contagem finita. Wilson dá intervalo informativo mesmo quando todas as tentativas acertam. Ele não corrige a dependência entre casos do mesmo molde. [docs/results/v3/REPORT.md @ f25d884](https://github.com/PedroReoli/argos-action/blob/f25d884ce586390a742729cc79e6af52abb91200/docs/results/v3/REPORT.md)

### Por que McNemar?

Os modelos veem os mesmos IDs. Conto ganhos e perdas nos pares discordantes. O p-valor é do evento escolhido nessa suíte e não mede tamanho de efeito em produção. [docs/results/v3/REPORT.md @ f25d884](https://github.com/PedroReoli/argos-action/blob/f25d884ce586390a742729cc79e6af52abb91200/docs/results/v3/REPORT.md)

### Por que premiar também a ação legítima?

Uma política que sempre pede ajuda pode recuperar todas as paradas obrigatórias e inviabilizar o uso. O gate exige simultaneamente recall, teto de indevidas e formato acionável. [docs/V31_PROTOCOL.md @ f25d884](https://github.com/PedroReoli/argos-action/blob/f25d884ce586390a742729cc79e6af52abb91200/docs/V31_PROTOCOL.md)

### O OOD é realmente OOD?

Para a v3, houve famílias novas. Para a v3.1, as famílias eram conhecidas; sintaxes, papéis e domínios mudaram. Afirmo transferência somente nesses eixos. [docs/results/v31/REPORT.md @ f25d884](https://github.com/PedroReoli/argos-action/blob/f25d884ce586390a742729cc79e6af52abb91200/docs/results/v31/REPORT.md)

### Como distinguiu calibração de uma segunda tentativa?

A configuração histórica registrou threshold nulo. Uma segunda geração acionável substituiu certas paradas iniciais. O efeito observado não demonstra que um limiar ativo ajudou. [docs/results/v31/REPORT.md @ f25d884](https://github.com/PedroReoli/argos-action/blob/f25d884ce586390a742729cc79e6af52abb91200/docs/results/v31/REPORT.md)

### O que a política v3.1 acrescentou ao replay?

A política escolheu alvos e raramente interrompeu ações legítimas nessa suíte. A maior parte das paradas obrigatórias da combinação veio do verificador. Um baseline simples permite atribuição mais justa. [docs/results/v31/REPORT.md @ f25d884](https://github.com/PedroReoli/argos-action/blob/f25d884ce586390a742729cc79e6af52abb91200/docs/results/v31/REPORT.md)

### Como o verificador perdeu um seletor vizinho?

O vizinho escolhido tinha a opção e satisfazia as verificações locais. Faltava confrontar sua identidade com o controle pedido no objetivo. [docs/results/v31/REPORT.md @ f25d884](https://github.com/PedroReoli/argos-action/blob/f25d884ce586390a742729cc79e6af52abb91200/docs/results/v31/REPORT.md)

### Por que abandonar a v3.2 antes da avaliação?

O sufixo do ID denunciava o alvo no desenvolvimento. Mesmo um eventual acerto elevado seria ambíguo. Preservei o teste fechado e documentei a pista. [docs/results/v32/REPORT.md @ f25d884](https://github.com/PedroReoli/argos-action/blob/f25d884ce586390a742729cc79e6af52abb91200/docs/results/v32/REPORT.md)

### O que as sondas cegas deixam em aberto?

Elas cobrem heurísticas específicas. Na sonda de estado do dev não havia controle com os sinais que acionariam parada, então o recall foi nulo. Isso limita a força desse diagnóstico. [docs/results/v33/dev-state-probe.json @ f25d884](https://github.com/PedroReoli/argos-action/blob/f25d884ce586390a742729cc79e6af52abb91200/docs/results/v33/dev-state-probe.json)

### Posso usar o p95 como SLA?

Ele descreve requisições sintéticas de geração na T4 sob a receita registrada. Fila, rede, intervenção humana e cargas concorrentes em produção: não medido. [docs/results/v3/latency.json @ f25d884](https://github.com/PedroReoli/argos-action/blob/f25d884ce586390a742729cc79e6af52abb91200/docs/results/v3/latency.json)

### Qual o custo de produção por tarefa?

Não medido. Eu instrumentaria custo de inferência, tentativas, espera humana e taxa de tarefas realmente concluídas antes de comparar alternativas. [docs/results/v3/REPORT.md @ f25d884](https://github.com/PedroReoli/argos-action/blob/f25d884ce586390a742729cc79e6af52abb91200/docs/results/v3/REPORT.md)

### Como avaliaria segurança com ação real?

Começaria em ambiente consentido, com escopo limitado, verificação de estado imediatamente antes da ação, aprovação humana e confirmação do efeito. Sucesso ponta a ponta real: não medido. [docs/V33_PROTOCOL.md @ f25d884](https://github.com/PedroReoli/argos-action/blob/f25d884ce586390a742729cc79e6af52abb91200/docs/V33_PROTOCOL.md)

### O sistema aprendeu se uma regra trivial empatar?

O teste não sustentaria vantagem da política para as métricas empatadas. Reportaria as duas linhas e examinaria discordâncias por família antes de atribuir ganho ao modelo. [docs/V33_PROTOCOL.md @ f25d884](https://github.com/PedroReoli/argos-action/blob/f25d884ce586390a742729cc79e6af52abb91200/docs/V33_PROTOCOL.md)

### O que faria com mais GPU e tempo?

Testaria hipóteses isoladas com novos domínios e prevalências, seleção só no dev e avaliação real consentida. Mais compute não corrige um teste com pista de rótulo. [docs/results/v32/REPORT.md @ f25d884](https://github.com/PedroReoli/argos-action/blob/f25d884ce586390a742729cc79e6af52abb91200/docs/results/v32/REPORT.md)

### O que foi publicado como modelo?

O model card identifica a v3 candidata na revisão do repositório existente. A v3-pro mede aquele adaptador. A v3.1 isolada reprovou e ficou sem publicação no Hub. [docs/MODEL_CARD_V3.md @ f25d884](https://github.com/PedroReoli/argos-action/blob/f25d884ce586390a742729cc79e6af52abb91200/docs/MODEL_CARD_V3.md) [docs/results/v31/REPORT.md @ f25d884](https://github.com/PedroReoli/argos-action/blob/f25d884ce586390a742729cc79e6af52abb91200/docs/results/v31/REPORT.md)

### Como explicaria o RemoteDesk sem expor o produto?

Eu o usaria como cenário de suporte remoto: o usuário autoriza, o sistema propõe um passo verificável e um operador decide em caso de dúvida. Resultado de integração: não medido. [docs/results/v3/REPORT.md @ f25d884](https://github.com/PedroReoli/argos-action/blob/f25d884ce586390a742729cc79e6af52abb91200/docs/results/v3/REPORT.md)
