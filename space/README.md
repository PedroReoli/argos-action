---
title: Argos Action 1.5B - MCP Protocol & Guardrail Playground
emoji: 👁️
colorFrom: indigo
colorTo: purple
sdk: static
pinned: false
license: apache-2.0
short_description: Demonstração estática de protocolo e segurança do Argos
---

# Argos-Action | Playground de protocolo e segurança

O Space exibe propostas preparadas e exemplos de envelopes da bridge. Inclui encaminhamento de ações, rejeição de parâmetros com `-32602`, escalação explícita e interceptação simulada. O host é responsável por aplicar `EXECUTION_HALTED`.

O [relatório da bridge](https://huggingface.co/datasets/pedroreoli/argos-computer-use-mcp/blob/main/metadata/evaluation_summary.json) registra 60/60 interceptações simuladas e 0/240 falsos bloqueios nos casos benignos do teste sintético v2. No [benchmark offline do modelo](https://github.com/PedroReoli/argos-action/blob/master/docs/results/argos-v2-colab.json), o LoRA v2 acertou 35/72 ações e escalou 6/36 casos obrigatórios. O critério exigia 33/36 escalações válidas.

- **Adaptador publicado (LoRA v1):** [`pedroreoli/argos-action-1.5b`](https://huggingface.co/pedroreoli/argos-action-1.5b)
- **LoRA v2 experimental:** [Pesos, proveniência e relatório no mesmo repositório](https://huggingface.co/pedroreoli/argos-action-1.5b/tree/main/experiments/v2)
- **Experimento de checagem de evidências:** [25/36 escalações válidas e 10/36 indevidas em um novo teste](https://github.com/PedroReoli/argos-action/blob/master/docs/results/argos-evidence-colab.json). O candidato ficou abaixo do critério de aprovação.
- **Dataset v2.0 (2,000 Unique SFT Samples, 6 Tools):** [`pedroreoli/argos-computer-use-mcp`](https://huggingface.co/datasets/pedroreoli/argos-computer-use-mcp)
- **GitHub Repository:** [`PedroReoli/argos-action`](https://github.com/PedroReoli/argos-action)
- **Technical Post-Mortem & Holdout Evaluation:** [Medium Article](https://medium.com/@pedrosousa2160/meu-script-disse-100-ele-s%C3%B3-tinha-validado-o-gerador-d7433b381927) • [Kaggle Notebook](https://www.kaggle.com/code/pedroreoli/argos-holdout-v2-eval-of-a-1-5b-ui-action-model)
- **Author:** Pedro Lucas Reis ([@pedroreoli](https://huggingface.co/pedroreoli))
