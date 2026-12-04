# Argos v3.2 | Auditoria antes do treino

**Avaliação final não executada.** O protocolo foi registrado antes da geração e o manifesto congela 120 casos. A auditoria entre conjuntos passou nas comparações de IDs, sequências normalizadas de papéis e trigramas dos rótulos extraídos. Uma inspeção posterior do gerador e dos casos de desenvolvimento revelou uma pista dentro de cada exemplo.

O nome da anotação contém seis caracteres do ID do controle pedido. A rotina que cria essas anotações é compartilhada por desenvolvimento e teste. No desenvolvimento, buscar o controle cujo ID termina com esse fragmento identificou o alvo em **120/120** casos, sem interpretar o objetivo. Isso compromete a interpretação de acerto de alvo e pode afetar a seleção de variantes. O achado não demonstra que algum modelo tenha explorado a pista.

O verificador v3.2 compara papel, nome e escopo com o pedido antes das checagens de estado e opção. No desenvolvimento, 7.200 chamadas locais com propostas de clique preparadas deram p50 de 0,0075 ms e p95 de 0,0151 ms. A medição cobre apenas a função de verificação. [Medições](development-audit.json)

Treino A/B, calibração C, seleção de seed, avaliação ao vivo do modelo, dos sistemas e da regra trivial, Wilson e McNemar dessas linhas e latência do sistema completo: **não medidos**. O experimento foi interrompido antes dessas etapas. Nenhum candidato recebeu aprovação ou reprovação por desempenho.

Uma nova suíte confirmatória precisa sortear IDs e textos auxiliares de maneira independente, testar automaticamente essa independência antes do congelamento e manter uma identidade distinta da suíte já registrada.
