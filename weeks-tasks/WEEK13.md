# Week 13

## Objetivo

Explicar o modelo final: **permutation importance, SHAP e LIME** — globais e locais, salvos
como imagens em `results/explain_<run>/` (notebook `Practical/W13/notebooks/14_explanations.ipynb`).

O `15_few_shot.ipynb` é só uma demonstração do conceito de *few-shot learning*: o próprio
notebook diz "no pipeline change, no challenges", então nada dele entra no pipeline.

---

## Required steps (no pipeline)

1. **`src/explain.py`** (novo) — as nove funções do notebook: `input_columns`, `model_input`,
   `permutation_importances`, `shap_explanation`, `lime_explanations`, `plot_rankings`,
   `plot_person`, `explain_global`, `explain_rows`. No topo, `matplotlib.use("Agg")` para
   salvar os gráficos sem abrir janela.
2. **`config.yaml`** — seção nova `explain` (ao lado de `anomaly` e `output`), com `enabled`
   ligado nesta semana (a semana 11 deixou o `anomaly` em `none`, mas aqui a explicação é o
   próprio entregável); `enabled: false` serve para runs rápidos de tuning.
3. **`main.py`** — depois do scoreboard, se `explain.enabled`: chamar `explain_global` e
   `explain_rows` (com o `df_clean` para achar os ids), imprimir o resultado no relatório e
   salvar os gráficos em `results/explain_<run>/`.
4. **`requirements.txt`** — `shap`, `lime`, `matplotlib`.
5. Rodar `python main.py` e conferir os gráficos. Dica do notebook: com
   `tuning.enabled: false` cada run leva segundos (a permutation importance refita o pipeline
   uma vez por fold).

> Decisão de design: a seção `explain` fica **ligada** por padrão (o pipeline da semana 13 já
> explica o modelo final quando roda; `enabled: false` para runs rápidos) e as explicações são do
> **modelo final** (refit no dev set inteiro, o mesmo que o `predict.py` usa), não de um fold.

---

## README

- **Pipeline progress**: linha da semana 13 na tabela (o que a seção `explain` adiciona).
- **As 3 features mais importantes** por permutation importance e por SHAP. A ordem é a mesma?
  Se não, por quê?
- **Duas pessoas explicadas em palavras simples** (uma de probabilidade alta, outra baixa), com
  SHAP e com LIME. As duas concordam entre si? A fidelidade do LIME é suficiente para confiar
  nele?

---

## Other challenges (opcionais)

- **`predict.py --explain`**: as 3 maiores contribuições SHAP de cada pessoa viram colunas
  extras do arquivo de saída (ex.: `reason_1 = "priors_count (+0.20)"`) — é o que um usuário do
  modelo realmente veria.
- **Fairness por raça**: raça nunca é feature, mas o modelo pode estar usando um **proxy**?
  Média de `|SHAP|` por feature em cada grupo (`extras_dev["race"]`) e as taxas de falso
  positivo/negativo por grupo, das predições out-of-fold. 🤔 Palpite antes de rodar: as
  explicações vão parecer diferentes entre os grupos?
- **Estabilidade do LIME**: quantas seeds até os top 3 features pararem de mudar? O
  `num_features` muda a resposta?
- **Features correlacionadas**: embaralhar `age` e `age_cat` **juntas** (uma permutation
  importance para o par) — o par é mais importante que a soma dos dois?
- **Explicar o outro modelo**: o Adult (`config_adult.yaml`) ou o multiclass `score_text`.
  No multiclass o SHAP devolve um conjunto de valores por classe: explicar uma classe por vez.

---

## O que a semana adiciona ao pipeline

`src/explain.py` (explicações globais e locais do modelo final), a seção `explain` no
`config.yaml`, a chamada no `main.py` e três pacotes no `requirements.txt`.
