# Week 11

## Objetivo

Adicionar **detecção de anomalia** ao pipeline como mais uma feature (unsupervised
outlier score) e testar, de forma honesta, se isso melhora o modelo no COMPAS — em vez
de assumir que sim.

---

## Required steps (no pipeline)

1. Adicionar a classe `AnomalyScore` em `src/preprocessing.py` e o argumento
   `anomaly_config` em `build_pipeline()` (`src/model.py`).
2. Adicionar a seção `anomaly` no `config.yaml` e passá-la pelo `main.py`; registrar o
   método na linha do `runs.csv` (scoreboard).
3. Checar que `predict.py` continua devolvendo **20 linhas** para `data/compas_new_people.csv`.
4. 🤔 **Será que ajuda no COMPAS?** Antes de rodar, escrever o palpite no README: o score
   de anomalia vai melhorar o modelo? As pessoas que reincidem são as outliers?
   - Depois checar: com que frequência as pessoas mais incomuns (top 5% pelo score)
     reincidem, comparado ao restante?
   - Rodar `main.py` três vezes (`none`, `isolation_forest`, `lof`).
   - README: o palpite estava certo? O score ajudou, e por quê (ou por que não)?

---

## Como ficou implementado

- **`src/preprocessing.py`** → `AnomalyScore` (um `TransformerMixin`): ajusta um detector
  não supervisionado (`IsolationForest` ou `LocalOutlierFactor`) na matriz já pré-processada
  e, no `transform`, anexa o `decision_function` (menor = mais anômalo) como uma coluna extra.
  - LOF usa `novelty=True` de propósito: o LOF padrão só faz `fit_predict` e não consegue
    pontuar dados novos, o que quebraria o `predict.py`.
- **`src/model.py`** → `build_pipeline(..., anomaly_config=None)`: insere a etapa `anomaly`
  **depois** da seleção de features (e antes do modelo), então o score é sempre incluído
  quando o método ≠ `none` — a comparação `none` vs `isolation_forest` vs `lof` é limpa
  (a única diferença é a presença/tipo do score).
- **`config.yaml`** → seção `anomaly` (`method`, `contamination`, `random_state`), default `none`.
- **`main.py`** → passa `anomaly_config` para `build_pipeline` e grava `anomaly` no scoreboard.

> Decisão de design: o score de anomalia é calculado **sobre as features selecionadas**
> (nesta semana, `age` e `priors_count`), não sobre o espaço bruto completo. Isso mantém a
> comparação A/B limpa e não quebra o relatório de "features mantidas". A consequência é que
> o score é uma função não-linear de `age`+`priors` — informação que um modelo de árvore já
> consegue extrair sozinho.

---

## Resultados

Score de anomalia calculado nas features selecionadas (`age`, `priors_count`). Reincidência
do top 5% mais anômalo vs resto (dev set, taxa-base 45%):

| Método | Reincidência top 5% | Reincidência resto |
|---|---|---|
| IsolationForest | 0.772 | 0.434 |
| LocalOutlierFactor | 0.440 | 0.451 |

F1 (selection metric) após `python main.py` × 3 (mesmo modelo/folds/seleção, 30 trials nested CV):

| Método | F1 tuned (média ± std) | F1 untuned |
|---|---|---|
| none | 0.622 ± 0.015 | 0.590 |
| isolation_forest | 0.605 ± 0.023 | 0.582 |
| lof | 0.623 ± 0.017 | 0.588 |

`predict.py` devolveu **20 linhas** para `data/compas_new_people.csv` nos três métodos.

## Conclusões

- **O palpite estava certo: o score não ajudou.** IsolationForest piorou um pouco
  (0.622 → 0.605 tuned), LOF ficou empatado (0.622 vs 0.623). Tudo dentro do ruído do CV
  (±0.02) → "sem ganho, possivelmente leve piora".
- **Por quê:** o score é uma função quase determinística de `age` e `priors_count`, exatamente
  as features que o XGBoost já usa com splits não-lineares. Para um modelo flexível (árvore),
  não há informação nova.
- **Nuance interessante:** mesmo o IsolationForest tendo top-5% reincidindo a 77% (vs 43%),
  isso não vira ganho de modelo — o sinal já está nas features brutas que geram esses outliers.
- **Quando o score compensaria:** só se capturasse estrutura que o modelo não alcança pelas
  features brutas (ex.: modelo linear, ou outlier-ness num espaço de features muito maior).
- **Veredito:** manter detecção de anomalia **desligada** no COMPAS. LOF usa `novelty=True`,
  então `predict.py` continua funcionando (20 linhas) sem quebrar o fit-predict-only do LOF padrão.
