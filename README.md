# Detecção de Fraude em Transações de Cartão de Crédito

Projeto prático de Machine Learning voltado à **detecção de anomalias/fraudes em transações reais de cartão de crédito**, desenvolvido como Desafio de Projeto da **DIO** (*Detecção de Anomalias em Transações em Python*).

O notebook completo — **executado do início ao fim sem erros e com todas as tabelas e curvas salvas** — está em [`deteccao_fraude_cartao_credito.ipynb`](./deteccao_fraude_cartao_credito.ipynb) e carrega os dados diretamente pela URL oficial (sem versionar o CSV, que ultrapassa 100 MB).

---

## 1. O Problema e Por Que a Acurácia Engana

A base contém **`284.807` transações reais** de cartão de crédito com as colunas:

- **`Time`**: tempo decorrido (em segundos) desde a primeira transação da base (`0` a `172.792 s`);
- **`Amount`**: valor monetário da transação (`0,00` a `25.691,16`, mediana `22,00`, média `88,35`);
- **`V1` a `V28`**: variáveis anônimas resultantes de transformação PCA para preservação de privacidade;
- **`Class`**: variável-alvo (`0` = transação normal, `1` = fraude).

O desafio central é o **desbalanceamento extremo**: **`284.315` transações normais (`99,8273%`)** contra apenas **`492` fraudes (`0,1727%`)**.

- Um classificador ingênuo (`DummyClassifier`) que prevê *"não é fraude"* para tudo alcança **`99,83%` de acurácia**, mas captura **0 das 98 fraudes** do conjunto de teste (`recall = 0,0000`, `F1 = 0,0000`, `PR-AUC = 0,0017`).
- Por isso, a avaliação sai da acurácia e foca na **classe de fraude (`Class = 1`)**:
  - **Recall (Sensibilidade):** entre todas as fraudes reais, quantas o modelo encontrou? (reduz prejuízo financeiro direto);
  - **Precisão:** entre todas as transações marcadas como fraude, quantas eram realmente fraude? (reduz bloqueios indevidos de clientes legítimos);
  - **F1-Score:** média harmônica que equilibra precisão e recall;
  - **PR-AUC (Average Precision):** métrica mais informativa que a ROC-AUC em problemas muito desbalanceados, pois foca na classe minoritária.

---

## 2. Base de Dados

Os dados são lidos diretamente pelo `pandas.read_csv` no notebook, sem download local ou envio ao GitHub:

```text
https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv
```

---

## 3. Preparação dos Dados

1. **Análise Exploratória (EDA):** inspeção de tipos, dimensões (`284.807 × 31`), valores ausentes (**`0`** nulos), registros duplicados (**`1.081`**, mantidos para preservar eventos reais potencialmente repetidos, como cobranças em sequência) e proporção de classes com `value_counts(normalize=True)`, além de gráficos de `Amount`, `Time` (hora do ciclo de 24h) e desbalanceamento.
2. **Transformação de Valor:** criação de `Amount_log = np.log1p(Amount)` para reduzir a assimetria à direita e lidar com transações de valor zero com segurança. A coluna original `Amount` foi removida da matriz de entrada (`X` final com `30` features).
3. **Divisão Estratificada (antes do escalonamento):** `train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)` para preservar a proporção de fraudes e **evitar vazamento de dados (*data leakage*)**:
   - **Treino:** `227.845` transações | **`394` fraudes (`0,1729%`)**
   - **Teste:** `56.962` transações | **`98` fraudes (`0,1720%`)**
4. **Padronização sem vazamento:** `StandardScaler` ajustado exclusivamente no treino e encapsulado dentro de `Pipeline` (incluindo durante o `GridSearchCV` e o reamostramento).

---

## 4. Comparação entre os Modelos

Resultados reais obtidos no conjunto de teste (**`56.962` transações, `98` fraudes**), ordenados por **Recall (Fraude)** e **PR-AUC (AP)**:

| Modelo | Limiar | Acurácia | Precisão (Fraude) | Recall (Fraude) | F1-Score (Fraude) | ROC-AUC | PR-AUC (AP) | Tempo (s) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| LogReg + SMOTE (Oversampling) | `0.5` | `0.9742` | `0.0581` | **`0.9184`** | `0.1093` | `0.9710` | `0.7215` | `3.13` |
| LogReg + RandomUnderSampler | `0.5` | `0.9591` | `0.0373` | **`0.9184`** | `0.0717` | `0.9766` | `0.6067` | `0.21` |
| RF GridSearch (`max_depth=8, min_samples_leaf=5`) | `0.3` | `0.9967` | `0.3271` | `0.8878` | `0.4780` | `0.9744` | `0.8168` | — |
| **XGBoost (`scale_pos_weight = 577.29`)** | **`0.5`** | `0.9992` | `0.7167` | `0.8776` | `0.7890` | **`0.9844`** | **`0.8645`** | `8.64` |
| RF GridSearch (`max_depth=8, min_samples_leaf=5`) | `0.5` | `0.9990` | `0.6720` | `0.8571` | `0.7534` | `0.9744` | `0.8168` | — |
| Random Forest (`class_weight='balanced'`) | `0.5` | `0.9994` | **`0.8404`** | `0.8061` | **`0.8229`** | `0.9732` | `0.8314` | `145.43` |
| Regressão Logística (baseline ML) | `0.5` | `0.9992` | `0.8312` | `0.6531` | `0.7314` | `0.9595` | `0.7386` | `2.52` |
| DummyClassifier (baseline ingênuo) | `0.5` | `0.9983` | `0.0000` | `0.0000` | `0.0000` | `0.5000` | `0.0017` | `0.04` |

### Principais destaques
- **Melhor modelo geral para produção:** **XGBoost (`scale_pos_weight`, limiar `0.5`)** — maior **PR-AUC (`0,8645`)**, maior **ROC-AUC (`0,9844`)**, captura **`86` de `98` fraudes** com apenas `34` falsos alarmes em `56.962` transações, treinando em **`8,64s`**.
- **Melhor F1-Score isolado:** **Random Forest (`balanced`, limiar `0.5`)** — **F1 = `0,8229`**, com maior precisão (`0,8404`).
- **Balanceamento (Undersampling vs Oversampling com Regressão Logística):** ambos atingiram **`0,9184` de recall**, mas com queda drástica na precisão. Entre os dois, **SMOTE** superou o **RandomUnderSampler** em precisão (`0,0581` vs `0,0373`), F1 (`0,1093` vs `0,0717`) e PR-AUC (`0,7215` vs `0,6067`).
- **`GridSearchCV` (Random Forest em `Pipeline`, `scoring='recall'`):** encontrou `{'clf__max_depth': 8, 'clf__min_samples_leaf': 5}` (recall médio na CV = `0,8046`).

---

## 5. Limiar de Decisão e Explicabilidade (SHAP)

### Comparação de limiares de decisão (`98` fraudes no teste)

| Modelo | Limiar | Precisão | Recall | F1 | Fraudes Capturadas (VP) | Fraudes Perdidas (FN) | Falsos Alarmes (FP) |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Regressão Logística | `0.5` | `0.8312` | `0.6531` | `0.7314` | `64` | `34` | `13` |
| Regressão Logística | `0.3` | `0.7556` | `0.6939` | `0.7234` | `68` | `30` | `22` |
| Regressão Logística | `0.2` | `0.7347` | `0.7347` | `0.7347` | `72` | `26` | `26` |
| Random Forest (`balanced`) | `0.5` | `0.8404` | `0.8061` | `0.8229` | `79` | `19` | `15` |
| **Random Forest (`balanced`)** | **`0.3`** | `0.6911` | **`0.8673`** | `0.7692` | **`85`** | `13` | `38` |
| Random Forest (`balanced`) | `0.2` | `0.5337` | `0.8878` | `0.6667` | `87` | `11` | `76` |
| **XGBoost (`weighted`)** | **`0.5`** | **`0.7167`** | **`0.8776`** | **`0.7890`** | **`86`** | `12` | `34` |
| XGBoost (`weighted`) | `0.3` | `0.5409` | `0.8776` | `0.6693` | `86` | `12` | `73` |
| XGBoost (`weighted`) | `0.2` | `0.4322` | `0.8776` | `0.5791` | `86` | `12` | `113` |

- **Limiar escolhido:** **`0.3` para o Random Forest (`balanced`)** (ganha `+6` fraudes detectadas, elevando o recall de `0,8061` para `0,8673` com apenas `38` falsos alarmes no total) e **`0.5` para o XGBoost (`weighted`)** (reduzir para `0.3` manteve exatamente as mesmas `86/98` fraudes capturadas, mas mais que dobrou os falsos alarmes de `34` para `73`).

### O que o SHAP mostrou
Aplicando `shap.TreeExplainer` no modelo **XGBoost** sobre uma amostra estratificada de **`598` transações** (`98` fraudes reais do teste + `500` normais):

- **Análise global (`SHAP Bar — mean(|SHAP value|)`):**
  1. **`V14`** (`+2,10`) — valores **baixos** empurram fortemente para fraude
  2. **`V4`** (`+1,50`) — valores **altos** empurram para fraude
  3. **`V10`** (`+0,86`) — valores **baixos** empurram para fraude
  4. **`V12`** (`+0,81`) — valores **baixos** empurram para fraude
  5. **`V3`** (`+0,54`) — valores **baixos** empurram para fraude
  6. `V8` (`+0,47`), `V16` (`+0,42`), `V11` (`+0,42`), `V7` (`+0,39`), `V18` (`+0,36`)
  - *Também entre as Top 14:* `V26` (`+0,35`), **`Amount_log` (`+0,33`)**, **`Time` (`+0,32`)** e `V15` (`+0,32`).
- **Análise local (`SHAP Waterfall`):** na fraude real de índice **`77682`** (`Amount = 1,00`, probabilidade prevista **`1,0000`**, saindo de `E[f(X)] = 1,969` para `f(x) = 10,351`), os maiores fatores que elevaram a chance de fraude foram **`V14 = -7,14` (`+2,85`)**, **`V10 = -9,332` (`+1,33`)**, **`V4 = 5,508` (`+1,31`)**, **`V12 = -7,743` (`+1,16`)**, `V16 = -6,599` (`+0,69`) e `V7 = -11,724` (`+0,69`), contra pequenos empurrões para normal de `V5 = -6,037` (`-0,37`) e `V15 = 1,186` (`-0,35`).

---

## 6. O Que Mudou em Relação ao Que a Expert Fez

- **Baseline ingênuo (`DummyClassifier`):** incluído para demonstrar numericamente que `99,83%` de acurácia não detecta nenhuma fraude (`recall = 0,0000`).
- **Prevenção rigorosa de vazamento de dados (*data leakage*):** a divisão treino/teste com `stratify=y` acontece **antes** do `StandardScaler`, e o escalonamento fica encapsulado em `Pipeline` durante o `GridSearchCV` e o reamostramento.
- **Métrica complementar PR-AUC (Average Precision):** adicionada junto da ROC-AUC para facilitar a comparação objetiva em base desbalanceada.
- **Comparação de balanceamento (`RandomUnderSampler` vs `SMOTE`):** implementada dentro de `imblearn.pipeline.Pipeline` para testar na prática qual técnica entrega melhor recall e precisão sem contaminar o conjunto de teste.
- **Random Forest em `Pipeline` com `GridSearchCV` e ajuste de limiar:** seguindo a sugestão de evolução do desafio, otimizando `scoring='recall'` com validação cruzada estratificada.
- **Explicabilidade global e local com SHAP:** além dos gráficos `beeswarm` e `bar`, foi incluído o gráfico `waterfall` explicando uma fraude real específica (`índice 77682`).

---

## 7. Como Executar

### No Google Colab (recomendado)
1. Faça upload do arquivo `deteccao_fraude_cartao_credito.ipynb` no [Google Colab](https://colab.research.google.com/).
2. Clique em **Ambiente de execução → Executar tudo**.
3. Confira as tabelas e curvas (a etapa do `GridSearchCV` do Random Forest leva cerca de 15–20 min na CPU gratuita do Colab).

### Localmente
```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
# source .venv/bin/activate

pip install -r requirements.txt
jupyter notebook deteccao_fraude_cartao_credito.ipynb
```

---

## 8. Estrutura do Repositório

- `deteccao_fraude_cartao_credito.ipynb` — notebook completo com todas as saídas, tabelas e gráficos salvos
- `README.md` — documentação e análise dos resultados
- `requirements.txt` — dependências do projeto
- `.gitignore` — impede o envio acidental de `creditcard.csv` e arquivos temporários
