# GOA_Dataset_Wine – Seleção de Atributos com Grasshopper Optimization Algorithm

Projeto em Python para estudar **seleção de atributos** na base **Red Wine Quality** utilizando uma implementação própria do **Grasshopper Optimization Algorithm (GOA)**.  
O objetivo é comparar o desempenho de um classificador **RandomForest** quando:

- usa **todos os atributos** (baseline); e
- usa **apenas um subconjunto de atributos** selecionado pelo GOA.

## Estrutura do Projeto

- `baseline_wine.py`  
  Calcula o **baseline** de classificação usando todos os atributos do dataset, com um pipeline:
  - `StandardScaler → RandomForestClassifier`
  - Avaliação por **validação cruzada 5-fold (cv=5)**.

- `goa_wine_custom.py`  
  Implementa o **GOA contínuo em [0,1]^d** para seleção de atributos:
  - Define o classificador base (RandomForest com 100 árvores, `max_depth=10`).
  - Define a função objetivo que combina **erro de classificação** e **número de atributos**, com peso `ALPHA = 0.9` para a acurácia.
  - Executa o GOA (por padrão: `epoch=50`, `pop_size=15`) e avalia o subconjunto de atributos encontrado.

- `experiments_goa_red_wine.py`  
  Executa o GOA **várias vezes** (por padrão, `N_RUNS = 10`), alterando apenas a **seed** do algoritmo, e salva os resultados agregados em:
  - `results_goa_red_wine.csv`

## Dataset

O código espera o arquivo:

- `winequality-red.csv`

Características:

- Base **Red Wine Quality** (vinho tinto).
- Formato CSV com **separador vírgula** (`,`).
- Deve estar na **mesma pasta** dos scripts (`baseline_wine.py`, `goa_wine_custom.py`, `experiments_goa_red_wine.py`).

Modelagem:

- **Alvo (`y`)**: coluna `quality`, com classes inteiras de **3 a 8** (nota de qualidade sensorial do vinho).
- **Atributos (`X`)**: 11 variáveis físico-químicas (por exemplo: `fixed acidity`, `volatile acidity`, `citric acid`, `residual sugar`, `chlorides`, `free sulfur dioxide`, `total sulfur dioxide`, `density`, `pH`, `sulphates`, `alcohol`).


## Requisitos

- Python ≥ 3.10
- Bibliotecas:
  - `numpy`
  - `pandas`
  - `scikit-learn`

### Instalação das dependências (sugestão com venv) e Execução

Dentro da pasta do projeto:

```bash
python -m venv .venv

# Ativar o ambiente virtual:
source .venv/bin/activate      # Linux

# Atualizar pip e instalar dependências
pip install --upgrade pip
pip install numpy pandas scikit-learn

python baseline_wine.py
python goa_wine_custom.py
python experiments_goa_red_wine.py
