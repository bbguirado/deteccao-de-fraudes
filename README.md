# Detecção de fraude em cartões de crédito

![Python](https://img.shields.io/badge/Python-3.15.3-306998) ![Modelagem](https://img.shields.io/badge/scikit--learn-1.10.0-orange) ![Painel](https://img.shields.io/badge/Streamlit-local-red)

Quantas fraudes uma equipe encontra ao revisar 62 alertas? No período final desta [base pública](https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv), a Random Forest sinalizou **55 das 74 fraudes**, com sete falsos alertas. Outras 19 passaram sem alerta.

## Avaliação temporal

Após remover 1.081 duplicatas, ordenamos as operações por `Time`. Cada instante pertence a um único período. O treino inclui 170.235 operações, a validação 56.745 e o teste 56.746. O pipeline aplica log1p ao valor e ajusta a padronização no treino. A variante com SMOTE cria exemplos apenas durante o ajuste da Logistic Regression.

| Modelo | F1 na validação | Precisão | Recall |
|---|---:|---:|---:|
| Random Forest | 0,8431 | 95,56% | 75,44% |
| Logistic Regression + SMOTE | 0,7835 | 95,00% | 66,67% |
| XGBoost | 0,7391 | 97,14% | 59,65% |
| Logistic Regression | 0,6891 | 66,13% | 71,93% |

Cada modelo usa o limiar de maior F1 na [validação](reports/validacao.csv). A Random Forest venceu com limiar de aproximadamente 0,349879. No [teste](reports/teste.csv), atingiu **F1 de 0,8088**, precisão de 88,71% e recall de 74,32%.

![Matriz de confusão da Random Forest](reports/figures/matriz.png)

As fraudes detectadas somaram 4.793,40 em unidades de Amount. As demais somaram 2.934,27. Com custo unitário por revisão, bloqueio de toda fraude sinalizada e perda integral das demais, o custo simulado é 2.996,27. O painel permite alterar essas hipóteses. Os valores sinalizados representam exposição potencial. A economia efetiva depende da intervenção.

![Distribuição do valor por classe](reports/figures/valores.png)

O gráfico SHAP explica o XGBoost em uma amostra de 1.000 operações do teste. Os componentes PCA anonimizados limitam a interpretação de comportamentos individuais.

![Importância global do XGBoost](reports/figures/shap.png)

## Execução local

Ambiente testado no Windows com Python 3.15.3. Na raiz, crie o ambiente apenas na primeira instalação. Se a pasta já existir, comece pela ativação.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pytest -q
python -m src.train
```

O primeiro treino baixa o CSV para `data/raw/`. Os próximos reutilizam a cópia local. O comando recria a divisão em `data/processed/`, os quatro modelos e limiares em `models/` e as tabelas e figuras em `reports/`. Carregue somente modelos de origem confiável.

## Painel e API

Após o treino, execute cada serviço em um terminal com a mesma venv ativa.

```powershell
python -m streamlit run painel.py --server.address 127.0.0.1
python -m uvicorn src.api:app --host 127.0.0.1
```

Abra o [painel](http://localhost:8501) ou a [documentação interativa](http://127.0.0.1:8000/docs). Para testar `POST /prever` no PowerShell, use este exemplo sintético.

```powershell
$body = @{Time=1; Amount=15; V=@(0)*28} | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/prever -ContentType application/json -Body $body
```

Envie os 28 componentes na ordem V1 a V28. A resposta inclui modelo, escore, corte e alerta. Reinicie a API após treinar novamente para atualizar o modelo em memória.

## Organização e limites

- [Dados](src/data.py), [preparação](src/preprocessing.py), [treino](src/train.py), [avaliação](src/evaluate.py) e [gráficos](src/plots.py) compõem o fluxo temporal.
- [Painel](painel.py) e [API](src/api.py) consomem os resultados locais. Os [testes](tests/test_pipeline.py) verificam períodos, limiar e valores.
- O [notebook original](notebooks/fraude.ipynb) e a [análise histórica](docs/analise.md) preservam o experimento aleatório com 95 fraudes no teste. Para reproduzi-lo, selecione a .venv no Jupyter e execute as células com internet. Os períodos e os parâmetros diferem entre os experimentos.

Antes de usar os alertas em operação, valide o limiar em outras janelas temporais e estime os custos reais de revisão e de bloqueios indevidos. Uma única janela com 74 fraudes limita a precisão das estimativas.
