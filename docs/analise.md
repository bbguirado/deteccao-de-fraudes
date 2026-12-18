# Metodologia e resultados da detecção de fraudes

[Início](../README.md) · [Notebook executado](../notebooks/fraude.ipynb)

## Preparação e mudanças em relação à aula

- Verifiquei os valores ausentes e removi 1.081 cópias exatas antes da divisão. Isso reduz o risco de avaliar exemplos já vistos, embora duas operações legítimas possam ser idênticas.
- Reservei 60% para treino, 20% para validação e 20% para teste, com estratificação e semente 42. Mantive `Time` e os 28 componentes PCA, substituí `Amount` por `log1p(Amount)` e ajustei o `StandardScaler` dentro de cada pipeline.
- Além da Logistic Regression de referência, incluí a Random Forest com pesos balanceados no pipeline e testei dois limiares nos três modelos. No XGBoost, o GridSearchCV comparou quatro combinações de profundidade e peso da fraude pelo recall médio em três divisões do treino.
- Separei a escolha do limiar da busca de hiperparâmetros. Para o XGBoost, priorizei o F1 na validação para equilibrar a cobertura de fraudes e a confiabilidade dos alertas.

## Resultados no teste

Das 56.746 transações, 95 eram fraudes. O recall mede a parcela dessas 95 que o modelo encontrou. A precisão mede a parcela de alertas confirmados. O F1 combina as duas taxas pela média harmônica.

| Modelo              | Limiar | Recall | Precisão |     F1 | Fraudes detectadas | Falsos alertas |
| ------------------- | -----: | -----: | --------: | -----: | -----------------: | -------------: |
| Logistic Regression |    0,5 | 58,95% |    86,15% | 0,7000 |                 56 |              9 |
| Logistic Regression |    0,3 | 64,21% |    84,72% | 0,7305 |                 61 |             11 |
| Random Forest       |    0,5 | 72,63% |    92,00% | 0,8118 |                 69 |              6 |
| Random Forest       |    0,3 | 80,00% |    81,72% | 0,8085 |                 76 |             17 |
| XGBoost             |    0,5 | 76,84% |    82,02% | 0,7935 |                 73 |             16 |
| XGBoost             |    0,3 | 80,00% |    66,09% | 0,7238 |                 76 |             39 |

**A Random Forest com corte 0,5 teve o maior F1** tanto na validação quanto no teste. Se a equipe priorizar cobertura, a Random Forest a 0,3 capturou mais sete fraudes ao custo de 11 alertas falsos adicionais. No mesmo corte, o XGBoost encontrou a mesma quantidade de fraudes, com 22 alarmes falsos a mais.

Para o **XGBoost explicado abaixo**, escolhi 0,5 porque seu F1 de validação foi 0,8241 contra 0,7210 em 0,3. No teste, baixar o corte recuperou três fraudes e acrescentou 23 alarmes falsos. A curva precisão-recall mostra esse custo com mais clareza do que a ROC, cuja taxa de falsos positivos usa 56.651 operações legítimas como denominador.

## Por que a transação 33276 gerou alerta?

Entre as fraudes detectadas pelo XGBoost, essa foi a mais próxima do limiar. O escore chegou a 0,63765. No gráfico SHAP, V14 (+3,63), V4 (+1,17) e V12 (+1,09) elevaram a saída, enquanto V10 (−1,08) a reduziu. As contribuições estão em log-odds. V14 também liderou o ganho médio global. Como os componentes foram anonimizados por PCA, não dá para atribuir o alerta a um comportamento específico do cliente.

Uma divisão aleatória com 95 fraudes no teste deixa incerteza sobre o desempenho futuro. O próximo passo seria repetir a avaliação em ordem temporal e estimar o custo de revisar cada alerta.
