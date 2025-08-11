# Requisitos 

- Python 3.10+
- Git

# Como rodar

1. Abra o seu terminal MINGW64 na pasta escolhida.
2. clone o repositório:

`git clone https://github.com/Marcelo-Uk/7th-ia-crypto.git`

3. Crie o ambiente virtual

`python -m venv venv`
(aguarde, pois leva alguns segundos)

4. Ative o ambiente virtual

`source venv/scripts/activate`
(esse é o comando usando o MINGW64, em outros bashes pode ser diferente)

5. Instale as dependências necessárias

`pip install -r requirements.txt`

6. depois de instalar, abra o vscode para ver os scripts:

`code .`

7. Execute o jupyter lab para rodar o script no browser

`jupyter lab`

8. Para rodar o projeto todo no jupyter, clique na primeira célula, depois acesse o menu:

`"Kernel" > "Restart Kernel and Run All Cells..."`


# O que o projeto faz:

Este é um pipeline de aprendizado de máquina para prever o comportamento do preço da Dogecoin (DOGE) no dia seguinte (D+1). O modelo principal é uma Rede Neural MLP (Multilayer Perceptron). O notebook implementa: exploração dos dados, criação do alvo em retorno percentual, engenharia de features, divisão temporal correta, padronização, treino com boas práticas, avaliação contra baselines, calibração pós-treino e artefatos para inferência diária. Também inclui análises pedidas em aula (variação diária e correlação) e, opcionalmente, uma matriz de confusão direcional (subiu/caiu).

# Preparação do ambiente e reprodutibilidade

Carrego as bibliotecas (Pandas, NumPy, scikit-learn, TensorFlow e Matplotlib) e fixo seeds (NumPy/TensorFlow) para reprodutibilidade. Defino utilitários de métrica (RMSE e MAE) e garanto a existência da pasta models/ para salvar o que for treinado.
Motivo: resultados consistentes e projeto organizado.

# Carregamento do dataset e inspeção inicial

O notebook localiza automaticamente DOGE.csv (em ./data ou ../data), interpreta date como data, define-a como índice temporal e ordena por tempo. Exibo amostras e estatísticas descritivas e ploto a série de preço de fechamento.
Motivo: validar estrutura, formato e integridade do dado antes de modelar.

# EDA da variação diária (exigência do professor)

Crio a coluna ret_1d = close.pct_change() (a primeira linha recebe 0, pois não há dia anterior). Ploto a série de retornos e seu histograma.
Motivo: mostrar a variação percentual dia a dia e justificar o uso de retorno como alvo do modelo.

# Parâmetros do experimento

Configuro:

    Alvo: TARGET_MODE = "return" (prever retorno de D+1, a “lucratividade” mencionada em aula).

    Lags: até MAX_LAG = 30.

    Divisão temporal: treino/validação/teste = 70% / 15% / 15%.

    Treino: learning rate, batch size e número de épocas.
    Motivo: facilitar reexecuções/experimentos sem reescrever código.

# Engenharia de features e criação do alvo

Tudo é encapsulado em prepare_dataset(...), que devolve X (features), y (alvo) e o DataFrame enriquecido:

Features (usam apenas informação até t):

    Memória da série: close_lag1 … close_lag30.

    Variações: ret_1d, ret_3d, ret_7d, ret_14d.

    Estatísticas de janela: sma_7, std_14, std_7, std_30 (volatilidade).

    Tendência: ema_9, ema_21 e ema_ratio_9_21 (relação curto×médio prazo).

    Amplitude intradiária: hl_range = (high − low)/close.

    ATR(14): a partir do True Range (captura amplitude com gaps).

    Sazonalidade semanal: one-hot do dia da semana (dow_*).

Alvo (y):

    Retorno de D+1: y = close.pct_change().shift(-1).

Ao final, removo NaN de janelas, descarto colunas textuais/auxiliares caso existam (ex.: ticker, symbol, tr) e garanto que X é totalmente numérico, prevenindo erros no scaler.
Motivo: features relevantes, sem vazamento de informação (t → t+1) e prontas para algoritmos numéricos.

# Relação entre features e o alvo (correlação)

Calculo a matriz de correlação (Pearson) entre todas as features e o alvo, ordeno as top-15 por |coeficiente| e apresento um gráfico horizontal. Também computo Spearman (opcional) para relações monotônicas não lineares.
Motivo: justificar a seleção de variáveis e mostrar quais atributos se relacionam com o retorno de D+1 (coeficientes próximos de +1: relação direta; próximos de −1: relação inversa).

# Divisão temporal e padronização

Faço o split temporal (70/15/15) sem embaralhar. Aplico StandardScaler: fit apenas no treino; transform no val/test.
Motivo: evitar data leakage (informação do futuro no passado) e estabilizar o treinamento da rede.

# (Opcional) Matriz de confusão direcional

Para ilustrar o pedido sobre “matriz de confusão”, crio um alvo binário UP/DOWN a partir do retorno, treino uma regressão logística simples e mostro a matriz de confusão no teste.
Motivo: visão complementar de acerto direcional (embora o projeto principal seja regressão).

# Modelo MLP e treinamento

Defino uma MLP (128 → 64 → 32 → 1) com ReLU e perda Huber (mais robusta a outliers que MSE), otimizador Adam. Uso EarlyStopping (restaura melhores pesos) e ReduceLROnPlateau (reduz learning rate quando a validação estagna). Ploto loss e val_loss.
Motivo: boas práticas que melhoram generalização e evitam overfitting.

# Avaliação no teste (sem calibração) e baselines

Gero previsões no teste. Como o alvo é retorno, converto para preço D+1 por: close_t * (1 + y_pred). Calculo RMSE, MAE e MAPE. Comparo com três baselines de preço:

    Lag-1 (preço de ontem),

    Lag-7 (sazonalidade semanal),

    EMA-3 (média móvel exponencial curta, deslocada para D+1).
    Ploto Real vs Previsto e resumo de resíduos.
    Motivo: evidenciar o ganho real do modelo além da inércia da série.

# Calibração pós-treino (sem tocar no teste)

Usando o conjunto de validação, corrijo viés de subestimação:

    Calibração por viés (offset): calculo bias = mean(y_val − y_pred_val) e somo esse deslocamento às previsões do teste.

    (Opcional) Calibração linear: ajusto y ≈ a*pred + b no val e aplico no teste (corrige inclinação + intercepto).

Recalculo métricas no teste e ploto o gráfico calibrado.
Motivo: remover erro sistemático típico de modelos baseados apenas em histórico de preço, sem contaminar o conjunto de teste.

# Salvamento de artefatos e inferência diária

Salvo:

    Modelo no formato nativo Keras (.keras),

    Scaler (scaler.pkl),

    Parâmetros de calibração (calibration.json com bias, target_mode e max_lag).

Defino a função predict_next_close(...) que:

    recria as mesmas features,

    aplica o mesmo scaler,

    gera a previsão,

    aplica a calibração,

    retorna o preço previsto para D+1.
    Motivo: deixar o projeto pronto para uso recorrente com dados novos (pipeline reprodutível).

# Boas práticas e conformidade

    Variação diária: criada, analisada e plotada (pct_change, 1ª linha = 0).

    Alvo “lucratividade”: retorno de D+1 como y.

    Correlação: matriz e top-15 (Pearson e Spearman).

    Features: lags, volatilidade, momentum, EMAs, amplitude, ATR, sazonalidade — todas calculadas até t para prever t+1.

    Divisão temporal correta e padronização sem vazamento.

    Baselines fortes (lag-1, lag-7, EMA-3) e calibração baseada em validação.

    Matriz de confusão (opcional) para direção UP/DOWN.

# Limitações e próximos passos

Como usamos apenas histórico de preço/volume, o modelo tende a atrasar em rompimentos/notícias. Próximos passos: testar janelas de lags, RSI/MACD, regularização (Dropout/L2), variações de arquitetura, comparar com LSTM/GRU e modelos clássicos (ARIMA/Prophet), e programar recalibração periódica para lidar com drift.
