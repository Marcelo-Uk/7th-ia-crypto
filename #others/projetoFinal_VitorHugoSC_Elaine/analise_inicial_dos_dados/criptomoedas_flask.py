## criptomoedas_flask.py

from flask import Flask, render_template, request
import pandas as pd
import os
import plotly.graph_objs as go
import numpy as np  # Importando NumPy para manipulação de arrays numéricos

from sklearn.linear_model import LinearRegression  # Para realizar regressão linear
from sklearn.neural_network import MLPRegressor  # Para criar o modelo de rede neural (MLP)
from sklearn.metrics import mean_squared_error  # Para calcular o erro quadrático médio (MSE)
from sklearn.model_selection import train_test_split  # Para dividir os dados entre treino e teste

# Inicializa a aplicação Flask
app = Flask(__name__)

# Define o caminho onde os arquivos CSV das criptomoedas estão armazenados
CAMINHO_DADOS = './dados/'

# Função para carregar os dados de um arquivo CSV da criptomoeda
def carregar_dados(arquivo_csv):
    # Carrega o arquivo CSV utilizando pandas
    return pd.read_csv(os.path.join(CAMINHO_DADOS, arquivo_csv))

# Função para calcular estatísticas básicas (mínimo, média, desvio padrão) a partir dos dados da criptomoeda
def calcular_estatisticas(dados, coluna='close'):
    return {
        'minimo': dados[coluna].min(),  # Valor mínimo da coluna de fechamento ('close')
        'media': dados[coluna].mean(),  # Valor médio da coluna de fechamento
        'desvio_padrao': dados[coluna].std()  # Desvio padrão da coluna de fechamento
    }

# Função para treinar o modelo de regressão linear
def regressao_linear(dados, coluna_alvo='close'):
    X = np.arange(len(dados)).reshape(-1, 1)  # Gera uma matriz com os índices de tempo (X = [0, 1, 2, ...])
    y = dados[coluna_alvo].values  # Obtém os valores de fechamento (y)
    modelo = LinearRegression()  # Inicializa o modelo de regressão linear
    modelo.fit(X, y)  # Treina o modelo com os dados de X e y
    previsoes = modelo.predict(X)  # Faz previsões usando o modelo treinado
    erro_mse = mean_squared_error(y, previsoes)  # Calcula o erro quadrático médio (MSE) entre as previsões e os valores reais
    return modelo, previsoes, erro_mse  # Retorna o modelo treinado, as previsões e o erro MSE

# Função para treinar o modelo de rede neural (MLP - Multi Layer Perceptron)
def rede_neural_mlp(dados, coluna_alvo='close'):
    X = np.arange(len(dados)).reshape(-1, 1)  # Gera a mesma matriz de índices de tempo (X = [0, 1, 2, ...])
    y = dados[coluna_alvo].values  # Obtém os valores de fechamento (y)
    # Divide os dados em conjunto de treino e teste (80% treino, 20% teste)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Inicializa a rede neural MLP com 2 camadas ocultas, cada uma com 50 neurônios, e até 1000 iterações
    mlp = MLPRegressor(hidden_layer_sizes=(50, 50), max_iter=1000, random_state=42)
    mlp.fit(X_train, y_train)  # Treina a rede neural com os dados de treino
    
    # Faz previsões com os dados de treino e de teste
    previsoes_train = mlp.predict(X_train)
    previsoes_test = mlp.predict(X_test)
    
    # Previsões para todo o conjunto de dados
    previsoes_mlp = mlp.predict(X)
    # Calcula o erro quadrático médio para o conjunto de treino e teste
    mse_train = mean_squared_error(y_train, previsoes_train)
    mse_test = mean_squared_error(y_test, previsoes_test)
    
    return mlp, previsoes_mlp, mse_test  # Retorna o modelo MLP, as previsões e o erro MSE do teste

# Rota principal que exibe a tabela de estatísticas das criptomoedas
@app.route('/')
def index():
    arquivos_csv = [f for f in os.listdir(CAMINHO_DADOS) if f.endswith('.csv')]  # Lista todos os arquivos CSV no diretório de dados
    estatisticas_gerais = []  # Lista para armazenar as estatísticas de cada criptomoeda

    # Para cada arquivo de criptomoeda, calcula as estatísticas e armazena na lista
    for arquivo in arquivos_csv:
        dados = carregar_dados(arquivo)  # Carrega os dados da criptomoeda
        estatisticas = calcular_estatisticas(dados)  # Calcula as estatísticas básicas
        estatisticas_gerais.append({
            'Criptomoeda': arquivo,
            'Minimo': estatisticas['minimo'],
            'Media': estatisticas['media'],
            'Desvio Padrão': estatisticas['desvio_padrao'],
            'Arquivo': arquivo  # Nome do arquivo para ser utilizado no link do gráfico
        })

    # Renderiza a página index.html, passando as estatísticas das criptomoedas
    return render_template('index.html', criptomoedas=estatisticas_gerais)

# Rota que gera o gráfico de uma criptomoeda selecionada
@app.route('/grafico/<string:arquivo_csv>')
def grafico(arquivo_csv):
    dados = carregar_dados(arquivo_csv)  # Carrega os dados da criptomoeda a partir do arquivo CSV
    
    # Ajusta o modelo de regressão linear com os dados
    modelo_linear, previsoes_linear, mse_linear = regressao_linear(dados)
    
    # Ajusta o modelo de rede neural MLP com os dados
    modelo_mlp, previsoes_mlp, mse_mlp = rede_neural_mlp(dados)
    
    # Cria um gráfico utilizando Plotly
    fig = go.Figure()
    
    # Adiciona a linha dos valores reais de fechamento ao gráfico
    fig.add_trace(go.Scatter(x=dados.index, y=dados['close'], mode='lines', name='Valor Real', line=dict(color='blue')))
    
    # Adiciona a linha das previsões da regressão linear
    fig.add_trace(go.Scatter(x=dados.index, y=previsoes_linear, mode='lines', name='Regressão Linear', line=dict(color='green')))
    
    # Adiciona a linha das previsões da rede neural MLP
    fig.add_trace(go.Scatter(x=dados.index, y=previsoes_mlp, mode='lines', name='MLP', line=dict(color='red')))
    
    # Atualiza o layout do gráfico com títulos e legenda
    fig.update_layout(
        title=f'Previsão de Preço: {arquivo_csv}',  # Título do gráfico com o nome do arquivo CSV da criptomoeda
        xaxis_title='Índice',  # Título do eixo X (representando o tempo ou o índice das observações)
        yaxis_title='Preço de Fechamento',  # Título do eixo Y (representando os preços de fechamento)
        showlegend=True  # Exibe a legenda do gráfico
    )
    
    grafico_html = fig.to_html(full_html=False)  # Converte o gráfico Plotly para HTML para ser exibido na página
    
    # Renderiza a página grafico.html, passando o gráfico gerado e o nome da criptomoeda
    return render_template('grafico.html', grafico=grafico_html, nome_criptomoeda=arquivo_csv)

# Executa a aplicação Flask no modo debug
if __name__ == '__main__':
    app.run(debug=True)
