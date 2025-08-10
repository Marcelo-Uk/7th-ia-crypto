# Projeto de Previsão de Preços de Criptomoedas

Este projeto tem como objetivo construir um modelo preditivo para preços de criptomoedas, utilizando tanto uma abordagem de regressão linear quanto uma rede neural MLP (Perceptron de Múltiplas Camadas). O projeto também inclui uma interface visual construída com Flask, permitindo a exibição de gráficos interativos com previsões para diferentes criptomoedas.

## Objetivos do Projeto

1. **Análise Inicial dos Dados**
   - Coletar dados de pelo menos 10 criptomoedas e construir um dataset com as principais features para modelos preditivos.
   - Gerar estatísticas básicas (valor mínimo, média, desvio padrão) para cada criptomoeda.
   
2. **Regressão Linear**
   - Ajustar um modelo de regressão linear do tipo `y = ax + b` para cada criptomoeda.
   - Avaliar o desempenho do modelo calculando o erro quadrático médio (MSE).
   
3. **Generalização do Modelo**
   - Verificar o desempenho de prever o valor de uma criptomoeda utilizando o modelo de outra criptomoeda.
   
4. **Gráficos Comparativos**
   - Plotar gráficos comparando os valores reais com os valores preditos pelas duas abordagens (regressão linear e MLP).
   
5. **Rede Neural MLP**
   - Implementar uma rede neural MLP para prever o preço de uma criptomoeda.
   - Comparar o desempenho da rede neural com o modelo linear.

## Tecnologias Utilizadas

- **Linguagem**: Python
- **Framework Web**: Flask
- **Bibliotecas para Ciência de Dados**:
  - `pandas`: Manipulação e análise dos dados
  - `numpy`: Operações matemáticas e arrays numéricos
  - `scikit-learn`: Modelos de aprendizado de máquina (regressão linear e MLP)
  - `plotly`: Geração de gráficos interativos
  - `tensorflow`: Construção de modelos de redes neurais
- **Ambiente Web**: HTML, CSS (com Bootstrap)

## Instalação do Projeto

### Pré-requisitos

Certifique-se de ter o Python 3.x instalado em sua máquina. Você também precisará instalar as seguintes dependências.

### Passos para Instalação

1. Navegue até o diretório do projeto
2. Instale as dependências listadas no arquivo requirements.txt: pip install -r requirements.txt
3. Inicie o servidor Flask: python criptomoedas_flask.py

### Estrutura do Projeto

criptomoedas-flask/
│
├── dados/                     # Pasta contendo os arquivos CSV com os dados das criptomoedas
├── templates/                  # Arquivos HTML para renderização
│   ├── index.html              # Página principal exibindo as estatísticas das criptomoedas
│   └── graficos.html           # Página que exibe o gráfico de previsão de uma criptomoeda
├── criptomoedas_flask.py       # Código principal da aplicação Flask
└── README.md                   # Arquivo com as instruções do projeto (este arquivo)
