import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, log_loss, classification_report, confusion_matrix, ConfusionMatrixDisplay
import os
import numpy as np
import copy

def carregar_e_preparar_dados():
    diretorio_atual = os.path.dirname(os.path.abspath(__file__))
    caminho_csv = os.path.abspath(os.path.join(diretorio_atual, '..', 'datasets', 'dataset5', 'dataset.csv'))
    
    if not os.path.exists(caminho_csv):
        print(f"ERRO: Ficheiro não encontrado em {caminho_csv}")
        return None, None, ""
    
    tabela_dados = pd.read_csv(caminho_csv)
    info_texto = f"Dataset carregado: Predict Students' Dropout and Academic Success\nTamanho original: {tabela_dados.shape}\n"

    tabela_dados = tabela_dados.dropna()
    coluna_alvo = 'Target'
    
    colunas_categoricas = tabela_dados.select_dtypes(include=['object']).columns.tolist()
    if coluna_alvo in colunas_categoricas:
        colunas_categoricas.remove(coluna_alvo)
        
    if colunas_categoricas:
        tabela_dados = pd.get_dummies(tabela_dados, columns=colunas_categoricas, drop_first=True)

    X_previsores = tabela_dados.drop(columns=[coluna_alvo])
    y_alvo = tabela_dados[coluna_alvo].astype(str)
    
    info_texto += f"\nClasses a prever (Dropout, Graduate, Enrolled):\n"
    info_texto += y_alvo.value_counts().to_string() + "\n"

    return X_previsores, y_alvo, info_texto

def dividir_balancear_e_normalizar_dados(X_previsores, y_alvo):
    X_temp, X_teste, y_temp, y_teste = train_test_split(X_previsores, y_alvo, test_size=0.20, random_state=42, stratify=y_alvo)
    X_treino, X_val, y_treino, y_val = train_test_split(X_temp, y_temp, test_size=0.25, random_state=42, stratify=y_temp)
    
    info_texto = f"\nInstâncias - Treino: {len(X_treino)} | Validação: {len(X_val)} | Teste: {len(X_teste)}\n"
    info_texto += "-> ENGENHARIA DE DADOS: Normalização Z-Score aplicada a todas as features.\n"
    
    scaler = StandardScaler()
    X_treino_norm = scaler.fit_transform(X_treino)
    X_val_norm = scaler.transform(X_val)
    X_teste_norm = scaler.transform(X_teste)
    
    return X_treino_norm, X_val_norm, X_teste_norm, y_treino, y_val, y_teste, info_texto

def experimento_busca_melhor_mlp(X_treino, X_val, y_treino, y_val, max_epocas=150):
    # Grade de configurações para testar (Variando Camadas, Ativação e Solver)
    configuracoes = [
        {'id': 'MLP1', 'layers': (32,), 'ativacao': 'relu', 'solver': 'sgd'},
        {'id': 'MLP2', 'layers': (64, 32), 'ativacao': 'relu', 'solver': 'sgd'},
        {'id': 'MLP3', 'layers': (128, 64), 'ativacao': 'relu', 'solver': 'sgd'},
        {'id': 'MLP4', 'layers': (128, 64, 32), 'ativacao': 'relu', 'solver': 'sgd'},
        {'id': 'MLP5', 'layers': (64, 32), 'ativacao': 'tanh', 'solver': 'adam'},
        {'id': 'MLP6', 'layers': (128, 64), 'ativacao': 'tanh', 'solver': 'adam'}
    ]
    
    info_texto = "\n--- 1. BUSCA PELA MELHOR ARQUITETURA (GRID SEARCH MANUAL) ---\n"
    info_texto += f"{'ID':<6} | {'Camadas':<15} | {'Ativação':<8} | {'Solver':<6} | {'Época Ideal':<12} | {'Acc Validação':<15}\n"
    info_texto += "-"*75 + "\n"
    
    classes_unicas = np.unique(y_treino)
    
    melhor_acc_geral = 0
    campeao_dados = {}
    
    for conf in configuracoes:
        rede = MLPClassifier(
            hidden_layer_sizes=conf['layers'],
            activation=conf['ativacao'],
            solver=conf['solver'],
            learning_rate_init=0.01 if conf['solver'] == 'sgd' else 0.001,
            momentum=0.9,
            alpha=0.001,
            random_state=42
        )
        
        historico_custo_t, historico_custo_v = [], []
        historico_acc_t, historico_acc_v = [], []
        
        melhor_custo_val_local = float('inf')
        epoca_ideal_local = 1
        melhor_rede_local = None
        
        for epoca in range(1, max_epocas + 1):
            rede.partial_fit(X_treino, y_treino, classes=classes_unicas)
            
            prob_t = rede.predict_proba(X_treino)
            prob_v = rede.predict_proba(X_val)
            
            custo_t = log_loss(y_treino, prob_t)
            custo_v = log_loss(y_val, prob_v)
            
            historico_custo_t.append(custo_t)
            historico_custo_v.append(custo_v)
            
            acc_t = accuracy_score(y_treino, rede.predict(X_treino))
            acc_v = accuracy_score(y_val, rede.predict(X_val))
            
            historico_acc_t.append(acc_t)
            historico_acc_v.append(acc_v)
            
            if custo_v < melhor_custo_val_local:
                melhor_custo_val_local = custo_v
                epoca_ideal_local = epoca
                melhor_rede_local = copy.deepcopy(rede)
                
        # Avalia a acurácia de validação do modelo congelado na melhor época
        acc_val_ideal = accuracy_score(y_val, melhor_rede_local.predict(X_val))
        
        info_texto += f"{conf['id']:<6} | {str(conf['layers']):<15} | {conf['ativacao']:<8} | {conf['solver']:<6} | {epoca_ideal_local:<12} | {acc_val_ideal:.4f}\n"
        
        if acc_val_ideal > melhor_acc_geral:
            melhor_acc_geral = acc_val_ideal
            campeao_dados = {
                'config': conf,
                'rede_ideal': melhor_rede_local,
                'rede_final_overfit': rede,
                'epoca_ideal': epoca_ideal_local,
                'hist_custo_t': historico_custo_t,
                'hist_custo_v': historico_custo_v,
                'hist_acc_t': historico_acc_t,
                'hist_acc_v': historico_acc_v
            }

    info_texto += "-"*75 + "\n"
    info_texto += f"\n-> CAMPEÃ: {campeao_dados['config']['id']} com Topologia {campeao_dados['config']['layers']}, {campeao_dados['config']['ativacao']}, {campeao_dados['config']['solver']}.\n"
    
    # Gera os gráficos exclusivamente para o modelo Campeão
    gerar_graficos_campeao(campeao_dados, max_epocas)
    
    return campeao_dados, info_texto

def gerar_graficos_campeao(campeao_dados, max_epocas):
    fig, eixos = plt.subplots(1, 2, figsize=(14, 6))
    
    epocas = range(1, max_epocas + 1)
    melhor_ep = campeao_dados['epoca_ideal']
    config_nome = campeao_dados['config']['id']
    
    eixos[0].plot(epocas, campeao_dados['hist_custo_t'], label='Custo Treino', color='blue')
    eixos[0].plot(epocas, campeao_dados['hist_custo_v'], label='Custo Validação', color='orange')
    eixos[0].axvline(x=melhor_ep, color='red', linestyle='--', label=f'Ideal (Ep: {melhor_ep})')
    eixos[0].set_title(f'Overfitting do Campeão ({config_nome}) - Custo vs Épocas')
    eixos[0].set_xlabel('Épocas')
    eixos[0].set_ylabel('Custo (Log Loss)')
    eixos[0].legend()
    eixos[0].grid(True, linestyle='--', alpha=0.7)
    
    eixos[1].plot(epocas, campeao_dados['hist_acc_t'], label='Acurácia Treino', color='blue')
    eixos[1].plot(epocas, campeao_dados['hist_acc_v'], label='Acurácia Validação', color='orange')
    eixos[1].axvline(x=melhor_ep, color='red', linestyle='--', label=f'Ideal (Ep: {melhor_ep})')
    eixos[1].set_title(f'Desempenho Geral do Campeão ({config_nome}) - Acurácia vs Épocas')
    eixos[1].set_xlabel('Épocas')
    eixos[1].set_ylabel('Acurácia')
    eixos[1].legend()
    eixos[1].grid(True, linestyle='--', alpha=0.7)
    
    plt.tight_layout()
    diretorio_atual = os.path.dirname(os.path.abspath(__file__))
    caminho_imagem = os.path.join(diretorio_atual, 'q2_graficos_mlp_campeao.png')
    plt.savefig(caminho_imagem, dpi=300)
    plt.close()

def gerar_matriz_confusao(rede, X_teste, y_teste):
    predicoes = rede.predict(X_teste)
    matriz = confusion_matrix(y_teste, predicoes, labels=rede.classes_)
    
    fig, ax = plt.subplots(figsize=(8, 6))
    disp = ConfusionMatrixDisplay(confusion_matrix=matriz, display_labels=rede.classes_)
    disp.plot(cmap=plt.cm.Blues, ax=ax)
    
    plt.title('Matriz de Confusão no Teste (Rede Campeã)')
    plt.tight_layout()
    
    diretorio_atual = os.path.dirname(os.path.abspath(__file__))
    caminho_imagem = os.path.join(diretorio_atual, 'q2_matriz_confusao_campeao.png')
    plt.savefig(caminho_imagem, dpi=300)
    plt.close()
    
    return f"-> Imagem da Matriz de Confusão salva em: '{os.path.basename(caminho_imagem)}'\n"

def avaliacao_teste(campeao_dados, X_teste, y_teste):
    info_texto = "\n--- 2. AVALIAÇÃO FINAL NO CONJUNTO DE TESTE (REDE CAMPEÃ) ---\n"
    
    rede_final_overfit = campeao_dados['rede_final_overfit']
    rede_ideal = campeao_dados['rede_ideal']
    
    predicoes_final = rede_final_overfit.predict(X_teste)
    predicoes_ideal = rede_ideal.predict(X_teste)
    
    acc_final = accuracy_score(y_teste, predicoes_final)
    acc_ideal = accuracy_score(y_teste, predicoes_ideal)
    
    info_texto += f"Acurácia Teste (Rede com Overfitting - Última Época): {acc_final:.4f}\n"
    info_texto += f"Acurácia Teste (Rede com Early Stopping - Ideal)  : {acc_ideal:.4f}\n"
    
    info_texto += "\n--- ANÁLISE PÓS-TREINAMENTO (Métricas Detalhadas) ---\n"
    info_texto += classification_report(y_teste, predicoes_ideal, zero_division=0)
    info_texto += gerar_matriz_confusao(rede_ideal, X_teste, y_teste)
        
    return info_texto

def salvar_relatorio_arquivos(texto_relatorio):
    diretorio_atual = os.path.dirname(os.path.abspath(__file__))
    caminho_txt = os.path.join(diretorio_atual, 'q2_relatorio_mlp.txt')
    with open(caminho_txt, 'w', encoding='utf-8') as f:
        f.write(texto_relatorio)
    print(f"\n[SUCESSO] Relatório salvo como TXT em: {caminho_txt}")

if __name__ == "__main__":
    X_previsores, y_alvo, texto_carregamento = carregar_e_preparar_dados()
    
    if X_previsores is not None:
        X_treino_norm, X_val_norm, X_teste_norm, y_treino, y_val, y_teste, texto_divisao = dividir_balancear_e_normalizar_dados(X_previsores, y_alvo)
        
        # O grid testará as topologias por 150 épocas cada
        campeao_dados, texto_exp1 = experimento_busca_melhor_mlp(X_treino_norm, X_val_norm, y_treino, y_val, max_epocas=150)
            
        texto_exp2 = avaliacao_teste(campeao_dados, X_teste_norm, y_teste)
        
        relatorio_completo = "================ RELATÓRIO DO EXPERIMENTO 2 (REDES NEURAIS OTIMIZADO) ================\n\n"
        relatorio_completo += texto_carregamento + texto_divisao + texto_exp1 + texto_exp2
        
        print(relatorio_completo)
        salvar_relatorio_arquivos(relatorio_completo)