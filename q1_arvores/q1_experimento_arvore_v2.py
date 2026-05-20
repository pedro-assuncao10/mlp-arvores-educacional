import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score
import os
import numpy as np

def carregar_e_preparar_dados():
    diretorio_atual = os.path.dirname(os.path.abspath(__file__))
    
    caminho_csv = os.path.abspath(os.path.join(diretorio_atual, '..', 'datasets', 'dataset1', 'student-mat.csv'))
    
    if not os.path.exists(caminho_csv):
        print(f"ERRO: Arquivo não encontrado em {caminho_csv}.")
        return None, None, ""
    
    tabela_dados = pd.read_csv(caminho_csv, sep=';')
    info_texto = f"Dataset carregado: Student Performance - Mathematics (CENÁRIO V2 - ABLAÇÃO)\n"
    info_texto += f"Tamanho original: {tabela_dados.shape}\n"

    tabela_dados = tabela_dados.dropna()
    
    # Transformando G3 em 2 classes binárias (Aprovado/Reprovado)
    tabela_dados['G3'] = pd.to_numeric(tabela_dados['G3'], errors='coerce')
    tabela_dados = tabela_dados.dropna(subset=['G3'])
    tabela_dados['Desempenho'] = tabela_dados['G3'].apply(lambda x: 'Aprovado' if x >= 10 else 'Reprovado')

    coluna_alvo = 'Desempenho'

    # ESTUDO DE ABLAÇÃO: Removendo notas (G1, G2, G3) E histórico de reprovações (failures)
    # Isso forçará a árvore a usar puramente atributos sociais, familiares e hábitos
    colunas_remover = ['G1', 'G2', 'G3', 'failures']
    tabela_dados = tabela_dados.drop(columns=[c for c in colunas_remover if c in tabela_dados.columns])

    # Transformar variáveis textuais em numéricas (One-Hot Encoding)
    colunas_categoricas = tabela_dados.select_dtypes(include=['object']).columns.tolist()
    if coluna_alvo in colunas_categoricas:
        colunas_categoricas.remove(coluna_alvo)
        
    if colunas_categoricas:
        tabela_dados = pd.get_dummies(tabela_dados, columns=colunas_categoricas, drop_first=True)

    X_previsores = tabela_dados.drop(columns=[coluna_alvo])
    y_alvo = tabela_dados[coluna_alvo].astype(str)
    
    info_texto += f"\nClasses a prever (Binário - Aprovado / Reprovado):\n"
    info_texto += y_alvo.value_counts().to_string() + "\n"
    info_texto += f"\n[!] AVISO: Colunas 'G1', 'G2', 'G3' e 'failures' removidas intencionalmente.\n"

    return X_previsores, y_alvo, info_texto

def dividir_dados(X_previsores, y_alvo):
    X_temp, X_teste, y_temp, y_teste = train_test_split(X_previsores, y_alvo, test_size=0.20, random_state=42, stratify=y_alvo)
    X_treino, X_val, y_treino, y_val = train_test_split(X_temp, y_temp, test_size=0.25, random_state=42, stratify=y_temp)
    
    info_texto = f"\nInstâncias - Treino: {len(X_treino)} | Validação: {len(X_val)} | Teste: {len(X_teste)}\n"
    return X_treino, X_val, X_teste, y_treino, y_val, y_teste, info_texto

def experimento_overfitting_profundidade(X_treino, X_val, y_treino, y_val, diretorio_saida):
    info_texto = "\n--- 1. Experimento de Overfitting (Profundidade) ---\n"
    
    profundidades = range(1, 20)
    erro_treino = []
    erro_val = []
    numero_nodos = []
    
    melhor_profundidade_val = 1
    menor_erro_val = float('inf')

    for prof in profundidades:
        arvore = DecisionTreeClassifier(max_depth=prof, random_state=42, criterion='gini')
        arvore.fit(X_treino, y_treino)
        
        erro_t = 1.0 - accuracy_score(y_treino, arvore.predict(X_treino))
        erro_v = 1.0 - accuracy_score(y_val, arvore.predict(X_val))
        
        erro_treino.append(erro_t)
        erro_val.append(erro_v)
        numero_nodos.append(arvore.tree_.node_count)
        
        if erro_v < menor_erro_val:
            menor_erro_val = erro_v
            melhor_profundidade_val = prof

    plt.figure(figsize=(10, 6))
    plt.plot(numero_nodos, erro_treino, label='Erro de Treinamento', marker='o', color='blue')
    plt.plot(numero_nodos, erro_val, label='Erro de Validação', marker='s', color='orange')
    plt.title('V2: Efeito do Tamanho da Árvore no Erro (Ablação de "failures")')
    plt.xlabel('Tamanho da Árvore (Número de Nodos)')
    plt.ylabel('Erro (1 - Acurácia)')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)
    
    caminho_imagem = os.path.join(diretorio_saida, 'q1_grafico_overfitting_v2.png')
    plt.savefig(caminho_imagem)
    plt.close()
    
    arvore_gigante = DecisionTreeClassifier(random_state=42)
    arvore_gigante.fit(X_treino, y_treino)
    
    info_texto += f"-> A Árvore 'Gigante' (sem limite) chegou a {arvore_gigante.tree_.node_count} nodos.\n"
    info_texto += f"-> Acurácia no Treino (Gigante): {accuracy_score(y_treino, arvore_gigante.predict(X_treino)):.4f}\n"
    info_texto += f"-> Acurácia na Validação (Gigante): {accuracy_score(y_val, arvore_gigante.predict(X_val)):.4f}\n"
    
    return arvore_gigante, info_texto

def experimento_poda(X_treino, X_val, X_teste, y_treino, y_val, y_teste, arvore_gigante, diretorio_saida):
    info_texto = "\n--- 2. Experimento de Pós-Poda (CCP) ---\n"
    
    arvore_base = DecisionTreeClassifier(random_state=42)
    caminho_poda = arvore_base.cost_complexity_pruning_path(X_treino, y_treino)
    alphas_ccp = caminho_poda.ccp_alphas[:-1][::2]

    lista_arvores = []
    for alpha in alphas_ccp:
        arvore_podada = DecisionTreeClassifier(random_state=42, ccp_alpha=alpha)
        arvore_podada.fit(X_treino, y_treino)
        lista_arvores.append(arvore_podada)

    numero_nodos = [arvore.tree_.node_count for arvore in lista_arvores]
    acuracia_val = [accuracy_score(y_val, arvore.predict(X_val)) for arvore in lista_arvores]

    indice_melhor_arvore = np.argmax(acuracia_val)
    melhor_arvore_podada = lista_arvores[indice_melhor_arvore]

    plt.figure(figsize=(10, 6))
    plt.plot(numero_nodos, acuracia_val, label='Acurácia Validação', marker='s', color='green', drawstyle="steps-post")
    plt.title('V2: Efeito da Pós-Poda na Acurácia (Cost Complexity Pruning)')
    plt.xlabel('Número de Nodos (após poda CCP)')
    plt.ylabel('Acurácia')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.gca().invert_xaxis() 
    
    caminho_imagem = os.path.join(diretorio_saida, 'q1_grafico_poda_v2.png')
    plt.savefig(caminho_imagem)
    plt.close()
    
    info_texto += f"-> A Melhor Árvore Podada por CCP ficou com {melhor_arvore_podada.tree_.node_count} nodos.\n"
    info_texto += f"-> Acurácia no Treino (Podada): {accuracy_score(y_treino, melhor_arvore_podada.predict(X_treino)):.4f}\n"
    info_texto += f"-> Acurácia na Validação (Podada): {accuracy_score(y_val, melhor_arvore_podada.predict(X_val)):.4f}\n"
    
    info_texto += "\n--- 3. AVALIAÇÃO FINAL NO CONJUNTO DE TESTE ---\n"
    acc_teste_gigante = accuracy_score(y_teste, arvore_gigante.predict(X_teste))
    acc_teste_podada = accuracy_score(y_teste, melhor_arvore_podada.predict(X_teste))
    
    info_texto += f"Acurácia Teste (Árvore com Overfitting): {acc_teste_gigante:.4f}\n"
    info_texto += f"Acurácia Teste (Árvore Pós-Podada)     : {acc_teste_podada:.4f}\n"
    
    info_texto += "\nConclusão Acadêmica (Estudo de Ablação):\n"
    info_texto += "Removendo a variável 'failures', o modelo foi forçado a mapear padrões socioeconômicos reais,\n"
    info_texto += "resultando em uma árvore estruturalmente mais rica, ainda que com acurácia levemente ajustada.\n"
        
    return melhor_arvore_podada, info_texto

def demonstrar_predicoes_praticas(arvore, X_teste, y_teste, num_amostras=5):
    info_texto = "\n--- 4. DEMONSTRAÇÃO PRÁTICA (Validação Humana) ---\n"
    info_texto += f"Selecionando {num_amostras} instâncias aleatórias do conjunto de TESTE...\n\n"
    
    indices_sorteados = np.random.choice(X_teste.index, size=num_amostras, replace=False)
    
    for i, idx in enumerate(indices_sorteados):
        amostra = X_teste.loc[[idx]]
        gabarito_real = y_teste.loc[idx]
        predicao_arvore = arvore.predict(amostra)[0]
        
        features_dict = amostra.iloc[0].to_dict()
        importances = arvore.feature_importances_
        top_indices = np.argsort(importances)[-3:][::-1]
        top_features = X_teste.columns[top_indices]
        
        features_resumo = {k: features_dict[k] for k in top_features}
        
        info_texto += f"Aluno #{i+1} (ID original no CSV: {idx})\n"
        info_texto += f"  - Principais Atributos: {features_resumo}...\n"
        info_texto += f"  - A Árvore Previu  : '{predicao_arvore}'\n"
        info_texto += f"  - O Status Real era: '{gabarito_real}'\n"
        
        if predicao_arvore == gabarito_real:
            info_texto += "  - Resultado: ACERTOU! [ V ]\n"
        else:
            info_texto += "  - Resultado: ERROU!   [ X ]\n"
        info_texto += "-" * 60 + "\n"
        
    return info_texto

def plotar_estrutura_arvore(arvore, nomes_features, nomes_classes, diretorio_saida):
    info_texto = "\n--- 5. ESTRUTURA VISUAL DA ÁRVORE ---\n"
    
    plt.figure(figsize=(28, 14)) 
    plot_tree(arvore, 
              feature_names=nomes_features,  
              class_names=nomes_classes,
              filled=True, 
              rounded=True, 
              fontsize=9,
              max_depth=4) 
    
    plt.title("Estrutura da Melhor Árvore (V2 - Aprovado/Reprovado Sem 'failures')")
    
    caminho_imagem = os.path.join(diretorio_saida, 'q1_estrutura_arvore_v2.png')
    plt.savefig(caminho_imagem, dpi=300, bbox_inches='tight')
    plt.close()
    
    info_texto += f"Imagem da árvore renderizada salva em: '{os.path.basename(caminho_imagem)}'\n"
    return info_texto

def salvar_relatorio_arquivos(texto_relatorio, diretorio_saida):
    caminho_txt = os.path.join(diretorio_saida, 'q1_relatorio_final_v2.txt')
    with open(caminho_txt, 'w', encoding='utf-8') as f:
        f.write(texto_relatorio)
    
    caminho_pdf = os.path.join(diretorio_saida, 'q1_relatorio_final_v2.pdf')
    fig = plt.figure(figsize=(8.5, 11))
    
    fig.text(0.05, 0.95, texto_relatorio, transform=fig.transFigure, size=9, ha="left", va="top", family="monospace")
    plt.axis('off')
    plt.savefig(caminho_pdf, format='pdf', bbox_inches='tight')
    plt.close()
    
    print(f"\n[SUCESSO] Relatório salvo como PDF em: {caminho_pdf}")
    print(f"[SUCESSO] Relatório salvo como TXT em: {caminho_txt}")

if __name__ == "__main__":
    # --- SETUP DO DIRETÓRIO V2 ---
    diretorio_atual = os.path.dirname(os.path.abspath(__file__))
    diretorio_saida = os.path.join(diretorio_atual, 'q1_experimento_v2')
    os.makedirs(diretorio_saida, exist_ok=True)
    
    X_previsores, y_alvo, texto_carregamento = carregar_e_preparar_dados()
    
    if X_previsores is not None:
        X_treino, X_val, X_teste, y_treino, y_val, y_teste, texto_divisao = dividir_dados(X_previsores, y_alvo)
        
        arvore_gigante, texto_exp1 = experimento_overfitting_profundidade(X_treino, X_val, y_treino, y_val, diretorio_saida)
        melhor_arvore_podada, texto_exp2 = experimento_poda(X_treino, X_val, X_teste, y_treino, y_val, y_teste, arvore_gigante, diretorio_saida)
        texto_exp3 = demonstrar_predicoes_praticas(melhor_arvore_podada, X_teste, y_teste)
        
        nomes_features = X_previsores.columns.tolist()
        nomes_classes = list(np.unique(y_alvo))
        texto_exp4 = plotar_estrutura_arvore(melhor_arvore_podada, nomes_features, nomes_classes, diretorio_saida)
        
        relatorio_completo = "================ RELATÓRIO DO EXPERIMENTO 1 (V2 - ABLAÇÃO SOCIAL) ================\n\n"
        relatorio_completo += texto_carregamento + texto_divisao + texto_exp1 + texto_exp2 + texto_exp3 + texto_exp4
        
        print(relatorio_completo)
        salvar_relatorio_arquivos(relatorio_completo, diretorio_saida)