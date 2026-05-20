import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score
from matplotlib.patches import Patch

# =============================================================================
# 1. CAMINHOS DOS DATASETS
# =============================================================================

def obter_caminhos():
    base = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'datasets'))
    return {
        'student_mat': os.path.join(base, 'dataset1', 'student-mat.csv'),
        'student_por': os.path.join(base, 'dataset2', 'student-por.csv'),
        'xapi':        os.path.join(base, 'dataset3', 'xAPI-Edu-Data.csv'),
        'exams':       os.path.join(base, 'dataset4', 'StudentsPerformance.csv'),
        'dropout':     os.path.join(base, 'dataset5', 'dataset.csv'),
    }

# =============================================================================
# 2. FUNÇÕES DE PREPARAÇÃO
# =============================================================================

def preparar_student(caminho, disciplina):
    """
    Separador: ponto-e-vírgula
    Colunas: school;sex;age;...;G1;G2;G3
    Alvo: G3 binarizado (>=10 Aprovado, <10 Reprovado)
    Remove G1 e G2 para evitar data leakage (notas intermediárias)
    """
    df = pd.read_csv(caminho, sep=';').dropna()
    # Remove linhas onde G3 está vazio ou não numérico
    df['G3'] = pd.to_numeric(df['G3'], errors='coerce')
    df = df.dropna(subset=['G3'])
    df['resultado'] = df['G3'].apply(lambda x: 'Aprovado' if x >= 10 else 'Reprovado')
    y = df['resultado']
    X = df.drop(columns=['G1', 'G2', 'G3', 'resultado'])
    cats = X.select_dtypes(include=['object']).columns.tolist()
    X = pd.get_dummies(X, columns=cats, drop_first=True)
    desc = f"{len(df)} inst. | 27 features | 2 classes (Aprovado/Reprovado em {disciplina})"
    return X, y, desc

def preparar_xapi(caminho):
    """
    Separador: vírgula
    Colunas: gender,...,StudentAbsenceDays,Class
    Alvo: Class (L / M / H) — já é categórico, sem transformação
    """
    df = pd.read_csv(caminho, sep=',').dropna()
    y = df['Class'].astype(str)
    X = df.drop(columns=['Class'])
    cats = X.select_dtypes(include=['object']).columns.tolist()
    X = pd.get_dummies(X, columns=cats, drop_first=True)
    desc = f"{len(df)} inst. | features comportamentais e-learning | 3 classes (L/M/H)"
    return X, y, desc

def preparar_exams(caminho):
    """
    Separador: vírgula
    Colunas: gender, race/ethnicity, parental level of education,
             lunch, test preparation course, math score, reading score, writing score
    Alvo: math score binarizado (>=60 Passou, <60 Nao_passou)
    Remove reading score e writing score para não vazar informação
    """
    df = pd.read_csv(caminho, sep=',').dropna()
    df['math score'] = pd.to_numeric(df['math score'], errors='coerce')
    df = df.dropna(subset=['math score'])
    df['resultado'] = df['math score'].apply(lambda x: 'Passou' if x >= 60 else 'Nao_passou')
    y = df['resultado']
    X = df.drop(columns=['math score', 'reading score', 'writing score', 'resultado'])
    cats = X.select_dtypes(include=['object']).columns.tolist()
    X = pd.get_dummies(X, columns=cats, drop_first=True)
    desc = f"{len(df)} inst. | 4 features socioeconômicas | 2 classes (Passou/Não em Mat.)"
    return X, y, desc

def preparar_dropout(caminho):
    """
    Separador: vírgula
    Todas as colunas já são numéricas exceto Target
    Alvo: Target (Dropout / Graduate / Enrolled)
    """
    df = pd.read_csv(caminho, sep=',').dropna()
    # Garante que a coluna alvo existe independente de capitalização
    col_alvo = next((c for c in df.columns if c.strip().lower() == 'target'), None)
    if col_alvo is None:
        raise ValueError(f"Coluna 'Target' não encontrada. Colunas: {list(df.columns)}")
    y = df[col_alvo].astype(str).str.strip()
    X = df.drop(columns=[col_alvo])
    # Não há colunas categóricas neste dataset (tudo já é numérico)
    cats = X.select_dtypes(include=['object']).columns.tolist()
    if cats:
        X = pd.get_dummies(X, columns=cats, drop_first=True)
    desc = f"{len(df)} inst. | 33 features acadêmicas/socioecon. | 3 classes (Dropout/Graduate/Enrolled)"
    return X, y, desc

def carregar_todos_datasets():
    caminhos = obter_caminhos()
    datasets = []

    tarefas = [
        ('Student Mat',       caminhos['student_mat'], lambda p: preparar_student(p, 'Matemática')),
        ('Student Por',       caminhos['student_por'], lambda p: preparar_student(p, 'Português')),
        ('xAPI Edu',          caminhos['xapi'],        preparar_xapi),
        ('Exams Performance', caminhos['exams'],       preparar_exams),
        ('Dropout/Success',   caminhos['dropout'],     preparar_dropout),
    ]

    for nome, caminho, fn in tarefas:
        if not os.path.exists(caminho):
            print(f"[ERRO] '{nome}' não encontrado em: {caminho}")
            continue
        try:
            X, y, desc = fn(caminho)
            datasets.append({'nome': nome, 'descricao': desc, 'X': X, 'y': y})
            print(f"[OK] {nome}: {desc}")
        except Exception as e:
            print(f"[ERRO] Falha ao carregar '{nome}': {e}")

    return datasets

# =============================================================================
# 3. GRADES DE HIPERPARÂMETROS
# =============================================================================

CONFIGS_ARVORE = [
    {'max_depth': 3,    'criterion': 'gini',    'min_samples_leaf': 1},
    {'max_depth': 5,    'criterion': 'gini',    'min_samples_leaf': 1},
    {'max_depth': 10,   'criterion': 'gini',    'min_samples_leaf': 1},
    {'max_depth': None, 'criterion': 'gini',    'min_samples_leaf': 1},
    {'max_depth': 5,    'criterion': 'entropy', 'min_samples_leaf': 1},
    {'max_depth': 5,    'criterion': 'entropy', 'min_samples_leaf': 5},
    {'max_depth': 10,   'criterion': 'entropy', 'min_samples_leaf': 5},
    {'max_depth': None, 'criterion': 'entropy', 'min_samples_leaf': 10},
]

CONFIGS_MLP = [
    {'hidden_layer_sizes': (32,),         'activation': 'relu', 'solver': 'adam', 'max_iter': 300},
    {'hidden_layer_sizes': (64,),         'activation': 'relu', 'solver': 'adam', 'max_iter': 300},
    {'hidden_layer_sizes': (64, 32),      'activation': 'relu', 'solver': 'adam', 'max_iter': 300},
    {'hidden_layer_sizes': (128, 64),     'activation': 'relu', 'solver': 'adam', 'max_iter': 300},
    {'hidden_layer_sizes': (128, 64, 32), 'activation': 'relu', 'solver': 'adam', 'max_iter': 300},
    {'hidden_layer_sizes': (64, 32),      'activation': 'tanh', 'solver': 'adam', 'max_iter': 300},
    {'hidden_layer_sizes': (64, 32),      'activation': 'relu', 'solver': 'sgd',  'max_iter': 300},
    {'hidden_layer_sizes': (128, 64),     'activation': 'tanh', 'solver': 'adam', 'max_iter': 300},
]

# =============================================================================
# 4. EXPERIMENTO POR DATASET
# =============================================================================

def rodar_experimento(nome, X, y):
    print(f"\n{'='*65}")
    print(f"  Dataset: {nome}")
    print(f"{'='*65}")

    le = LabelEncoder()
    y_enc = le.fit_transform(y)

    # Divisão 60/20/20 estratificada
    X_tmp, X_teste, y_tmp, y_teste = train_test_split(
        X, y_enc, test_size=0.20, random_state=42, stratify=y_enc)
    X_treino, X_val, y_treino, y_val = train_test_split(
        X_tmp, y_tmp, test_size=0.25, random_state=42, stratify=y_tmp)

    scaler = StandardScaler()
    Xtr = scaler.fit_transform(X_treino)
    Xv  = scaler.transform(X_val)
    Xte = scaler.transform(X_teste)

    resultados = []

    # --- Árvore de Decisão ---
    print(f"  [{len(CONFIGS_ARVORE)} configs] Árvore de Decisão...")
    for i, cfg in enumerate(CONFIGS_ARVORE, 1):
        m = DecisionTreeClassifier(random_state=42, **cfg)
        m.fit(Xtr, y_treino)
        acc_tr = accuracy_score(y_treino, m.predict(Xtr))
        acc_v  = accuracy_score(y_val,    m.predict(Xv))
        acc_te = accuracy_score(y_teste,  m.predict(Xte))
        prof   = cfg['max_depth'] if cfg['max_depth'] is not None else 'Livre'
        cfg_str = f"depth={prof} | {cfg['criterion']} | leaf={cfg['min_samples_leaf']}"
        resultados.append({
            'dataset': nome, 'modelo': 'Árvore', 'id_config': f'DT{i}',
            'configuracao': cfg_str,
            'acc_treino': round(acc_tr, 4),
            'acc_val':    round(acc_v,  4),
            'acc_teste':  round(acc_te, 4),
            'overfitting': round(acc_tr - acc_te, 4),
            'nos': m.tree_.node_count
        })
        print(f"    DT{i}  {cfg_str:<45}  Tr:{acc_tr:.3f}  Val:{acc_v:.3f}  Te:{acc_te:.3f}")

    # --- MLP ---
    print(f"  [{len(CONFIGS_MLP)} configs] MLP...")
    for i, cfg in enumerate(CONFIGS_MLP, 1):
        m = MLPClassifier(random_state=42, **cfg)
        m.fit(Xtr, y_treino)
        acc_tr = accuracy_score(y_treino, m.predict(Xtr))
        acc_v  = accuracy_score(y_val,    m.predict(Xv))
        acc_te = accuracy_score(y_teste,  m.predict(Xte))
        cfg_str = f"layers={cfg['hidden_layer_sizes']} | {cfg['activation']} | {cfg['solver']}"
        resultados.append({
            'dataset': nome, 'modelo': 'MLP', 'id_config': f'MLP{i}',
            'configuracao': cfg_str,
            'acc_treino': round(acc_tr, 4),
            'acc_val':    round(acc_v,  4),
            'acc_teste':  round(acc_te, 4),
            'overfitting': round(acc_tr - acc_te, 4),
            'nos': '-'
        })
        print(f"    MLP{i} {cfg_str:<45}  Tr:{acc_tr:.3f}  Val:{acc_v:.3f}  Te:{acc_te:.3f}")

    return resultados

# =============================================================================
# 5. GRÁFICOS
# =============================================================================

def gerar_grafico_resumo(df_melhores, diretorio_saida):
    datasets = df_melhores['dataset'].unique()
    x = np.arange(len(datasets))
    w = 0.35

    acc_arvore, acc_mlp = [], []
    for d in datasets:
        sub = df_melhores[df_melhores['dataset'] == d]
        a = sub[sub['modelo'] == 'Árvore']['acc_teste']
        m = sub[sub['modelo'] == 'MLP']['acc_teste']
        acc_arvore.append(float(a.values[0]) if len(a) else 0)
        acc_mlp.append(float(m.values[0])    if len(m) else 0)

    fig, ax = plt.subplots(figsize=(13, 6))
    b1 = ax.bar(x - w/2, acc_arvore, w, label='Melhor Árvore', color='#2196F3', edgecolor='white')
    b2 = ax.bar(x + w/2, acc_mlp,    w, label='Melhor MLP',    color='#FF9800', edgecolor='white')
    ax.bar_label(b1, fmt='%.3f', padding=4, fontsize=9)
    ax.bar_label(b2, fmt='%.3f', padding=4, fontsize=9)
    ax.set_title('Q3 — Melhor Árvore de Decisão vs. Melhor MLP por Dataset',
                 fontsize=13, fontweight='bold')
    ax.set_ylabel('Acurácia no Teste')
    ax.set_xticks(x)
    ax.set_xticklabels(datasets, fontsize=10)
    ax.set_ylim(0, 1.15)
    ax.legend(fontsize=11)
    ax.grid(axis='y', linestyle='--', alpha=0.5)
    plt.tight_layout()
    caminho = os.path.join(diretorio_saida, 'q3_resumo_comparativo.png')
    plt.savefig(caminho, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"[OK] Gráfico resumo salvo: {caminho}")

def gerar_grafico_detalhado(df_resultados, diretorio_saida):
    datasets_unicos = df_resultados['dataset'].unique()
    fig, eixos = plt.subplots(len(datasets_unicos), 1,
                              figsize=(15, 5 * len(datasets_unicos)))
    if len(datasets_unicos) == 1:
        eixos = [eixos]

    for ax, nome in zip(eixos, datasets_unicos):
        sub  = df_resultados[df_resultados['dataset'] == nome].reset_index(drop=True)
        x    = np.arange(len(sub))
        w    = 0.35
        cores        = ['#2196F3' if m == 'Árvore' else '#FF9800' for m in sub['modelo']]
        cores_claras = ['#90CAF9' if m == 'Árvore' else '#FFCC80' for m in sub['modelo']]

        ax.bar(x - w/2, sub['acc_treino'], w, color=cores_claras,
               edgecolor='gray', linewidth=0.4)
        ax.bar(x + w/2, sub['acc_teste'],  w, color=cores,
               edgecolor='gray', linewidth=0.4)
        ax.set_title(f'{nome}', fontsize=12, fontweight='bold')
        ax.set_ylabel('Acurácia')
        ax.set_xticks(x)
        ax.set_xticklabels(sub['id_config'], rotation=45, ha='right', fontsize=8)
        ax.set_ylim(0, 1.15)
        ax.grid(axis='y', linestyle='--', alpha=0.4)
        legenda = [
            Patch(facecolor='#2196F3', label='Árvore — Teste'),
            Patch(facecolor='#90CAF9', label='Árvore — Treino'),
            Patch(facecolor='#FF9800', label='MLP — Teste'),
            Patch(facecolor='#FFCC80', label='MLP — Treino'),
        ]
        ax.legend(handles=legenda, loc='lower right', fontsize=8)

    plt.tight_layout()
    caminho = os.path.join(diretorio_saida, 'q3_detalhado_por_dataset.png')
    plt.savefig(caminho, dpi=180, bbox_inches='tight')
    plt.close()
    print(f"[OK] Gráfico detalhado salvo: {caminho}")

# =============================================================================
# 6. RELATÓRIO TXT
# =============================================================================

def gerar_relatorio(df_resultados, df_melhores, descricoes, diretorio_saida):
    linhas = []
    linhas.append("=" * 80)
    linhas.append("  RELATÓRIO Q3 — COMPARATIVO ÁRVORE DE DECISÃO vs MLP")
    linhas.append("=" * 80)

    for nome in df_resultados['dataset'].unique():
        desc = descricoes.get(nome, '')
        linhas.append(f"\n{'─'*75}")
        linhas.append(f"  DATASET: {nome}   [{desc}]")
        linhas.append(f"{'─'*75}")
        sub = df_resultados[df_resultados['dataset'] == nome]
        linhas.append(
            f"  {'ID':<6} {'Modelo':<8} {'Configuração':<50} "
            f"{'Treino':>7} {'Val':>7} {'Teste':>7} {'Overfit':>8}"
        )
        linhas.append(f"  {'-'*6} {'-'*8} {'-'*50} {'-'*7} {'-'*7} {'-'*7} {'-'*8}")
        for _, r in sub.iterrows():
            linhas.append(
                f"  {r['id_config']:<6} {r['modelo']:<8} {r['configuracao']:<50} "
                f"{r['acc_treino']:>7.4f} {r['acc_val']:>7.4f} "
                f"{r['acc_teste']:>7.4f} {r['overfitting']:>8.4f}"
            )

    linhas.append(f"\n\n{'='*80}")
    linhas.append("  QUADRO RESUMO — MELHOR MODELO POR DATASET")
    linhas.append("=" * 80)
    linhas.append(
        f"\n  {'Dataset':<22} {'Modelo':<8} {'Configuração':<50} {'Teste':>7}"
    )
    linhas.append(f"  {'-'*22} {'-'*8} {'-'*50} {'-'*7}")
    for _, r in df_melhores.sort_values(['dataset', 'modelo']).iterrows():
        linhas.append(
            f"  {r['dataset']:<22} {r['modelo']:<8} "
            f"{r['configuracao']:<50} {r['acc_teste']:>7.4f}"
        )

    texto = "\n".join(linhas)
    caminho = os.path.join(diretorio_saida, 'q3_relatorio.txt')
    with open(caminho, 'w', encoding='utf-8') as f:
        f.write(texto)
    print(f"[OK] Relatório TXT salvo: {caminho}")
    return texto

# =============================================================================
# 7. MAIN
# =============================================================================

if __name__ == "__main__":
    diretorio_saida = os.path.dirname(os.path.abspath(__file__))

    print("\n>>> Carregando datasets locais...")
    datasets = carregar_todos_datasets()

    if not datasets:
        print("\n[ERRO FATAL] Nenhum dataset foi carregado. Verifique os caminhos.")
        exit(1)

    print(f"\n>>> {len(datasets)} dataset(s) prontos. Iniciando experimentos...\n")

    todos_resultados = []
    descricoes = {}

    for d in datasets:
        descricoes[d['nome']] = d['descricao']
        resultados = rodar_experimento(d['nome'], d['X'], d['y'])
        todos_resultados.extend(resultados)

    df_resultados = pd.DataFrame(todos_resultados)

    # Melhor configuração de cada modelo por dataset (maior acc_teste)
    df_melhores = (
        df_resultados
        .sort_values('acc_val', ascending=False)
        .groupby(['dataset', 'modelo'])
        .first()
        .reset_index()
    )

    print("\n>>> Gerando gráficos...")
    gerar_grafico_resumo(df_melhores, diretorio_saida)
    gerar_grafico_detalhado(df_resultados, diretorio_saida)

    print("\n>>> Gerando relatório...")
    texto = gerar_relatorio(df_resultados, df_melhores, descricoes, diretorio_saida)

    caminho_csv = os.path.join(diretorio_saida, 'q3_resultados.csv')
    df_resultados.to_csv(caminho_csv, index=False, encoding='utf-8')
    print(f"[OK] CSV completo salvo: {caminho_csv}")

    print("\n" + "="*65)
    print(texto)
    print("\n[CONCLUÍDO]")