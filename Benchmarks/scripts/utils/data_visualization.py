"""
Módulo de visualización de datos usando PCA y matplotlib.
Contiene funciones para reducir dimensionalidad y visualizar datos en 2D/3D.
"""
# pandas y numpy para manejo de datos
import pandas as pd
import numpy as np

#scikit-learn para PCA y escalado
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# matplotlib para visualización
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

from scripts.utils.data_utils import normalizeInput_PCA



def apply_pca(X, n_components=3, scale=True):
    """
    Aplica PCA a los datos de entrada.

    Args:
        X: DataFrame o array con las características (sin la columna de clase)
        n_components: número de componentes principales a extraer
        scale: si True, estandariza los datos antes de PCA

    Returns:
        tuple: (X_pca, pca_model, scaler_model)
               X_pca: array con los datos transformados
               pca_model: modelo PCA ajustado
               scaler_model: modelo StandardScaler ajustado (None si scale=False)
    """
    if isinstance(X, pd.DataFrame):
        X = X.values

    scaler = None
    if scale:
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
    else:
        X_scaled = X

    pca = PCA(n_components=n_components)
    X_pca = pca.fit_transform(X_scaled)

    print(f"Dimensiones originales: {X.shape}")
    print(f"Dimensiones tras PCA: {X_pca.shape}")
    print(f"Varianza explicada por componente: {pca.explained_variance_ratio_}")
    print(f"Varianza total explicada: {pca.explained_variance_ratio_.sum():.4f}")

    return X_pca, pca, scaler


def plot_pca_2d(X_pca, y=None, title="PCA 2D - Visualización de clases",
                use_custom_colors=True, figsize=(10, 8)):
    """
    Visualiza los datos en 2D usando las primeras 2 componentes de PCA.

    Args:
        X_pca: array con los datos transformados por PCA (al menos 2 componentes)
        y: labels de clase (opcional, para colorear por clase)
        title: título del gráfico
        use_custom_colors: si True, usa paleta de colores personalizada
        figsize: tamaño de la figura
    """
    plt.figure(figsize=figsize)

    if y is not None:
        if use_custom_colors:
            # Colores muy distintos predefinidos (hasta 20)
            colores = ['#e6194b', '#3cb44b', '#ffe119', '#46f0f0', '#911eb4',
                      '#f58231', '#4363d8', '#f032e6', '#bcf60c', '#fabebe',
                      '#008080', '#e6beff', '#9a6324', '#fffac8', '#800000',
                      '#aaffc3', '#808000', '#ffd8b1', '#000075', '#808080']
            cmap = ListedColormap(colores[:len(np.unique(y))])
        else:
            cmap = 'tab10'

        scatter = plt.scatter(X_pca[:, 0], X_pca[:, 1], c=y, cmap=cmap, alpha=0.8)
        plt.legend(*scatter.legend_elements(), title="Clases", loc='best')
    else:
        plt.scatter(X_pca[:, 0], X_pca[:, 1], alpha=0.8)

    plt.title(title)
    plt.xlabel("Componente principal 1")
    plt.ylabel("Componente principal 2")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


def plot_pca_3d(X_pca, y=None, title="PCA 3D - Visualización de clases",
                use_custom_colors=True, figsize=(10, 8)):
    """
    Visualiza los datos en 3D usando las primeras 3 componentes de PCA.

    Args:
        X_pca: array con los datos transformados por PCA (al menos 3 componentes)
        y: labels de clase (opcional, para colorear por clase)
        title: título del gráfico
        use_custom_colors: si True, usa paleta de colores personalizada
        figsize: tamaño de la figura
    """
    fig = plt.figure(figsize=figsize)
    ax = fig.add_subplot(111, projection='3d')

    if y is not None:
        if use_custom_colors:
            # Colores muy distintos predefinidos (hasta 20)
            colores = ['#e6194b', '#3cb44b', '#ffe119', '#46f0f0', '#911eb4',
                      '#f58231', '#4363d8', '#f032e6', '#bcf60c', '#fabebe',
                      '#008080', '#e6beff', '#9a6324', '#fffac8', '#800000',
                      '#aaffc3', '#808000', '#ffd8b1', '#000075', '#808080']
            cmap = ListedColormap(colores[:len(np.unique(y))])

            scatter = ax.scatter(X_pca[:, 0], X_pca[:, 1], X_pca[:, 2],
                               c=y, cmap=cmap, s=30, alpha=0.8)

            # Crear leyenda manualmente
            clases = np.unique(y)
            handles = [Patch(color=colores[i], label=str(clases[i]))
                      for i in range(len(clases))]
            ax.legend(handles=handles, title="Clases")
        else:
            scatter = ax.scatter(X_pca[:, 0], X_pca[:, 1], X_pca[:, 2],
                               c=y, cmap='tab10', s=30, alpha=0.8)
            legend = ax.legend(*scatter.legend_elements(), title="Clases")
            ax.add_artist(legend)
    else:
        ax.scatter(X_pca[:, 0], X_pca[:, 1], X_pca[:, 2], s=30, alpha=0.8)

    ax.set_title(title)
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_zlabel("PC3")
    plt.tight_layout()
    plt.show()


def visualize_data_pca(X, y=None, n_components=3, plot_2d=True, plot_3d=True,
                      use_custom_colors=True, scale=True):
    """
    Función completa que aplica PCA y visualiza en 2D y/o 3D.

    Args:
        X: DataFrame o array con las características (sin la columna de clase)
        y: labels de clase (opcional)
        n_components: número de componentes principales a extraer
        plot_2d: si True, muestra gráfico 2D
        plot_3d: si True, muestra gráfico 3D
        use_custom_colors: si True, usa paleta de colores personalizada
        scale: si True, estandariza los datos antes de PCA

    Returns:
        tuple: (X_pca, pca_model, scaler_model)
    """
    # Aplicar PCA
    X_pca, pca, scaler = apply_pca(X, n_components=n_components, scale=scale)

    # Visualizar en 2D
    if plot_2d and n_components >= 2:
        plot_pca_2d(X_pca, y=y, use_custom_colors=use_custom_colors)

    # Visualizar en 3D
    if plot_3d and n_components >= 3:
        plot_pca_3d(X_pca, y=y, use_custom_colors=use_custom_colors)

    return X_pca, pca, scaler


def displayPCAVisualization(df_limpio, categoricas_entrada, target_col, scaler_type):

    # Antes de aplicar PCA, normalizamos el conjunto de datos completo, 
    # es importante diferenciarlo de la normalizacion que se hace despues del split para que no haya data leakage
    # Normalizamos el input 
    df_limpio_PCA = normalizeInput_PCA(
        df_limpio, 
        cat_cols=categoricas_entrada, 
        target_col=target_col,  
        scaler_type=scaler_type
    )

    # Mapeo manual de la salida, despues de normalizar la entrada 

    #Aqui NO es necesario mapear la salida
    #print("Mapeando etiquetas de salida a valores numéricos...")
    #df_limpio_PCA[target_col] = df_limpio_PCA[target_col].map(mapping).astype(np.float64)

    X_clean_PCA = df_limpio_PCA.drop(columns=[target_col])
    Y_clean_PCA = df_limpio_PCA[target_col]    

    print("Tipos del dataframe PCA despues de la normalizacion:")
    print(df_limpio_PCA.dtypes)
    print(df_limpio_PCA) #descomentar para ver el dataframe limpio y debugear


    #al terminar la limpieza:
    #X debe estar habiendo aplicado StandarScaler o OHE segun corresponda
    #Y debe ser un array 1D con las etiquetas (SIN APLICAR OHE)

    # para entrenar los modelos,X se puede quedar como esta ahora
    # para nuestro modelo MLP custom, hay que aplicar OHE a Y 
    # en el modelo MLP de SKLearn no es necesario aplicar OHE a Y, pero se puede hacer igualmente
    # en el resto de modelos NO SE DEBE aplicar OHE a Y, debe ser un array 1D con las etiquetas (mantenerlo como esta ahora)

    # Aplicar PCA y generar gráficas
    # Uso el dataset limpio completo antes del split para visualización
    print("Aplicando PCA y generando visualizaciones...\n")

    #descomentar para ver las visiualizaciones PCA (2D y 3D) del dataset limpio completo antes del split,
    #con la configuración de colores personalizada y escalado aplicado
    X_pca, pca_model, scaler_model = visualize_data_pca(
        X_clean_PCA.values, y=Y_clean_PCA,
        n_components=3,
        plot_2d=True,
        plot_3d=True,
        use_custom_colors=True,
        scale=True
    )

