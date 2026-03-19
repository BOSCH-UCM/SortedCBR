
# pandas y numpy para manejo de datos
import numpy as np
import pandas as pd

# utils para generar y limpiar el dataset 
from scripts.utils.data_utils import load_data_csv, clean_dataframe, split_dataset

from scripts.utils.data_visualization import displayPCAVisualization


# carga y limpia el dataset de Stellar

def load_and_clean_stellar_dataset(
        display_pca, #mostrar o no PCA
        categoricas_entrada, #lista de columnas categoricas de entrada
        target_col,# columna de salida del dataset 
        scaler_type # tipo de escalado 
    ):
    
    print("Inicio generacion de datasets para el dataset de Stellar ")

    # Cargar los datos
    # modificar segun el nombre del archivo y la columna de salida
    X_df, Y_df = load_data_csv(file='./datasets/originals/stellar/stellar.csv',output_column=target_col) 

    # Ver info del dataset
    print(f"\n{'='*60}")
    print(f"Dataset cargado: {X_df.shape[0]} muestras, {X_df.shape[1]} características")

    clases, conteos = np.unique(Y_df, return_counts=True)

    print(f"Clases únicas: {clases}")
    print(f"Distribución de clases: {conteos}")

    print(f"{'='*60}\n")



    ##############################################################################

    #Configurar segun cada caso

    # Configuración para Duplicados
    # si hay pocos duplicados nos puede interesar quitarlos o mantenerlos
    # si hay muchos duplicados, nos puede interesar tratarlos como nulos 
    # configuracion default : mantener ambos, rara vez lo querremos cambiar
    #NOTA: las politicas aceptan los valores: 'drop', 'keep' , 'make_null' 


    config_dup = {
        'threshold': 0.05,
        'under_threshold': 'drop', #politica si los duplicados estan por debajo del umbral  
        'over_threshold': 'drop'   #politica si los duplicados estan por encima del umbral
    }

    # Configuración para Nulos 
    # normalmente vamos a querer eliminar las filas de los nulos, 
    # si hay un porcentaje demasiado alto de nulos en una columna, lo mejor sera eliminar la columna
    # si hay muchos nulos, pero no suficientes para eliminar la columna, podemos imputarlos
    # los intervalos van de 0 a threshold1, de threshold1 a threshold2, y de threshold2 a 1
    # configuracion default : eliminar solamente las filas, se puede cambiar a eliminar la columna completa segun el enunciado 
    #NOTA: las politicas aceptan los valores: 'drop', 'impute', 'keep' 'delete'

    config_null = {
        'threshold1': 0.05,
        'threshold2': 0.2,
        'firstInterval': 'drop',   
        'secondInterval': 'drop', #se podria cambiar por 'impute' si se quiere rellenar los nulos con la media/moda
        'thirdInterval': 'drop'  # se podria cambiar por 'impute', o incluso 'delete' si se quiere eliminar la columna completa
    }


    # nombres de las columnas que queremos eliminar 
    irrelevant_cols = ["object_ID","run_ID","rerun_ID","field_ID","spec_obj_ID","plate_ID","MJD","fiber_ID","cam_col"]

    df_completo = pd.concat([X_df, Y_df], axis=1)

    # Limpieza generica del dataframe (eliminar columnas irrelevantes, tratar duplicados y nulos)
    df_limpio = clean_dataframe(

        df_completo, 
        irrelevant_cols, 
        duplicate_policy=config_dup, 
        null_policy=config_null
    )

    print(df_limpio)

    ##############################################################################


    if display_pca:
        displayPCAVisualization(df_limpio, categoricas_entrada, target_col, scaler_type)


    # Mapeo manual de la salida para convertir etiquetas de clase a valores numericos

    mapping = {'GALAXY': 0, 'STAR': 1, 'QSO': 2}

    print("Mapeando etiquetas de salida a valores numéricos...")
    df_limpio[target_col] = df_limpio[target_col].map(mapping).astype(np.float64)


    X_clean = df_limpio.drop(columns=[target_col])
    Y_clean = df_limpio[target_col]  


    return X_clean, Y_clean


def generate_stellar_datasets_splits():
    """
    Genera múltiples splits del dataset usando configuraciones predefinidas.
    Devuelve una lista de paquetes de 6 elementos:
    (x_train, y_train, x_train_test, y_train_test, x_final_test, y_final_test)
    """

    #IMPORTANTE: SEMILLA ALEATORIA QUE VAMOS A UTILIZAR 
    # semilla aleatoria
    random_state=42

    #Setteamos las variables para la normalizacion y para el OHE de los datos (se usan tanto antes del PCA como despues de hacer el split)

    # modificar segun la columna de salida del dataset
    target_col = 'class'

    # Definir columnas categóricas de entrada
    # modificar segun las columnas categoricas del dataset
    categoricas_entrada = []

    #tipo de escalado que vamos a usar en la funcion normalizeInput (puede ser StandardScaler o MinMaxScaler)
    scaler_type='standard'# valores validos 'minmax', 'standard', 'robust'

    X_clean, Y_clean = load_and_clean_stellar_dataset(
        display_pca=False,
        categoricas_entrada=categoricas_entrada,
        target_col=target_col,
        scaler_type=scaler_type
    )





    # tamaño total del dataset
    dataset_size = len(X_clean)

    # -------------------------
    # Configuraciones a probar
    # -------------------------
    configs = [
        (100, 0.7, 0.15, 0.15),
        (300, 0.7, 0.15, 0.15),
        (500, 0.7, 0.15, 0.15),
        (1000, 0.7, 0.15, 0.15),
        (2000, 0.7, 0.15, 0.15),
        (5000, 0.7, 0.15, 0.15),
        (10000, 0.7, 0.15, 0.15),
        (25000, 0.7, 0.15, 0.15),
        (50000, 0.7, 0.15, 0.15),
        (75000, 0.7, 0.15, 0.15),
        (dataset_size, 0.7, 0.15, 0.15)
    ]

    results = []

    for total_size, train_p, train_test_p, final_test_p in configs:

        split = split_dataset(
            X_clean=X_clean,
            Y_clean=Y_clean,
            random_state=random_state,
            total_size=total_size,
            train_proportion=train_p,
            train_test_proportion=train_test_p,
            final_test_proportion=final_test_p
        )

        results.append(split)

    return results,random_state 


   
