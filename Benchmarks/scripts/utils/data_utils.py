# pandas y numpy para manejo de datos
import numpy as np
import pandas as pd

# sklearn para escalados de datos 
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler, OrdinalEncoder



def load_data_csv(file, output_column):
    """
    Carga datos desde un archivo CSV.

    Args:
        file: ruta al archivo .csv
        output_column: nombre de la columna que contiene las etiquetas

    Returns:
        tuple: (X, y) donde X son las características e y las etiquetas
    """
    # Leer CSV ignorando espacios iniciales tras el separador y
    # asegurarse de normalizar los nombres de columna
    df = pd.read_csv(file, skipinitialspace=True)
    df.columns = df.columns.str.strip()
    y = df[output_column]
    X = df.drop(columns=[output_column])
    return X, y


def clean_dataframe(df, irrelevant_cols, duplicate_policy, null_policy):
    """
    Limpia un dataframe aplicando validaciones estrictas y políticas de 
    umbral para duplicados (global) y valores nulos (por columna).
    """
    
    # --- BLOQUE DE COMPROBACIONES INICIALES ---

    # 1. Comprobar que se hayan pasado los objetos requeridos
    if irrelevant_cols is None or duplicate_policy is None or null_policy is None:
        raise ValueError("Error: Faltan argumentos requeridos (irrelevant_cols, duplicate_policy o null_policy).")

    # 2. Comprobar que los valores de las políticas sean válidos
    valid_general = {'drop', 'make_null', 'keep'}
    valid_null = {'drop', 'impute', 'keep', 'delete'}

    # Validar políticas de duplicados
    if (duplicate_policy['under_threshold'] not in valid_general or 
        duplicate_policy['over_threshold'] not in valid_general):
        raise ValueError(f"Valores en duplicate_policy no válidos. Deben ser: {valid_general}")

    # Validar políticas de nulos
    if (null_policy['firstInterval'] not in valid_null or 
        null_policy['secondInterval'] not in valid_null or 
        null_policy['thirdInterval'] not in valid_null):
        raise ValueError(f"Valores en null_policy no válidos. Deben ser: {valid_null}")

    # 3. Comprobar que los umbrales sean válidos (entre 0 y 1) y ordenados
    d_threshold = duplicate_policy['threshold']
    n_threshold1 = null_policy['threshold1']
    n_threshold2 = null_policy['threshold2']

    if not (0 <= d_threshold <= 1):
        raise ValueError("El umbral de duplicados debe estar entre 0 y 1.")
    
    if not (0 <= n_threshold1 <= n_threshold2 <= 1):
        raise ValueError("Los umbrales de nulos deben estar entre 0 y 1 y threshold1 debe ser menor o igual a threshold2.")

    # Una vez pasadas las validaciones, procedemos con la copia y limpieza
    df_clean = df.copy()
    print("--- INICIO DE LIMPIEZA ---")
    print(f"Dimensiones iniciales: {df_clean.shape[0]} filas, {df_clean.shape[1]} columnas\n")

    # --- PUNTO 1: ELIMINAR COLUMNAS IRRELEVANTES ---
    existentes = [col for col in irrelevant_cols if col in df_clean.columns]
    if existentes:
        df_clean.drop(columns=existentes, inplace=True)
        print(f"[1] Columnas irrelevantes eliminadas: {existentes}")
        print(f"    Nuevas dimensiones: {df_clean.shape}\n")

    # --- PUNTO 2: MANEJO DE DUPLICADOS ---
    count_dup = df_clean.duplicated().sum()
    ratio_dup = count_dup / len(df_clean) if len(df_clean) > 0 else 0
    
    # Determinar acción según el umbral global
    action_dup = duplicate_policy['under_threshold'] if ratio_dup <= d_threshold else duplicate_policy['over_threshold']
    
    print(f"[2] Duplicados detectados: {count_dup} ({ratio_dup:.4f}). Política: {action_dup}")

    if action_dup == 'drop':
        df_clean.drop_duplicates(inplace=True)
    elif action_dup == 'make_null':
        # Para imputar duplicados, convertimos las repeticiones en nulos 
        # para que la política de nulos posterior se encargue de rellenarlos
        mask = df_clean.duplicated(keep='first')
        df_clean.loc[mask, :] = np.nan
        print("    Nota: Duplicados convertidos a nulos para su posterior tratamiento.")
    elif action_dup == 'keep':
          print("    Nota: Duplicados mantenidos sin cambios.")
    
    print(f"    Dimensiones tras duplicados: {df_clean.shape}\n")

    # --- PUNTO 3: MANEJO DE VALORES NULOS (Por intervalos y columnas) ---
    print(f"[3] Análisis de nulos por columna (Intervalos: {n_threshold1} y {n_threshold2}):")
    
    # Iteramos sobre una lista de columnas fija para evitar errores al eliminar columnas en el bucle
    for col in list(df_clean.columns):
        nulos_col = df_clean[col].isnull().sum()
        if nulos_col == 0:
            continue
            
        ratio_col = nulos_col / len(df_clean)
        
        # Determinar en qué intervalo cae la proporción de nulos de la columna
        if ratio_col <= n_threshold1:
            action_null = null_policy['firstInterval']
        elif ratio_col <= n_threshold2:
            action_null = null_policy['secondInterval']
        else:
            action_null = null_policy['thirdInterval']

        # Ejecución de la política seleccionada
        if action_null == 'delete':
            # Eliminar la columna completa
            df_clean.drop(columns=[col], inplace=True)
            print(f"    - {col}: {ratio_col:.4f} nulos -> 'delete' (Columna eliminada)")
            
        elif action_null == 'drop':
            # Eliminar solo las filas que contienen nulos en esta columna
            df_clean.dropna(subset=[col], inplace=True)
            print(f"    - {col}: {ratio_col:.4f} nulos -> 'drop' (Filas eliminadas)")
            
        elif action_null == 'impute':
            # Rellenar nulos con media/mediana (numéricos) o moda (categóricos)
            if pd.api.types.is_numeric_dtype(df_clean[col]):
                df_clean[col] = df_clean[col].fillna(df_clean[col].median())
                print(f"    - {col}: {ratio_col:.4f} nulos -> 'impute' (Mediana)")
            else:
                mode_val = df_clean[col].mode()
                if not mode_val.empty:
                    df_clean[col] = df_clean[col].fillna(mode_val[0])
                    print(f"    - {col}: {ratio_col:.4f} nulos -> 'impute' (Moda)")
        
        else: # Política 'keep'
            print(f"    - {col}: {ratio_col:.4f} nulos -> 'keep' (Sin cambios)")

    print(f"\n    Dimensiones tras nulos: {df_clean.shape}\n")

    #--Punto 4: Limpieza final de seguridad --
    print(f"[4] Limpieza final de seguridad:")

    # Limpieza final de seguridad: si quedaron filas totalmente vacías por la lógica de duplicados
    df_clean.dropna(how='all', inplace=True)

    print(f"    Dimensiones tras limpieza final: {df_clean.shape}\n")

    print(f"\n--- LIMPIEZA FINALIZADA ---")
    print(f"Dimensiones finales: {df_clean.shape[0]} filas, {df_clean.shape[1]} columnas")
    
    return df_clean


def normalizeInput_PCA(df, cat_cols, target_col = None, scaler_type='standard'):
    """
    Procesa las variables de entrada (X) aplicando OHE a categorías 
    y escalado a numéricas, protegiendo la columna de salida (y).
    """
    print("Normalizando datos de entrada...")


    df_proc = df.copy()
    
    # 1. AISLAR LA SALIDA
    # Separamos la 'y' para que no sufra transformaciones matemáticas

    #solo separamos la y si target_col no es None 
    if(target_col is not None):
        y = df_proc[target_col]
        X = df_proc.drop(columns=[target_col])
    else:
        X = df_proc
   
    
    # 2. IDENTIFICAR COLUMNAS NUMÉRICAS
    # Son todas las que no están en la lista de categóricas
    num_cols = [c for c in X.columns if c not in cat_cols]
    
    # 3. TRATAMIENTO DE CATEGÓRICAS (Codes + OHE)
    for col in cat_cols:
       X[col] = X[col].astype(str)
    
    # Aplicamos One-Hot Encoding (expandimos las columnas de categorías)
    X = pd.get_dummies(X, columns=cat_cols,dtype=float)
    
    
    # 4. ESCALADO DE NUMÉRICAS
    # Elegimos el escalador según el parámetro
    if scaler_type.lower() == 'standard':
        scaler = StandardScaler()
    elif scaler_type.lower() == 'minmax':
        scaler = MinMaxScaler()
    elif scaler_type.lower() == 'robust':
        scaler = RobustScaler()
    else:
        raise ValueError("scaler_type debe ser 'standard' o 'minmax'")
        
    # Escalamos solo las columnas que identificamos como numéricas originales
    X[num_cols] = scaler.fit_transform(X[num_cols])
    
    # 5. RECOMBINACIÓN
    # Concatenamos X procesada con la y original (reseteando índices para evitar desajustes)

    #solo juntamos el dataframe final si target_col no es None
    if (target_col is not None):
        df_final = pd.concat([X.reset_index(drop=True), y.reset_index(drop=True)], axis=1)
    else:
        df_final = X

    print("Tamaño del dataframe despues de la normalizacion:", df_final.shape)


    return df_final


def normalizeInput_postSplit(
        train_df,
        train_test_df,
        final_test_df,
        cat_cols,
    scaler_type='standard',
    ordinal_categories=None
    ):
    """
    Recibe train, train_test y final_test.
    El scaler se entrena SOLO con train.
    OHE se construye usando todas las categorías presentes en los tres datasets
    para garantizar las mismas columnas.

    Parámetros:
        ordinal_categories: dict opcional con formato
            {"columna": ["categoria_orden_0", "categoria_orden_1", ...]}
            Las columnas incluidas aquí se codifican con OrdinalEncoder y NO con OHE.
    """

    print(f"Normalizando entrada (Escalador: {scaler_type})...")

    # Copias para evitar modificar los originales
    X_train = train_df.copy()
    X_train_test = train_test_df.copy()
    X_final_test = final_test_df.copy()

    if ordinal_categories is None:
        ordinal_categories = {}

    # -------------------------
    # 1. IDENTIFICAR NUMÉRICAS
    # -------------------------
    num_cols = [c for c in X_train.columns if c not in cat_cols]

    # -------------------------
    # 2. SEPARAR CATEGÓRICAS ORDINALES Y NOMINALES
    # -------------------------
    for col in ordinal_categories.keys():
        if col not in cat_cols:
            raise ValueError(
                f"La columna ordinal '{col}' debe estar también en cat_cols."
            )

    ordinal_cols = [col for col in cat_cols if col in ordinal_categories]
    nominal_cols = [col for col in cat_cols if col not in ordinal_categories]

    # -------------------------
    # 3. ORDINAL ENCODING
    # -------------------------
    if ordinal_cols:
        ordinal_encoder = OrdinalEncoder(
            categories=[ordinal_categories[col] for col in ordinal_cols],
            dtype=float,
            handle_unknown='use_encoded_value',
            unknown_value=-1
        )

        X_train[ordinal_cols] = ordinal_encoder.fit_transform(
            X_train[ordinal_cols].astype(str)
        )
        X_train_test[ordinal_cols] = ordinal_encoder.transform(
            X_train_test[ordinal_cols].astype(str)
        )
        X_final_test[ordinal_cols] = ordinal_encoder.transform(
            X_final_test[ordinal_cols].astype(str)
        )

        for col in ordinal_cols:
            print(
                f"Columna ordinal '{col}': {len(ordinal_categories[col])} niveles definidos."
            )

    # -------------------------
    # 4. CONSTRUIR CATEGORÍAS GLOBALES (SOLO NOMINALES)
    # -------------------------
    for col in nominal_cols:

        global_categories = pd.concat([
            X_train[col],
            X_train_test[col],
            X_final_test[col]
        ]).astype(str).unique()

        print(f"Columna '{col}': {len(global_categories)} categorías detectadas.")

        X_train[col] = pd.Categorical(
            X_train[col].astype(str),
            categories=global_categories
        )

        X_train_test[col] = pd.Categorical(
            X_train_test[col].astype(str),
            categories=global_categories
        )

        X_final_test[col] = pd.Categorical(
            X_final_test[col].astype(str),
            categories=global_categories
        )

    # -------------------------
    # 5. ONE HOT ENCODING (SOLO NOMINALES)
    # -------------------------
    X_train = pd.get_dummies(X_train, columns=nominal_cols, dtype=float)
    X_train_test = pd.get_dummies(X_train_test, columns=nominal_cols, dtype=float)
    X_final_test = pd.get_dummies(X_final_test, columns=nominal_cols, dtype=float)

    # -------------------------
    # 6. SCALER (Numéricas + Ordinales)
    # -------------------------
    # OHE se mantiene en [0,1] sin escalar (preserva interpretabilidad)
    # Escalamos solo numéricas + ordinales codificadas
    cols_to_scale = num_cols + ordinal_cols
    
    if scaler_type.lower() == 'standard':
        scaler = StandardScaler()
    elif scaler_type.lower() == 'minmax':
        scaler = MinMaxScaler()
    elif scaler_type.lower() == 'robust':
        scaler = RobustScaler()
    else:
        raise ValueError("scaler_type debe ser 'standard', 'minmax' o 'robust'")

    # Fit SOLO con train
    X_train[cols_to_scale] = scaler.fit_transform(X_train[cols_to_scale])

    # Transform en los tests
    X_train_test[cols_to_scale] = scaler.transform(X_train_test[cols_to_scale])
    X_final_test[cols_to_scale] = scaler.transform(X_final_test[cols_to_scale])

    print(f"Finalizado. Columnas totales: {X_train.shape[1]}")

    return X_train, X_train_test, X_final_test

def split_dataset(
        X_clean,
        Y_clean,
        random_state,
        total_size,
        train_proportion,
        train_test_proportion,
        final_test_proportion,
    ):

    # -------------------------
    # Validaciones
    # -------------------------
    if len(X_clean) < total_size:
        raise ValueError("total_size excede el número de muestras disponibles")

    total_prop = train_proportion + train_test_proportion + final_test_proportion
    if abs(total_prop - 1.0) > 1e-8:
        raise ValueError("Las proporciones deben sumar 1")

    # -------------------------
    # Paso 0
    # Seleccionar total_size manteniendo proporción
    # -------------------------
    if total_size == len(X_clean):
        X_selected = X_clean.copy()
        Y_selected = Y_clean.copy()
    else:
        X_selected, _, Y_selected, _ = train_test_split(
            X_clean,
            Y_clean,
            train_size=total_size,
            random_state=random_state,
            shuffle=True,
            stratify=Y_clean
        )

    # -------------------------
    # Paso 1
    # train vs resto
    # -------------------------
    x_train, x_rest, y_train, y_rest = train_test_split(
        X_selected,
        Y_selected,
        test_size=(1 - train_proportion),
        random_state=random_state,
        shuffle=True,
        stratify=Y_selected
    )

    # -------------------------
    # Paso 2
    # dividir resto en train_test y final_test
    # -------------------------
    relative_final_test = final_test_proportion / (train_test_proportion + final_test_proportion)

    x_train_test, x_final_test, y_train_test, y_final_test = train_test_split(
        x_rest,
        y_rest,
        test_size=relative_final_test,
        random_state=random_state,
        shuffle=True,
        stratify=y_rest
    )

    # -------------------------
    # Info
    # -------------------------
    print("Split completado:")
    print(f"  - Train: {x_train.shape[0]} muestras")
    print(f"  - Train/Test: {x_train_test.shape[0]} muestras")
    print(f"  - Final Test: {x_final_test.shape[0]} muestras\n")

    return (
        x_train, y_train,
        x_train_test, y_train_test,
        x_final_test, y_final_test
    )
