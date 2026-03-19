

class knn_adapter_interface:
    
    def fit(self, train_path: str, library_params: dict):
        """
        Construye la estructura de datos para realizar KNN a partir de un archivo de entrenamiento.
        
        - train_path: str, ruta al archivo que contiene el dataset de entrenamiento (por ejemplo .npy)
        - library_params: dict, parámetros específicos de la librería/algoritmo que se interpretarán según la implementación
        
        Ejemplo de uso en cada librería:
            Sklearn: {'algorithm': 'kd_tree', 'leaf_size': 30, 'metric': 'euclidean', 'k': 5}
            FAISS: {'index_type': 'IVFFlat', 'metric': 'L2', 'nlist': 100}
            Mi librería: {'k': 5, 'distance_metric': 'euclidean'}
        """
        raise NotImplementedError

    def query(self, X_query, k, batch=True):
        """
        Realiza consultas KNN sobre X_query.

        - X_query: np.ndarray con las features de consulta
        - k: número de vecinos
        - batch: ejecutar en bloque o uno a uno

        Returns:
            np.ndarray con las predicciones Y para cada fila de X_query
        """
        raise NotImplementedError

    def get_model_size(self):
        """
        Retorna tamaño en memoria de la estructura construida.
        Útil para medir 'model_size_bytes'.
        """
        raise NotImplementedError

    def clear(self):
        """
        Libera recursos si la librería los mantiene en memoria
        """
        raise NotImplementedError