import sys
import gc

from scripts.knn_interfaces.knn_adapter_interface import knn_adapter_interface
from sklearn.neighbors import KNeighborsClassifier
import numpy as np


def _get_deep_size(obj, seen=None):
    """
    Calcula tamaño real en memoria de un objeto Python recursivamente.
    """
    size = sys.getsizeof(obj)

    if seen is None:
        seen = set()

    obj_id = id(obj)

    if obj_id in seen:
        return 0

    seen.add(obj_id)

    if isinstance(obj, dict):
        size += sum(_get_deep_size(v, seen) for v in obj.values())
        size += sum(_get_deep_size(k, seen) for k in obj.keys())

    elif hasattr(obj, "__dict__"):
        size += _get_deep_size(obj.__dict__, seen)

    elif hasattr(obj, "__iter__") and not isinstance(obj, (str, bytes, bytearray)):
        size += sum(_get_deep_size(i, seen) for i in obj)

    return size


class sklearn_adapter_knn(knn_adapter_interface):
    def __init__(self):
        self.model = None

    def fit(self, train_path: str, library_params: dict):
        """
        Construye el modelo KNN a partir de un .npz que contenga:
          - "X": características
          - "Y": etiquetas
        """
        data = np.load(train_path)
        X, y = data["X"], data["Y"]

        self.model = KNeighborsClassifier(**library_params)
        self.model.fit(X, y)
    
    def query(self, X_query, k, batch=True):

        if batch:
            return self.model.predict(X_query)

        # query una a una (más justo para benchmark)
        preds = []
        for i in range(X_query.shape[0]):
            pred = self.model.predict(X_query[i:i+1])[0]
            preds.append(pred)

        return np.array(preds)
    

    def get_model_size(self):
        """
        Retorna tamaño en memoria del modelo sklearn en bytes.
        """
        if self.model is None:
            return 0

        return _get_deep_size(self.model)
    

    def clear(self):
        """
        Libera el modelo y fuerza recolección de memoria.
        """
        self.model = None
        gc.collect()