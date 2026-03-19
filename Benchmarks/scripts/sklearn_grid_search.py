import os
import json
from itertools import product
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

from scripts.utils.tests_utils import testKNNConfigs


def generate_knn_configs(
    k_values: Optional[List[int]] = None,
    weights_values: Optional[List[str]] = None,
    algorithms: Optional[List[str]] = None,
    leaf_sizes: Optional[List[int]] = None,
    metrics: Optional[List[str]] = None,
    minkowski_p_values: Optional[List[int]] = None,
    include_redundant_equivalents: bool = True,
) -> List[Tuple[str, dict]]:
    """
    Genera todas las combinaciones válidas de hiperparámetros para KNN.
    Todos los parámetros son opcionales; si no se pasan, se usa el grid completo por defecto.

    Returns:
        Lista de tuplas (nombre_config, params_dict) compatible con testKNNConfigs.
    """
    if k_values is None:
        k_values = list(range(1, 20, 2))
    if weights_values is None:
        weights_values = ["uniform", "distance"]
    if algorithms is None:
        algorithms = ["ball_tree", "kd_tree", "brute"]
    if leaf_sizes is None:
        leaf_sizes = [1, 3, 5, 10, 20, 40, 70, 100]
    if metrics is None:
        # Modo fuerza bruta: incluir también minkowski.
        metrics = ["euclidean", "manhattan", "chebyshev", "minkowski", "cosine", "hamming"]
    if minkowski_p_values is None:
        # p=1 y p=2 equivalen a manhattan/euclidean, pero siguen siendo configuraciones válidas.
        # include_redundant_equivalents permite incluirlas o filtrarlas.

        #nota : quitar para ir mas rapido, tarda mucho 
        minkowski_p_values = [3]# solo p=3 para evitar redundancia con manhattan/euclidean, pero se puede extender a más valores.

    VALID_METRICS = {
        "ball_tree": {"euclidean", "manhattan", "chebyshev", "minkowski"},
        "kd_tree":   {"euclidean", "manhattan", "chebyshev", "minkowski"},
        "brute":     {"euclidean", "manhattan", "chebyshev", "minkowski", "cosine", "hamming"},
    }

    configs: List[Tuple[str, Dict]] = []
    seen_signatures: Set[Tuple[Tuple[str, object], ...]] = set()

    for k, w, algo in product(k_values, weights_values, algorithms):
        valid_metrics = [m for m in metrics if m in VALID_METRICS[algo]]
        if not valid_metrics:
            continue

        leaf_candidates = leaf_sizes if algo in ["kd_tree", "ball_tree"] else [None]

        for metric, leaf in product(valid_metrics, leaf_candidates):
            if metric == "minkowski":
                p_candidates = minkowski_p_values
                if not include_redundant_equivalents:
                    p_candidates = [p for p in p_candidates if p not in {1, 2}]
                if not p_candidates:
                    continue
            else:
                p_candidates = [None]

            for p in p_candidates:
                params = {
                    "n_neighbors": k,
                    "weights": w,
                    "algorithm": algo,
                    "metric": metric,
                }

                if leaf is not None:
                    params["leaf_size"] = leaf

                if p is not None:
                    params["p"] = p

                # Firma canónica para evitar duplicados por parámetros efectivos.
                signature = tuple(sorted(params.items(), key=lambda item: item[0]))
                if signature in seen_signatures:
                    continue
                seen_signatures.add(signature)

                name_parts = [
                    f"k={k}",
                    f"metric={metric}",
                    f"weights={w}",
                    f"algorithm={algo}",
                ]

                if leaf is not None:
                    name_parts.append(f"leaf_size={leaf}")
                if p is not None:
                    name_parts.append(f"p={p}")

                config_name = ", ".join(name_parts)
                configs.append((config_name, params))

    return configs


def run_sklearn_grid_search(
    dataset_config_path: str,
    top_n: int = 10,
    configs: Optional[List[Tuple[str, dict]]] = None,
) -> None:
    """
    Ejecuta una búsqueda exhaustiva de hiperparámetros KNN sobre el dataset indicado.
    Muestra el top_n de configuraciones por accuracy en test.

    Parameters:
        dataset_config_path: ruta al JSON de configuración del dataset
                             (e.g. ./configs/employee/datasets_data/npz_data_config_5.json)
        top_n:               número de mejores configuraciones a mostrar
        configs:             lista de (nombre, params) a probar; si None usa generate_knn_configs()
    """
    if not os.path.exists(dataset_config_path):
        raise FileNotFoundError(f"No se encontró el archivo de configuración: {dataset_config_path}")

    with open(dataset_config_path, "r") as f:
        info = json.load(f)

    train_data = np.load(info["pathTrain"])
    train_test_data = np.load(info["pathTrainTest"])
    final_test_data = np.load(info["pathFinalTest"])

    x_train = train_data["X"]
    y_train = train_data["Y"]

    x_test = np.vstack([train_test_data["X"], final_test_data["X"]])
    y_test = np.hstack([train_test_data["Y"], final_test_data["Y"]])

    if configs is None:
        configs = generate_knn_configs()

    print(f"Total de configuraciones a evaluar: {len(configs)}")
    testKNNConfigs(x_train, x_test, y_train, y_test, configs=configs, top_n=top_n)
