import json
import os
import time

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

from scripts.knn_interfaces.scbr_adapter_knn import scbr_adapter_knn
from scripts.scbr.wrapper import SCBR_NativeLoader
from scripts.worker_tcp.debug_logger import DebugLogger
from scripts.worker_tcp.worker_defaults import WorkerDefaults


class GeneticEvaluationSession:
    """
    Mantiene viva toda la parte costosa del evaluador.

    Este objeto se crea una sola vez por proceso worker y conserva en memoria:
    - la DLL nativa ya cargada
    - el dataset de evaluacion
    - la casebase ya construida

    Cada request solo cambia el reorder config, lanza la query y calcula accuracy.
    """

    def __init__(self, debug: bool, dataset_config_path: str, process_start: float, test_split: str = "train_test"):
        self.debug = debug
        self.logger = DebugLogger(debug)
        self.project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        self.dataset_config_path = self._resolve_path(dataset_config_path)
        self.test_split = test_split
        self.process_start = process_start
        self.startup_timings = {}
        self.knn = None
        self.dataset = None
        self.x_test = None
        self.y_test = None

        os.chdir(self.project_root)
        self.library_params = self._build_library_params()
        self._initialize_once()

    def _resolve_path(self, path: str) -> str:
        """Resuelve rutas relativas respecto a la raiz del proyecto Benchmarks."""
        if os.path.isabs(path):
            return path
        return os.path.abspath(os.path.join(self.project_root, path))

    def _measure(self, name: str, func):
        """
        Wrapper de medicion para fases de startup.

        Se usa en la inicializacion porque ahi todas las fases tienen el mismo patron:
        ejecutar una funcion una sola vez, medir cuanto tarda y registrar el dato si
        debug esta activo.
        """
        start = time.perf_counter()
        result = func()
        elapsed = time.perf_counter() - start
        if self.debug:
            self.startup_timings[name] = elapsed
            self.logger.log(f"{name}: {elapsed:.4f}s")
        return result

    def _get_dataset_group(self):
        """
        Devuelve la sub-clase de WorkerDefaults correspondiente al dataset activo,
        detectando el nombre del problema en la ruta del dataset config.
        """
        normalized = self.dataset_config_path.lower().replace("\\", "/")
        if "loan_approval" in normalized:
            return WorkerDefaults.LoanApproval
        if "water_potability" in normalized:
            return WorkerDefaults.WaterPotability
        if "stellar" in normalized:
            return WorkerDefaults.Stellar
        return WorkerDefaults.Employee

    def _build_library_params(self) -> dict:
        """
        Los parametros del backend son fijos para todo el worker.

        Java solo manda por request aquello que realmente cambia durante el GA:
        - k
        - reorder_config_path

        Las rutas de compresion, schema y los codecs clave/valor se derivan
        automaticamente del grupo de dataset detectado desde dataset_config_path,
        sin depender de los atributos estaticos de nivel de clase de WorkerDefaults.
        """
        group = self._get_dataset_group()
        return {
            "n_neighbors": -1,
            "serialization_format": 0,
            "compression_config_path": self._resolve_path(group.COMPRESSION_CONFIG),
            "reorder_config_path": self._resolve_path(group.INITIAL_REORDER_CONFIG),
            "order_data_schema_path": self._resolve_path(group.ORDER_SCHEMA),
            "unorder_data_schema_path": self._resolve_path(group.UNORDER_SCHEMA),
            "key_encoder": group.KEY_ENCODER,
            "value_decoder": group.VALUE_DECODER,
        }

    def _initialize_once(self):
        self._measure("library_loading_time", SCBR_NativeLoader.load_library)

        def load_dataset_config():
            with open(self.dataset_config_path, "r", encoding="utf-8") as dataset_file:
                return json.load(dataset_file)

        self.dataset = self._measure("config_loading_time", load_dataset_config)

        def load_test_data():
            train_test_data = np.load(self._resolve_path(self.dataset["pathTrainTest"]), allow_pickle=True)
            final_test_data = np.load(self._resolve_path(self.dataset["pathFinalTest"]), allow_pickle=True)
            return train_test_data, final_test_data

        train_test_data, final_test_data = self._measure("data_loading_time", load_test_data)

        if self.test_split == "final_test":
            self.x_test = final_test_data["X"]
            self.y_test = final_test_data["Y"]
        elif self.test_split == "all_test":
            self.x_test = np.vstack([train_test_data["X"], final_test_data["X"]])
            self.y_test = np.hstack([train_test_data["Y"], final_test_data["Y"]])
        else:
            self.x_test = train_test_data["X"]
            self.y_test = train_test_data["Y"]

        self.knn = scbr_adapter_knn()

        def fit_casebase():
            self.knn.fit(self._resolve_path(self.dataset["pathTrain"]), self.library_params)

        self._measure("model_fitting_time", fit_casebase)

        if self.debug:
            self.logger.log("Worker listo para recibir solicitudes.")
            self.logger.log(
                f"Startup wall time desde import: {time.perf_counter() - self.process_start:.4f}s"
            )

    def evaluate(self, k: int, reorder_config_path: str) -> dict:
        """
        Ejecuta una evaluacion completa.

        En modo normal devuelve solo accuracy.
        En modo debug anade metricas y tiempos para diagnostico.
        """
        if k <= 0:
            raise ValueError("k debe ser un entero positivo")

        resolved_reorder_path = self._resolve_path(reorder_config_path)
        if not os.path.exists(resolved_reorder_path):
            raise FileNotFoundError(f"No existe el fichero reorder config: {resolved_reorder_path}")

        # Estas mediciones se hacen de forma explicita porque corresponden a etapas
        # distintas de cada request. Asi queda claro que el coste de una evaluacion se
        # divide en reorder, query y calculo de metricas.
        start_reorder = time.perf_counter()
        self.knn.casebase.set_reorder_config_from_file(resolved_reorder_path)
        reorder_time = time.perf_counter() - start_reorder

        start_query = time.perf_counter()
        y_pred = self.knn.query(self.x_test, k=k, batch=True)
        query_time = time.perf_counter() - start_query

        start_metrics = time.perf_counter()
        accuracy = float(accuracy_score(self.y_test, y_pred))
        metrics_time = time.perf_counter() - start_metrics

        result = {"accuracy": accuracy}

        if self.debug:
            result.update(
                {
                    "precision": float(precision_score(self.y_test, y_pred, average="macro")),
                    "recall": float(recall_score(self.y_test, y_pred, average="macro")),
                    "f1": float(f1_score(self.y_test, y_pred, average="macro")),
                    "confusion_matrix": confusion_matrix(self.y_test, y_pred).tolist(),
                    "timings": {
                        "reorder_time": reorder_time,
                        "query_time": query_time,
                        "metrics_time": metrics_time,
                        "total_eval_time": reorder_time + query_time + metrics_time,
                    },
                }
            )
            self.logger.log(
                "Evaluacion completada | "
                f"k={k} | reorder={resolved_reorder_path} | accuracy={accuracy:.6f}"
            )

        return result

    def get_debug_info(self) -> dict:
        info = {
            "dataset_config_path": self.dataset_config_path,
            "test_split": self.test_split,
            "project_root": self.project_root,
            "worker_pid": os.getpid(),
        }
        if self.debug:
            info["startup_timings"] = dict(self.startup_timings)
            info["process_wall_since_import"] = time.perf_counter() - self.process_start
        return info

    def close(self):
        if self.knn is not None:
            self.knn.clear()