import json
import os
from typing import Dict, List, Optional

from scripts.scbr.wrapper import SCBR_NativeLoader
from scripts.benchmark_runner import run_benchmark
from scripts.benchmark_visualizer import visualize_benchmarks

from scripts.sklearn_grid_search import run_sklearn_grid_search

def _load_dataset_configs(prefix: str, count: int = 6) -> List[Dict]:
    configs = []
    for i in range(count):
        path = f"./configs/employee/datasets_data/{prefix}_data_config_{i}.json"
        with open(path, "r") as f:
            configs.append(json.load(f))
    return configs


def build_employee_scbr_vs_sklearn_k13_benchmark(use_batch: bool = True, repetitions: int = 5) -> Dict:
    scbr_library = {
        "name": "scbr_best_accuracy_all_test_k13",
        "library": "scbr",
        "version": "0.4.0",
        "libraryParams": {
            "n_neighbors": 13,
            "serialization_format": 0,
            "compression_config_path": "./configs/employee/scbr/compression.cfg",
            "reorder_config_path_initialize": "./configs/employee/scbr/reorder_02.cfg",
            "reorder_config_path_after_load": "./configs/employee/scbr/best_accuracy/all_test_k_13.cfg",
            "order_data_schema_path": "./resources/employee/employee_key.bfbs",
            "unorder_data_schema_path": "./resources/employee/employee_value.bfbs",
            "key_encoder": "employee_default"
        }
    }

    sklearn_library = {
        "name": "sklearn_k13_hamming_uniform_brute_leaf1",
        "library": "sklearn",
        "version": "1.3.0",
        "libraryParams": {
            "n_neighbors": 13,
            "metric": "hamming",
            "weights": "uniform",
            "algorithm": "brute",
            "leaf_size": 1
        }
    }

    scbr_datasets = _load_dataset_configs(prefix="cb")
    sklearn_datasets = _load_dataset_configs(prefix="npz")

    benchmark_config = {
        "name": f"employee_scbr_best_accuracy_all_test_k13_vs_sklearn_k13_hamming_batch_{use_batch}",
        "experiments": []
    }

    for dataset in scbr_datasets:
        benchmark_config["experiments"].append({
            "name": f"{scbr_library['name']}_{dataset['name']}",
            "repetitions": repetitions,
            "use_batch": use_batch,
            "library_json": scbr_library,
            "dataset_json": dataset
        })

    for dataset in sklearn_datasets:
        benchmark_config["experiments"].append({
            "name": f"{sklearn_library['name']}_{dataset['name']}",
            "repetitions": repetitions,
            "use_batch": use_batch,
            "library_json": sklearn_library,
            "dataset_json": dataset
        })

    return benchmark_config


def get_employee_scbr_vs_sklearn_k13_csv_path(
    use_batch: bool,
    output_dir: str = "./results/raw/employee",
    output_filename: Optional[str] = None,
) -> str:
    name = build_employee_scbr_vs_sklearn_k13_benchmark(use_batch=use_batch, repetitions=1)["name"]
    if output_filename is None:
        output_filename = f"{name}_results.csv"
    return os.path.join(output_dir, output_filename)


def run_employee_scbr_vs_sklearn_k13_benchmark(
    use_batch: bool = True,
    repetitions: int = 5,
    output_dir: str = "./results/raw/employee",
    output_filename: Optional[str] = None,
    visualize_results: bool = False,
) -> str:
    SCBR_NativeLoader.load_library()

    benchmark_config = build_employee_scbr_vs_sklearn_k13_benchmark(
        use_batch=use_batch,
        repetitions=repetitions
    )

    if output_filename is None:
        output_filename = f"{benchmark_config['name']}_results.csv"

    csv_path = os.path.join(output_dir, output_filename)

    run_benchmark(
        benchmark_config,
        experiments_are_files=False,
        output_dir=output_dir,
        output_filename=output_filename
    )

    if visualize_results:
        visualize_benchmarks(results_csv_path=csv_path)

    return csv_path


def visualize_employee_scbr_vs_sklearn_k13_benchmark(
    csv_path: str,
    export_dir: Optional[str] = None,
    show: bool = True,
):
    visualize_benchmarks(results_csv_path=csv_path, export_dir=export_dir, show=show)


def visualize_employee_scbr_vs_sklearn_k13_saved_results(
    use_batch: bool,
    output_dir: str = "./results/raw/employee",
    output_filename: Optional[str] = None,
    save_charts: bool = False,
    charts_dir: Optional[str] = None,
    show: bool = True,
) -> str:
    csv_path = get_employee_scbr_vs_sklearn_k13_csv_path(
        use_batch=use_batch,
        output_dir=output_dir,
        output_filename=output_filename
    )

    if not os.path.exists(csv_path):
        raise FileNotFoundError(
            f"No existe el CSV para visualizar: {csv_path}. "
            "Ejecuta primero el benchmark o pasa output_filename correcto."
        )

    resolved_export_dir = None
    if save_charts:
        if charts_dir is None:
            batch_label = "batch_true" if use_batch else "batch_false"
            charts_dir = f"./results/plots/employee/{batch_label}"
        resolved_export_dir = charts_dir

    visualize_employee_scbr_vs_sklearn_k13_benchmark(
        csv_path,
        export_dir=resolved_export_dir,
        show=show
    )

    return csv_path


def run_sklearn_grid_search_validation(
    dataset_config_path: str = "./configs/employee/datasets_data/npz_data_config_5.json",
    top_n: int = 10,
) -> None:
    """
    Ejecuta grid search de sklearn para validar de dónde sale la mejor configuración.

    Parameters:
        dataset_config_path: ruta al JSON de configuración del dataset npz
        top_n:               número de mejores configuraciones a mostrar
    """
    run_sklearn_grid_search(dataset_config_path=dataset_config_path, top_n=top_n)


def runEmployeeBenchmarks(run_benchmarks: bool = True, visualize_results: bool = False, save_charts: bool = False):
    RUN_BENCHMARKS = run_benchmarks
    VISUALIZE_RESULTS = visualize_results

    if RUN_BENCHMARKS:
        run_employee_scbr_vs_sklearn_k13_benchmark(use_batch=True, repetitions=5)
        run_employee_scbr_vs_sklearn_k13_benchmark(use_batch=False, repetitions=5)

    if VISUALIZE_RESULTS:
        visualize_employee_scbr_vs_sklearn_k13_saved_results(use_batch=True,    save_charts=save_charts)
        visualize_employee_scbr_vs_sklearn_k13_saved_results(use_batch=False, save_charts=save_charts)
