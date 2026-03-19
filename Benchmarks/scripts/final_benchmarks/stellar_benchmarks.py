import json
import os
from typing import Dict, List, Optional

from scripts.scbr.wrapper import SCBR_NativeLoader
from scripts.benchmark_runner import run_benchmark
from scripts.benchmark_visualizer import visualize_benchmarks
from scripts.sklearn_grid_search import run_sklearn_grid_search


BEST_STELLAR_SKLEARN_LIBRARY_CONFIG_PATH = "./configs/stellar/libraries_data/sklearn_data_best.json"
DEFAULT_STELLAR_SCBR_LIBRARY_CONFIG_PATH = "./configs/stellar/libraries_data/scbr_data_01.json"
DEFAULT_STELLAR_SCBR_REORDER_CONFIG_PATH_INITIALIZE = "./configs/stellar/scbr/reorder_01.cfg"
DEFAULT_STELLAR_SCBR_REORDER_CONFIG_PATH_AFTER_LOAD = "./configs/stellar/scbr/best_accuracy/all_test_k_3.cfg"

DEFAULT_STELLAR_BENCHMARK_K = 3
DEFAULT_STELLAR_DATASET_COUNT = 11


def _load_json_file(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _load_dataset_configs(prefix: str, count: int = DEFAULT_STELLAR_DATASET_COUNT) -> List[Dict]:
    configs = []
    for i in range(count):
        path = f"./configs/stellar/datasets_data/{prefix}_data_config_{i}.json"
        configs.append(_load_json_file(path))
    return configs


def build_stellar_scbr_vs_sklearn_benchmark(
    k: int = DEFAULT_STELLAR_BENCHMARK_K,
    use_batch: bool = True,
    repetitions: int = 5,
    sklearn_library_config_path: str = BEST_STELLAR_SKLEARN_LIBRARY_CONFIG_PATH,
    scbr_library_config_path: str = DEFAULT_STELLAR_SCBR_LIBRARY_CONFIG_PATH,
    scbr_reorder_config_path_initialize: Optional[str] = DEFAULT_STELLAR_SCBR_REORDER_CONFIG_PATH_INITIALIZE,
    scbr_reorder_config_path_after_load: Optional[str] = DEFAULT_STELLAR_SCBR_REORDER_CONFIG_PATH_AFTER_LOAD,
    dataset_count: int = DEFAULT_STELLAR_DATASET_COUNT,
) -> Dict:
    sklearn_library = _load_json_file(sklearn_library_config_path)
    scbr_library = _load_json_file(scbr_library_config_path)
    scbr_library = json.loads(json.dumps(scbr_library))
    scbr_library["libraryParams"]["n_neighbors"] = k

    if scbr_reorder_config_path_initialize is not None:
        scbr_library["libraryParams"]["reorder_config_path_initialize"] = scbr_reorder_config_path_initialize
        scbr_library["libraryParams"].pop("reorder_config_path", None)

    if scbr_reorder_config_path_after_load is not None:
        scbr_library["libraryParams"]["reorder_config_path_after_load"] = scbr_reorder_config_path_after_load

    scbr_datasets = _load_dataset_configs(prefix="cb", count=dataset_count)
    sklearn_datasets = _load_dataset_configs(prefix="npz", count=dataset_count)

    scbr_name_suffix = f"k{k}"
    if scbr_reorder_config_path_after_load:
        reorder_name = os.path.splitext(os.path.basename(scbr_reorder_config_path_after_load))[0]
        scbr_name_suffix = f"{reorder_name}_{scbr_name_suffix}"
    scbr_library["name"] = f"scbr_stellar_{scbr_name_suffix}"

    benchmark_config = {
        "name": f"{scbr_library['name']}_vs_{sklearn_library['name']}_batch_{use_batch}",
        "experiments": [],
    }

    for dataset in scbr_datasets:
        benchmark_config["experiments"].append({
            "name": f"{scbr_library['name']}_{dataset['name']}",
            "repetitions": repetitions,
            "use_batch": use_batch,
            "library_json": scbr_library,
            "dataset_json": dataset,
        })

    for dataset in sklearn_datasets:
        benchmark_config["experiments"].append({
            "name": f"{sklearn_library['name']}_{dataset['name']}",
            "repetitions": repetitions,
            "use_batch": use_batch,
            "library_json": sklearn_library,
            "dataset_json": dataset,
        })

    return benchmark_config


def get_stellar_scbr_vs_sklearn_csv_path(
    k: int = DEFAULT_STELLAR_BENCHMARK_K,
    use_batch: bool = True,
    output_dir: str = "./results/raw/stellar",
    output_filename: Optional[str] = None,
    sklearn_library_config_path: str = BEST_STELLAR_SKLEARN_LIBRARY_CONFIG_PATH,
    scbr_library_config_path: str = DEFAULT_STELLAR_SCBR_LIBRARY_CONFIG_PATH,
    scbr_reorder_config_path_initialize: Optional[str] = DEFAULT_STELLAR_SCBR_REORDER_CONFIG_PATH_INITIALIZE,
    scbr_reorder_config_path_after_load: Optional[str] = DEFAULT_STELLAR_SCBR_REORDER_CONFIG_PATH_AFTER_LOAD,
    dataset_count: int = DEFAULT_STELLAR_DATASET_COUNT,
) -> str:
    name = build_stellar_scbr_vs_sklearn_benchmark(
        k=k,
        use_batch=use_batch,
        repetitions=1,
        sklearn_library_config_path=sklearn_library_config_path,
        scbr_library_config_path=scbr_library_config_path,
        scbr_reorder_config_path_initialize=scbr_reorder_config_path_initialize,
        scbr_reorder_config_path_after_load=scbr_reorder_config_path_after_load,
        dataset_count=dataset_count,
    )["name"]
    if output_filename is None:
        output_filename = f"{name}_results.csv"
    return os.path.join(output_dir, output_filename)


def run_stellar_scbr_vs_sklearn_benchmark(
    k: int = DEFAULT_STELLAR_BENCHMARK_K,
    use_batch: bool = True,
    repetitions: int = 5,
    output_dir: str = "./results/raw/stellar",
    output_filename: Optional[str] = None,
    visualize_results: bool = False,
    sklearn_library_config_path: str = BEST_STELLAR_SKLEARN_LIBRARY_CONFIG_PATH,
    scbr_library_config_path: str = DEFAULT_STELLAR_SCBR_LIBRARY_CONFIG_PATH,
    scbr_reorder_config_path_initialize: Optional[str] = DEFAULT_STELLAR_SCBR_REORDER_CONFIG_PATH_INITIALIZE,
    scbr_reorder_config_path_after_load: Optional[str] = DEFAULT_STELLAR_SCBR_REORDER_CONFIG_PATH_AFTER_LOAD,
    dataset_count: int = DEFAULT_STELLAR_DATASET_COUNT,
) -> str:
    SCBR_NativeLoader.load_library()

    benchmark_config = build_stellar_scbr_vs_sklearn_benchmark(
        k=k,
        use_batch=use_batch,
        repetitions=repetitions,
        sklearn_library_config_path=sklearn_library_config_path,
        scbr_library_config_path=scbr_library_config_path,
        scbr_reorder_config_path_initialize=scbr_reorder_config_path_initialize,
        scbr_reorder_config_path_after_load=scbr_reorder_config_path_after_load,
        dataset_count=dataset_count,
    )

    if output_filename is None:
        output_filename = f"{benchmark_config['name']}_results.csv"

    os.makedirs(output_dir, exist_ok=True)
    csv_path = os.path.join(output_dir, output_filename)

    run_benchmark(
        benchmark_config,
        experiments_are_files=False,
        output_dir=output_dir,
        output_filename=output_filename,
    )

    if visualize_results:
        visualize_benchmarks(results_csv_path=csv_path)

    return csv_path


def visualize_stellar_scbr_vs_sklearn_benchmark(
    csv_path: str,
    export_dir: Optional[str] = None,
    show: bool = True,
) -> None:
    visualize_benchmarks(results_csv_path=csv_path, export_dir=export_dir, show=show)


def visualize_stellar_scbr_vs_sklearn_saved_results(
    k: int = DEFAULT_STELLAR_BENCHMARK_K,
    use_batch: bool = True,
    output_dir: str = "./results/raw/stellar",
    output_filename: Optional[str] = None,
    save_charts: bool = False,
    charts_dir: Optional[str] = None,
    show: bool = True,
    sklearn_library_config_path: str = BEST_STELLAR_SKLEARN_LIBRARY_CONFIG_PATH,
    scbr_library_config_path: str = DEFAULT_STELLAR_SCBR_LIBRARY_CONFIG_PATH,
    scbr_reorder_config_path_initialize: Optional[str] = DEFAULT_STELLAR_SCBR_REORDER_CONFIG_PATH_INITIALIZE,
    scbr_reorder_config_path_after_load: Optional[str] = DEFAULT_STELLAR_SCBR_REORDER_CONFIG_PATH_AFTER_LOAD,
    dataset_count: int = DEFAULT_STELLAR_DATASET_COUNT,
) -> str:
    csv_path = get_stellar_scbr_vs_sklearn_csv_path(
        k=k,
        use_batch=use_batch,
        output_dir=output_dir,
        output_filename=output_filename,
        sklearn_library_config_path=sklearn_library_config_path,
        scbr_library_config_path=scbr_library_config_path,
        scbr_reorder_config_path_initialize=scbr_reorder_config_path_initialize,
        scbr_reorder_config_path_after_load=scbr_reorder_config_path_after_load,
        dataset_count=dataset_count,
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
            charts_dir = f"./results/plots/stellar/{batch_label}"
        resolved_export_dir = charts_dir

    visualize_stellar_scbr_vs_sklearn_benchmark(
        csv_path,
        export_dir=resolved_export_dir,
        show=show,
    )

    return csv_path


def run_sklearn_grid_search_validation_stellar(
    dataset_config_path: str = "./configs/stellar/datasets_data/npz_data_config_4.json",
    top_n: int = 10,
) -> None:
    """
    Ejecuta grid search de sklearn para validar de dónde sale la mejor configuración.

    Parameters:
        dataset_config_path: ruta al JSON de configuración del dataset npz
        top_n:               número de mejores configuraciones a mostrar
    """
    run_sklearn_grid_search(dataset_config_path=dataset_config_path, top_n=top_n)


def runStellarBenchmarks(
    run_benchmarks: bool = True,
    visualize_results: bool = False,
    save_charts: bool = False,
) -> None:
    RUN_BENCHMARKS = run_benchmarks
    VISUALIZE_RESULTS = visualize_results

    if RUN_BENCHMARKS:
        run_stellar_scbr_vs_sklearn_benchmark(use_batch=True, repetitions=5)
        run_stellar_scbr_vs_sklearn_benchmark(use_batch=False, repetitions=5)

    if VISUALIZE_RESULTS:
        visualize_stellar_scbr_vs_sklearn_saved_results(use_batch=True, save_charts=save_charts)
        visualize_stellar_scbr_vs_sklearn_saved_results(use_batch=False, save_charts=save_charts)
