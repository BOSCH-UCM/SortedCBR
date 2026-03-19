import os
import json
import time
import tracemalloc
from typing import Optional

import numpy as np
import pandas as pd

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

from scripts.knn_interfaces.sklearn_adapter_knn import sklearn_adapter_knn
from scripts.knn_interfaces.scbr_adapter_knn import scbr_adapter_knn


def compute_stats(values):
    values = np.array(values)
    return {
        "avg": float(np.mean(values)),
        "min": float(np.min(values)),
        "max": float(np.max(values)),
        "std": float(np.std(values))
    }


def compute_percentiles(values):
    return {
        "latency_p1":  float(np.percentile(values, 1)),
        "latency_p5":  float(np.percentile(values, 5)),
        "latency_p25": float(np.percentile(values, 25)),
        "latency_p50": float(np.percentile(values, 50)),
        "latency_p75": float(np.percentile(values, 75)),
        "latency_p95": float(np.percentile(values, 95)),
        "latency_p99": float(np.percentile(values, 99)),
    }


def run_benchmark(
    benchmark_config,
    experiments_are_files: bool = True,
    output_dir: str = "./results/raw/employee",
    output_filename: Optional[str] = None
):
    results = []

    print(f"\n=== Ejecutando Benchmark: {benchmark_config['name']} ===\n")

    for experiment_json in benchmark_config["experiments"]:

        if experiments_are_files:
            with open(experiment_json, "r") as f:
                experiment = json.load(f)
        else:
            experiment = experiment_json

        print(f"\nExperiment: {experiment['name']}")

        if experiments_are_files:
            with open(experiment["dataset_json"], "r") as f:
                dataset = json.load(f)
        else:
            dataset = experiment["dataset_json"]

        print(f"Dataset: {dataset['name']} ({dataset['size_total']} samples)")

        if experiments_are_files:
            with open(experiment["library_json"], "r") as f:
                library = json.load(f)
        else:
            library = experiment["library_json"]

        print(f"Librería: {library['library']} - {library['name']}")

        n_runs = experiment.get("repetitions")
        use_batch = experiment.get("use_batch")

        build_times = []
        query_times = []
        per_query_times = []

        train_test_data = np.load(dataset['pathTrainTest'], allow_pickle=True)
        final_test_data = np.load(dataset['pathFinalTest'], allow_pickle=True)

        train_size_bytes = os.path.getsize(dataset['pathTrain'])
        train_test_size_bytes = os.path.getsize(dataset['pathTrainTest'])
        final_test_size_bytes = os.path.getsize(dataset['pathFinalTest'])
        total_disk_bytes = train_size_bytes + train_test_size_bytes + final_test_size_bytes

        n_train = dataset["size_train"]
        n_train_test = dataset["size_train_test"]
        n_final_test = dataset["size_final_test"]
        total_cases = dataset["size_total"]
        avg_case_size_bytes = total_disk_bytes / total_cases

        X_test = np.vstack([train_test_data["X"], final_test_data["X"]])
        y_test = np.hstack([train_test_data["Y"], final_test_data["Y"]])

        k = library['libraryParams'].get('n_neighbors')
        y_pred_final = None

        for run in range(n_runs):

            print(f"\n--- Run {run+1}/{n_runs} ---")

            if library['library'] == 'sklearn':
                knn = sklearn_adapter_knn()
            elif library['library'] == 'scbr':
                knn = scbr_adapter_knn()
            else:
                raise NotImplementedError(f"Librería no soportada: {library['library']}")

            library_params = dict(library.get('libraryParams', {}))

            # En SCBR: usa reorder de librería; si falta, toma el del dataset.
            if library['library'] == 'scbr':
                dataset_reorder = dataset.get('reorder_config_path')
                if not library_params.get('reorder_config_path_initialize') and dataset_reorder:
                    library_params['reorder_config_path_initialize'] = dataset_reorder
                if not library_params.get('reorder_config_path_after_load') and dataset_reorder:
                    library_params['reorder_config_path_after_load'] = dataset_reorder

            tracemalloc.start()

            start_time = time.time()
            knn.fit(dataset['pathTrain'], library_params)
            build_time = time.time() - start_time
            build_times.append(build_time)

            current, peak = tracemalloc.get_traced_memory()
            memory_build_peak = peak
            tracemalloc.stop()

            print(f"Build time: {build_time:.4f}s")

            if use_batch:
                start_time = time.time()
                y_pred = knn.query(X_test, k, batch=True)
                total_query_time = time.time() - start_time
                query_times.append(total_query_time)
                print(f"Query total time: {total_query_time:.4f}s")
            else:
                start_time_total = time.time()
                preds = []
                for i in range(X_test.shape[0]):
                    start = time.time()
                    pred = knn.query(X_test[i:i+1], k, batch=False)[0]
                    latency = time.time() - start
                    per_query_times.append(latency)
                    preds.append(pred)
                total_query_time = time.time() - start_time_total
                query_times.append(total_query_time)
                y_pred = np.array(preds)
                print(f"Query total time: {total_query_time:.4f}s")

            y_pred_final = y_pred
            knn.clear()

        build_stats = compute_stats(build_times)
        model_size = knn.get_model_size()

        query_stats = compute_stats(query_times)
        avg_per_query = query_stats["avg"] / len(X_test)

        latency_stats = compute_percentiles(per_query_times) if not use_batch else {}

        accuracy  = accuracy_score(y_test, y_pred_final)
        precision = precision_score(y_test, y_pred_final, average="macro")
        recall    = recall_score(y_test, y_pred_final, average="macro")
        f1        = f1_score(y_test, y_pred_final, average="macro")

        print("\n--- Classification metrics ---")
        print("Accuracy:",  accuracy)
        print("Precision:", precision)
        print("Recall:",    recall)
        print("F1:",        f1)

        result = {
            "library_name":      library["library"],
            "experiment":        experiment["name"],
            "dataset_data_name": dataset["name"],
            "library_data_name": library["name"],

            "build_time_avg": build_stats["avg"],
            "build_time_min": build_stats["min"],
            "build_time_max": build_stats["max"],
            "build_time_std": build_stats["std"],
            "memory_build_peak": memory_build_peak,
            "model_size_bytes":  model_size,

            "query_time_avg_total": query_stats["avg"],
            "query_time_min_total": query_stats["min"],
            "query_time_max_total": query_stats["max"],
            "query_time_std_total": query_stats["std"],
            "query_time_avg_per_query": avg_per_query,

            "accuracy":         accuracy,
            "precision_macro":  precision,
            "recall_macro":     recall,
            "f1_macro":         f1,

            "train_size_bytes":       train_size_bytes,
            "train_test_size_bytes":  train_test_size_bytes,
            "final_test_size_bytes":  final_test_size_bytes,
            "total_disk_bytes":       total_disk_bytes,
            "train_size":             str(n_train),
            "train_test_size":        str(n_train_test),
            "final_test_size":        str(n_final_test),
            "total_cases":            total_cases,
            "avg_case_size_bytes":    avg_case_size_bytes,
        }

        result.update(latency_stats)
        results.append(result)

    df = pd.DataFrame(results)
    print("\n=== RESULTADOS ===")
    print(df)

    if output_filename is None:
        output_filename = f"{benchmark_config['name']}_results.csv"

    os.makedirs(output_dir, exist_ok=True)
    csv_path = os.path.join(output_dir, output_filename)
    df.to_csv(csv_path, index=False)
    print(f"\nResultados guardados en {csv_path}")


def run_benchmarks_from_file(
    benchmark_config_path: str,
    output_dir: str = "./results/raw/employee",
    output_filename: Optional[str] = None
):
    with open(benchmark_config_path, "r") as f:
        benchmark_config = json.load(f)

    run_benchmark(
        benchmark_config,
        output_dir=output_dir,
        output_filename=output_filename
    )
