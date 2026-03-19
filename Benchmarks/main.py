import os
import json
import time
from typing import List, Dict, Any, Optional

import numpy as np

from scripts.datasets_generators.loan_approval.clean_loan_approval_dataset import generate_loan_approval_datasets_splits
from scripts.datasets_generators.loan_approval.datasets_loan_approval_generator_cb import generateLoanApprovalDatasetsHybridCB
from scripts.datasets_generators.loan_approval.datasets_loan_approval_generator_npz import generate_loan_approval_datasets_npz
from scripts.datasets_generators.stellar.datasets_stellar_generator_cb import generateStellarDatasetsHybridCB
from scripts.datasets_generators.stellar.datasets_stellar_generator_npz import generate_stellar_datasets_npz
from scripts.datasets_generators.water_potability.datasets_water_potability_generator_cb import generateWaterPotabilityDatasetsHybridCB
from scripts.datasets_generators.water_potability.datasets_water_potability_generator_npz import generateWaterPotabilityDatasetsNPZ
from scripts.final_benchmarks.loan_approval_benchmarks import run_sklearn_grid_search_validation_loan_approval, runLoanApprovalBenchmarks
from scripts.final_benchmarks.stellar_benchmarks import run_sklearn_grid_search_validation_stellar, runStellarBenchmarks
from scripts.final_benchmarks.water_potability_benchmarks import run_sklearn_grid_search_validation_water_potability, runWaterPotabilityBenchmarks
from scripts.utils.tests_utils import testKNNConfigs
from scripts.datasets_generators.employee.datasets_employee_generator_npz import generateEmployeeDatasetsNPZ
from scripts.datasets_generators.employee.datasets_employee_generator_cb import generateEmployeeDatasetsHybridCB
from scripts.scbr.wrapper import SCBR_NativeLoader
from scripts.benchmark_runner import run_benchmark, run_benchmarks_from_file
from scripts.benchmark_visualizer import visualize_benchmarks
from scripts.sklearn_grid_search import run_sklearn_grid_search

from scripts.final_benchmarks.employee_benchmarks import runEmployeeBenchmarks

from scripts.final_benchmarks.employee_benchmarks import run_sklearn_grid_search_validation


from scripts.datasets_generators.water_potability.clean_water_potability_dataset import generate_water_potability_datasets_splits
from scripts.datasets_generators.water_potability.datasets_water_potability_generator_cb import generateWaterPotabilityDatasetsHybridCB

# Script principal de python

# Ubicamos el script en la carpeta raiz, para que las rutas funcinen correctamente
# IMPORTANTE: las rutas son relativas a la carpeta raiz : "Benchmarks/"



def generar_benchmark_config_from_files(
    benchmark_name: str,
    library_files: List[str],
    dataset_files: List[List[str]],
    default_experiment_template: Dict[str, Any] = None,
    library_keys_to_keep: List[str] = None,
    dataset_keys_to_keep: List[str] = None
) -> Dict[str, Any]:
    """
    Genera un JSON de configuración de benchmark usando rutas a archivos reales
    de librería y dataset, extrayendo solo los campos que interesan.
    
    Parameters:
    - benchmark_name: nombre del benchmark
    - library_files: lista de paths a JSONs de configuración de librerías
    - dataset_files: lista de listas de paths a JSONs de datasets, cada sublista
                     corresponde a la librería en la misma posición
    - default_experiment_template: dict con valores por defecto para todos los experimentos
    - library_keys_to_keep: lista de campos a mantener de cada librería
    - dataset_keys_to_keep: lista de campos a mantener de cada dataset

    Returns:
    - dict con objeto completo de benchmark
    """
    if default_experiment_template is None:
        default_experiment_template = {"repetitions": 1, "use_batch": True}
    if library_keys_to_keep is None:
        library_keys_to_keep = ["name","library", "version", "libraryParams"]
    if dataset_keys_to_keep is None:
        dataset_keys_to_keep = [
            "name", "pathTrain", "pathTrainTest", "pathFinalTest",
            "size_total", "size_train", "size_train_test", "size_final_test", "seed"
        ]

    benchmark = {"name": benchmark_name, "experiments": []}

    for lib_idx, lib_file in enumerate(library_files):
        # cargar librería
        with open(lib_file, "r") as f:
            lib_data = json.load(f)
        lib_conf = {k: lib_data[k] for k in library_keys_to_keep if k in lib_data}

        # datasets para esta librería
        datasets_for_lib_files = dataset_files[lib_idx]
        for dataset_file in datasets_for_lib_files:
            with open(dataset_file, "r") as f:
                dataset_data = json.load(f)
            dataset_conf = {k: dataset_data[k] for k in dataset_keys_to_keep if k in dataset_data}

            experiment = default_experiment_template.copy()
            experiment.update({
                "name": f"{lib_conf['name']}_{dataset_conf['name']}",
                "library_json": lib_conf,
                "dataset_json": dataset_conf
            })
            benchmark["experiments"].append(experiment)

    return benchmark


def generar_sklearn_kd_tree_vs_scbr_benchmark_config(use_batch=True):

    library_files = [
        "./configs/employee/libraries_data/scbr_data_01.json",
        "./configs/employee/libraries_data/sklearn_data_01.json"
    ]

    dataset_files = [
        [
            "./configs/employee/datasets_data/cb_data_config_0.json",
            "./configs/employee/datasets_data/cb_data_config_1.json",
            "./configs/employee/datasets_data/cb_data_config_2.json",
            "./configs/employee/datasets_data/cb_data_config_3.json",
            "./configs/employee/datasets_data/cb_data_config_4.json",
            "./configs/employee/datasets_data/cb_data_config_5.json",
        ],
        [
            "./configs/employee/datasets_data/npz_data_config_0.json",
            "./configs/employee/datasets_data/npz_data_config_1.json",
            "./configs/employee/datasets_data/npz_data_config_2.json",
            "./configs/employee/datasets_data/npz_data_config_3.json",
            "./configs/employee/datasets_data/npz_data_config_4.json",
            "./configs/employee/datasets_data/npz_data_config_5.json",
        ]
    ]

    benchmark_config = generar_benchmark_config_from_files(
        benchmark_name=f"sklearn_vs_scbr_5_batch_{use_batch}_all_data",
        library_files=library_files,
        dataset_files=dataset_files,
        default_experiment_template={"repetitions": 5, "use_batch": use_batch}
    )

    return benchmark_config




def run_all_benchmarks():
    
    # Cargar la librería nativa de SCBR
    SCBR_NativeLoader.load_library()

    run = False
    visualize = True
    save_charts = False
    # Ejecutar benchmarks de employee
    #generateEmployeeDatasetsNPZ()
    #generateEmployeeDatasetsHybridCB()
    runEmployeeBenchmarks(run, visualize,save_charts=save_charts)


    # Ejecutar benchmarks de water potability
    #generateWaterPotabilityDatasetsNPZ()
    #generateWaterPotabilityDatasetsHybridCB()
    runWaterPotabilityBenchmarks(run, visualize, save_charts=save_charts)

    
    # Ejecutar benchmarks de loan approval
    #generate_loan_approval_datasets_npz()
    #generateLoanApprovalDatasetsHybridCB()
    runLoanApprovalBenchmarks(run, visualize, save_charts=save_charts)

    # Ejecutar benchmarks de stellar
    #generate_stellar_datasets_npz()
    #generateStellarDatasetsHybridCB()
    runStellarBenchmarks(run, visualize, save_charts=save_charts)


def main():

    print("Inicio benchmarks")

    #SCBR_NativeLoader.load_library()
    
    run_all_benchmarks()



   

# ejecutamos solo si el script es ejecutado directamente, no si es importado como módulo
if __name__ == "__main__":
    main()

