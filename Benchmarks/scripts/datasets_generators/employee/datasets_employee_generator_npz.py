
# pandas y numpy para manejo de datos
import numpy as np
import json 


# utils para generar y limpiar el dataset 
from scripts.datasets_generators.employee.clean_employee_dataset import generate_employee_datasets_splits
from scripts.utils.data_utils import  normalizeInput_postSplit



def generateEmployeeDatasetsNPZ():

    print("Inicio generacion de datasets para el dataset de Employee")

    splits, random_state = generate_employee_datasets_splits()

    #IMPORTANTE 
    # columnas categóricas (debe coincidir con la función de limpieza)
    categoricas_entrada = ['Education','City', 'Gender', 'EverBenched']
    scaler_type = "standard"
    ordinal_categories = {
        "Education": ["Bachelors", "Masters", "PHD"]
    }

    for i, split in enumerate(splits):

        print(f"\nProcesando configuracion {i}")

        x_train, y_train, x_train_test, y_train_test, x_final_test, y_final_test = split

        # -------------------------
        # Normalización
        # -------------------------
        x_train, x_train_test, x_final_test = normalizeInput_postSplit(
            x_train,
            x_train_test,
            x_final_test,
            cat_cols=categoricas_entrada,
            scaler_type=scaler_type,
            ordinal_categories=None #no usamos la codificacion ordinal ya que apenas hay diferencia en los resultados
        )

        print("Tipos del dataframe train despues de la normalizacion:")
        print(x_train.dtypes)

        print("Tipos del dataframe train_test despues de la normalizacion:")
        print(x_train_test.dtypes)

        print("Tipos del dataframe final_test despues de la normalizacion:")
        print(x_final_test.dtypes)

        # -------------------------
        # Convertir a numpy
        # -------------------------
        x_train = x_train.values
        x_train_test = x_train_test.values
        x_final_test = x_final_test.values

        y_train = y_train.values
        y_train_test = y_train_test.values
        y_final_test = y_final_test.values


        
        # -------------------------
        # Guardar datasets individualmente
        # -------------------------
        datasets = {
            "train": (x_train, y_train),
            "train_test": (x_train_test, y_train_test),
            "final_test": (x_final_test, y_final_test)
        }

        # Rutas y guardado de los archivos .npz
        dataset_paths = {}
        for ds_name, (X, Y) in datasets.items():
            file_path = f"./datasets/processed/employee/{ds_name}_config_{i}.npz"
            np.savez(file_path, X=X, Y=Y)
            print(f"{ds_name} dataset guardado en: {file_path}")
            dataset_paths[ds_name] = file_path

        # -------------------------
        # Guardar JSON con info de la configuración
        # -------------------------
        info_dict = {
            "name": f"float_normalized_config_{i}",
            "pathTrain": dataset_paths["train"],
            "pathTrainTest": dataset_paths["train_test"],
            "pathFinalTest": dataset_paths["final_test"],
            "size_total": x_train.shape[0] + x_train_test.shape[0] + x_final_test.shape[0],
            "size_train": x_train.shape[0],
            "size_train_test": x_train_test.shape[0],
            "size_final_test": x_final_test.shape[0],
            "seed": random_state
        }

        json_path = f"./configs/employee/datasets_data/npz_data_config_{i}.json"
        with open(json_path, "w") as f:
            json.dump(info_dict, f, indent=4)
        print(f"Información de la configuración guardada en: {json_path}")