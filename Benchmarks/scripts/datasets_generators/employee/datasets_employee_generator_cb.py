
import os
import numpy as np
import json

import pandas as pd

import flatbuffers

# utils para generar y limpiar el dataset 
from scripts.datasets_generators.employee.clean_employee_dataset import generate_employee_datasets_splits
from scripts.datasets_generators.employee.flatbuffers.Employee_key import Employee_key  
from scripts.datasets_generators.employee.flatbuffers.Employee_value import Employee_value 

from scripts.datasets_generators.employee.flatbuffers.Employee_key import (
    Employee_keyStart,
    Employee_keyAddEducation,
    Employee_keyAddJoiningYear,
    Employee_keyAddCity,
    Employee_keyAddPaymentTier,
    Employee_keyAddAge,
    Employee_keyAddGender,
    Employee_keyAddEverBenched,
    Employee_keyAddExperienceInCurrentDomain,
    Employee_keyAddLeaveOrNot,
    Employee_keyEnd
)

from scripts.datasets_generators.employee.flatbuffers.Employee_value import (
    Employee_valueStart,
    Employee_valueAddLeaveOrNot,
    Employee_valueEnd
)

from scripts.scbr.wrapper import SCBR_CaseBaseWrapper

def build_employee_key(
    education: int,
    joining_year: int,
    city: int,
    payment_tier: int,
    age: int,
    gender: bool,
    ever_benched: bool,
    experience_in_current_domain: int,
    leave_or_not: bool
    
) -> bytes:

    builder = flatbuffers.Builder(32)

    Employee_keyStart(builder)

    Employee_keyAddEducation(builder, education)
    Employee_keyAddJoiningYear(builder, joining_year)
    Employee_keyAddCity(builder, city)
    Employee_keyAddPaymentTier(builder, payment_tier)
    Employee_keyAddAge(builder, age)
    Employee_keyAddGender(builder, gender)
    Employee_keyAddEverBenched(builder, ever_benched)
    Employee_keyAddExperienceInCurrentDomain(builder, experience_in_current_domain)
    Employee_keyAddLeaveOrNot(builder,leave_or_not)  # Este campo se agrega al final, aunque no se use en el key, para evitar repeticiones

    key = Employee_keyEnd(builder)
    builder.Finish(key)

    return memoryview(builder.Bytes)[builder.Head():]

def build_employee_value(leave_or_not: bool) -> bytes:

    builder = flatbuffers.Builder(8)

    Employee_valueStart(builder)

    Employee_valueAddLeaveOrNot(builder, leave_or_not)

    value = Employee_valueEnd(builder)
    builder.Finish(value)

    return memoryview(builder.Bytes)[builder.Head():]




def encode_employee_key_from_row_df(x_row,y_val) -> memoryview:
    """
    Convierte una fila de DataFrame x_row en Employee_key FlatBuffer usando build_employee_key.
    Se accede a las columnas por nombre y se aplican codificaciones/normalizaciones.
    """

    # Diccionarios de codificación manual
    education_map = {
        'Bachelors': 0,
        'Masters': 1,
        'PHD': 2
    }

    city_map = {
        'Bangalore': 0,
        'New Delhi': 1,
        'Pune': 2
    }

    gender_map = {
        'Male': 0,
        'Female': 1
    }

    ever_benched_map = {
        'No': 0,
        'Yes': 1
    }

    education = education_map[x_row['Education']]
    joining_year = int(x_row['JoiningYear']) - 2012
    city = city_map[x_row['City']]
    payment_tier = int(x_row['PaymentTier']) - 1
    age = int(x_row['Age']) - 22
    gender = bool(gender_map[x_row['Gender']])
    ever_benched = bool(ever_benched_map[x_row['EverBenched']])
    experience = int(x_row['ExperienceInCurrentDomain'])
    leave_or_not = bool(y_val)

    return build_employee_key(
        education,
        joining_year,
        city,
        payment_tier,
        age,
        gender,
        ever_benched,
        experience,
        leave_or_not
    )


def encode_employee_value_from_val(y_val) -> memoryview:
    """
    Convierte un valor bool y_val en Employee_value FlatBuffer usando build_employee_value.
    """
    return build_employee_value(bool(y_val))



def generate_caseBase_from_xy(
    file_path : str,
    x_iter, 
    y_iter,
    reorder_config_path: str = "./configs/employee/scbr/reorder_02.cfg"
) -> SCBR_CaseBaseWrapper:
     
    caseBase = SCBR_CaseBaseWrapper()

    caseBase.initialize(
        serialization_format=0,  # Sin compresión
        compression_config_path="./configs/employee/scbr/compression.cfg",
        reorder_config_path=reorder_config_path,
        order_data_schema_path="./resources/employee/employee_key.bfbs",
        unorder_data_schema_path="./resources/employee/employee_value.bfbs"
    )

    for x_row, y_val in zip(x_iter, y_iter):

        keyBuffer = encode_employee_key_from_row_df(x_row, y_val)
        valueBuffer = encode_employee_value_from_val(y_val)

        caseBase.insert_case(keyBuffer, valueBuffer)

    saved = caseBase.save_to_file(file_path)

    if saved:
        print(f"CaseBase guardada exitosamente en: {file_path}")
    else:
        print(f"Error al guardar CaseBase en: {file_path}")
    
    caseBase.close()


def generateEmployeeDatasetsHybridCB(
    reorder_config_path: str = "./configs/employee/scbr/reorder_02.cfg"
):
    """
    Genera datasets híbridos para Employee:
    - Train: CaseBase .cb
    - Tests: .npz ya codificados (mismos ajustes que encode_employee_key_from_row_df)
    - JSON de control con paths y tamaños
    """

    print("Inicio generación de datasets híbridos para Employee")

    # 1. Generar splits
    splits, random_state = generate_employee_datasets_splits()

    # Columnas categóricas (solo para referencia)
    categoricas_entrada = ['Education','City', 'Gender', 'EverBenched']

    # Directorios de salida
    cb_dir = "./datasets/processed/employee/"
    npz_dir = "./datasets/processed/employee/"
    json_dir = "./configs/employee/datasets_data/"
    
    os.makedirs(cb_dir, exist_ok=True)
    os.makedirs(npz_dir, exist_ok=True)
    os.makedirs(json_dir, exist_ok=True)

    for i, split in enumerate(splits):
        print(f"\nProcesando configuración {i}")

        x_train, y_train, x_train_test, y_train_test, x_final_test, y_final_test = split

        # -------------------------
        # Guardar train como CaseBase .cb
        # -------------------------
        train_cb_file = f"{cb_dir}cb_train_config_{i}.cb"
        generate_caseBase_from_xy(
            file_path=train_cb_file,
            x_iter=x_train.to_dict('records'),
            y_iter=y_train.tolist(),
            reorder_config_path=reorder_config_path
        )
        print(f"Train casebase guardada en: {train_cb_file}")

        # -------------------------
        # Transformar test siguiendo la misma lógica que encode_employee_key_from_row_df
        # -------------------------
        def encode_df_to_array(df, y_series):
            """
            Aplica las transformaciones de encode_employee_key_from_row_df
            y devuelve un DataFrame listo para guardarse en .npz
            """
            data_array = []
            for idx, row in df.iterrows():
                # Diccionarios de codificación manual
                education_map = {'Bachelors': 0, 'Masters': 1, 'PHD': 2}
                city_map = {'Bangalore': 0, 'New Delhi': 1, 'Pune': 2}
                gender_map = {'Male': 0, 'Female': 1}
                ever_benched_map = {'No': 0, 'Yes': 1}

                # Aplicar codificación y transformaciones
                encoded_row = {
                    "Education": education_map[row['Education']],
                    "JoiningYear": int(row['JoiningYear']) - 2012,
                    "City": city_map[row['City']],
                    "PaymentTier": int(row['PaymentTier']) - 1,
                    "Age": int(row['Age']) - 22,
                    "Gender": bool(gender_map[row['Gender']]),
                    "EverBenched": bool(ever_benched_map[row['EverBenched']]),
                    "ExperienceInCurrentDomain": int(row['ExperienceInCurrentDomain'])
                }
                data_array.append(encoded_row)
            df_encoded = pd.DataFrame(data_array)
            y_array = y_series.apply(lambda v: bool(v)).to_numpy()
            return df_encoded, y_array

        # Codificar train_test y final_test
        x_train_test_encoded, y_train_test_encoded = encode_df_to_array(x_train_test, y_train_test)
        x_final_test_encoded, y_final_test_encoded = encode_df_to_array(x_final_test, y_final_test)

        # -------------------------
        # Guardar los test en .npz
        # -------------------------
        train_test_npz_path = os.path.join(npz_dir, f"cb_train_test_config_{i}.npz")
        
        np.savez(
            train_test_npz_path,
            X=x_train_test_encoded.values,
            Y=y_train_test_encoded,
            columns=x_train_test_encoded.columns
        )

        print(f"Train_test dataset guardado en: {train_test_npz_path}")

        final_test_npz_path = os.path.join(npz_dir, f"cb_final_test_config_{i}.npz")

        np.savez(
            final_test_npz_path,
            X=x_final_test_encoded.values,
            Y=y_final_test_encoded,
            columns=x_final_test_encoded.columns
        )

        print(f"Final_test dataset guardado en: {final_test_npz_path}")

        # -------------------------
        # Guardar JSON de control
        # -------------------------
        info_dict = {
            "name": f"employee_hybrid_config_{i}",
            "reorder_config_path": reorder_config_path,
            "pathTrain": train_cb_file,
            "pathTrainTest": train_test_npz_path,
            "pathFinalTest": final_test_npz_path,
            "size_total": x_train.shape[0] + x_train_test.shape[0] + x_final_test.shape[0],
            "size_train": x_train.shape[0],
            "size_train_test": x_train_test.shape[0],
            "size_final_test": x_final_test.shape[0],
            "seed": random_state
        }

        json_path = os.path.join(json_dir, f"cb_data_config_{i}.json")
        with open(json_path, "w") as f:
            json.dump(info_dict, f, indent=4)
        print(f"JSON de control guardado en: {json_path}")
   
