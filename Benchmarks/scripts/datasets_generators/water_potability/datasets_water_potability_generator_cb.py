import json
import os
from typing import Dict, Iterable, Mapping, Optional, Tuple

import flatbuffers
import numpy as np
import pandas as pd

from scripts.datasets_generators.water_potability.clean_water_potability_dataset import (
    generate_water_potability_datasets_splits,
)
from scripts.datasets_generators.water_potability.flatbuffers.Water_potability_key import (
    Water_potability_keyAddChloramines,
    Water_potability_keyAddConductivity,
    Water_potability_keyAddHardness,
    Water_potability_keyAddOrganicCarbon,
    Water_potability_keyAddPh,
    Water_potability_keyAddSolids,
    Water_potability_keyAddSulfate,
    Water_potability_keyAddTrihalomethanes,
    Water_potability_keyAddTurbidity,
    Water_potability_keyEnd,
    Water_potability_keyStart,
)
from scripts.datasets_generators.water_potability.flatbuffers.Water_potability_value import (
    Water_potability_valueAddPotability,
    Water_potability_valueEnd,
    Water_potability_valueStart,
)
from scripts.scbr.wrapper import SCBR_CaseBaseWrapper
from scripts.utils.scbr_utils import (
    analyze_input_label_conflicts,
    FloatIntQuantizationSpec,
    build_float_int_specs,
    print_input_label_conflict_debug,
    print_quantization_debug,
    quantize_dataframe_to_int,
    quantize_row_to_int_dict,
    specs_to_serializable,
)


WATER_FEATURE_COLUMNS = [
    "ph",
    "Hardness",
    "Solids",
    "Chloramines",
    "Sulfate",
    "Conductivity",
    "Organic_carbon",
    "Trihalomethanes",
    "Turbidity",
]

# Steps manuales sugeridos para water_potability usando rango completo del dataset.
# Con estos valores, el flujo no depende de target_bits por defecto.
WATER_DEFAULT_MANUAL_STEPS: Dict[str, float] = {
    "ph": 0.002,
    "Hardness": 0.1,
    "Solids": 10.0,
    "Chloramines": 0.002,
    "Sulfate": 0.1,
    "Conductivity": 0.1,
    "Organic_carbon": 0.005,
    "Trihalomethanes": 0.02,
    "Turbidity": 0.001,
}


def build_water_potability_key(
    ph: int,
    hardness: int,
    solids: int,
    chloramines: int,
    sulfate: int,
    conductivity: int,
    organic_carbon: int,
    trihalomethanes: int,
    turbidity: int,
) -> bytes:
    """
    Construye el FlatBuffer key de water_potability usando atributos enteros.

    Los valores recibidos ya deben venir cuantizados (float -> int).
    """

    builder = flatbuffers.Builder(32)

    Water_potability_keyStart(builder)
    Water_potability_keyAddPh(builder, ph)
    Water_potability_keyAddHardness(builder, hardness)
    Water_potability_keyAddSolids(builder, solids)
    Water_potability_keyAddChloramines(builder, chloramines)
    Water_potability_keyAddSulfate(builder, sulfate)
    Water_potability_keyAddConductivity(builder, conductivity)
    Water_potability_keyAddOrganicCarbon(builder, organic_carbon)
    Water_potability_keyAddTrihalomethanes(builder, trihalomethanes)
    Water_potability_keyAddTurbidity(builder, turbidity)
    key = Water_potability_keyEnd(builder)
    builder.Finish(key)

    return memoryview(builder.Bytes)[builder.Head():]


def build_water_potability_value(potability: bool) -> bytes:
    """
    Construye el FlatBuffer value con la etiqueta booleana de potabilidad.
    """

    builder = flatbuffers.Builder(8)

    Water_potability_valueStart(builder)
    Water_potability_valueAddPotability(builder, potability)

    value = Water_potability_valueEnd(builder)
    builder.Finish(value)

    return memoryview(builder.Bytes)[builder.Head():]


def encode_water_potability_key_from_row_df(
    x_row: Mapping[str, object],
    quant_specs: Mapping[str, FloatIntQuantizationSpec],
) -> memoryview:
    """
    Toma una fila original de DataFrame y la convierte a key FlatBuffer.

    Paso interno:
    1. Cuantiza cada atributo float a entero con quant_specs.
    2. Inserta esos enteros en la key FlatBuffer.
    """

    encoded = quantize_row_to_int_dict(x_row, quant_specs, WATER_FEATURE_COLUMNS)
    return build_water_potability_key(
        ph=encoded["ph"],
        hardness=encoded["Hardness"],
        solids=encoded["Solids"],
        chloramines=encoded["Chloramines"],
        sulfate=encoded["Sulfate"],
        conductivity=encoded["Conductivity"],
        organic_carbon=encoded["Organic_carbon"],
        trihalomethanes=encoded["Trihalomethanes"],
        turbidity=encoded["Turbidity"],
    )


def encode_water_potability_value_from_val(y_val: object) -> memoryview:
    """Convierte una etiqueta (0/1 o bool) a value FlatBuffer."""

    return build_water_potability_value(bool(y_val))


def _encode_df_to_integer_arrays(
    x_df: pd.DataFrame,
    y_series: pd.Series,
    quant_specs: Mapping[str, FloatIntQuantizationSpec],
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Cuantiza un subconjunto completo a arrays listos para NPZ.

    Returns:
    - X como np.ndarray int32 (sin floats).
    - Y como np.ndarray bool.
    """

    x_encoded_df = quantize_dataframe_to_int(
        x_df,
        specs=quant_specs,
        columns=WATER_FEATURE_COLUMNS,
    )
    y_array = y_series.astype(bool).to_numpy()
    return x_encoded_df.to_numpy(dtype=np.int32), y_array


def debug_water_quantization_plan(
    x_reference_df: pd.DataFrame,
    target_bits: Optional[int] = None,
    use_robust_range: bool = False,
    lower_quantile: float = 0.005,
    upper_quantile: float = 0.995,
    manual_steps: Dict[str, float] = None,
) -> Dict[str, FloatIntQuantizationSpec]:
    """
    Calcula e imprime el plan de cuantización (rango, step, levels y bits).

    Por defecto usa rango completo de cada columna (sin cuantiles), para mapear
    todos los valores observados en el dataset de referencia.
    """

    resolved_manual_steps = dict(manual_steps or WATER_DEFAULT_MANUAL_STEPS)

    specs = build_float_int_specs(
        x_reference_df,
        columns=WATER_FEATURE_COLUMNS,
        target_bits=target_bits,
        use_robust_range=use_robust_range,
        lower_quantile=lower_quantile,
        upper_quantile=upper_quantile,
        manual_steps=resolved_manual_steps,
        debug=True,
    )

    print("Manual steps used:")
    for col in WATER_FEATURE_COLUMNS:
        print(f"  - {col}: {resolved_manual_steps[col]}")

    print_quantization_debug(specs)
    return specs


def generate_caseBase_from_xy(
    file_path: str,
    x_iter: Iterable[Mapping[str, object]],
    y_iter: Iterable[object],
    quant_specs: Mapping[str, FloatIntQuantizationSpec],
    reorder_config_path: str = "./configs/water_potability/scbr/reorder_01.cfg",
) -> SCBR_CaseBaseWrapper:
    """
    Genera y guarda la CaseBase .cb a partir de iterables X/Y.

    Requiere quant_specs ya calculadas previamente.
    """

    case_base = SCBR_CaseBaseWrapper()

    case_base.initialize(
        serialization_format=0,
        compression_config_path="./configs/water_potability/scbr/compression.cfg",
        reorder_config_path=reorder_config_path,
        order_data_schema_path="./resources/water_potability/water_potability_key.bfbs",
        unorder_data_schema_path="./resources/water_potability/water_potability_value.bfbs",
    )

    for x_row, y_val in zip(x_iter, y_iter):
        key_buffer = encode_water_potability_key_from_row_df(x_row, quant_specs)
        value_buffer = encode_water_potability_value_from_val(y_val)
        case_base.insert_case(key_buffer, value_buffer)

    saved = case_base.save_to_file(file_path)
    if saved:
        print(f"CaseBase saved: {file_path}")
    else:
        print(f"Error saving CaseBase: {file_path}")

    case_base.close()
    return case_base


def generateWaterPotabilityDatasetsHybridCB(
    reorder_config_path: str = "./configs/water_potability/scbr/reorder_01.cfg",
    target_bits: Optional[int] = None,
    use_robust_range: bool = False,
    lower_quantile: float = 0.005,
    upper_quantile: float = 0.995,
    manual_steps: Dict[str, float] = None,
    show_debug_ranges: bool = True,
) -> None:
    """
     Genera datasets híbridos de water_potability para SCBR.

     Flujo completo por configuración:
     1. Obtiene split (train, train_test, final_test).
     2. FASE A - Calcula plan de cuantización por columna:
         - rango encode (completo por defecto),
         - step,
         - levels,
         - bits necesarios.
     3. FASE B - Traduce atributos:
         - train -> .cb (inserción caso a caso en enteros),
         - test -> .npz (arrays int32 ya cuantizados).
     4. Guarda JSON de control con paths, tamaños y detalles de codificación.

     Nota sobre bits:
     Se calculan en la FASE A dentro de build_float_int_specs, y se guardan en
     info_dict['encoding']['quantization_specs'][col]['bits'].

         Parámetros clave:
         - target_bits: guía para step automático, opcional.
             Si manual_steps cubre todas las columnas, target_bits puede ser None.
     - use_robust_range=False por defecto para mapear todo el rango observado.
     - manual_steps: permite forzar step por columna.
    """

    print("Start generating water_potability hybrid datasets")

    splits, random_state = generate_water_potability_datasets_splits()

    cb_dir = "./datasets/processed/water_potability/"
    npz_dir = "./datasets/processed/water_potability/"
    json_dir = "./configs/water_potability/datasets_data/"

    os.makedirs(cb_dir, exist_ok=True)
    os.makedirs(npz_dir, exist_ok=True)
    os.makedirs(json_dir, exist_ok=True)

    resolved_manual_steps = dict(manual_steps or WATER_DEFAULT_MANUAL_STEPS)

    print("Manual steps selected for this run:")
    for col in WATER_FEATURE_COLUMNS:
        print(f"  - {col}: {resolved_manual_steps[col]}")

    for i, split in enumerate(splits):
        print(f"\nProcessing config {i}")

        x_train, y_train, x_train_test, y_train_test, x_final_test, y_final_test = split

        # FASE A: calcular cuantización y bits necesarios por atributo.
        x_reference = pd.concat([x_train, x_train_test, x_final_test], axis=0).reset_index(drop=True)
        quant_specs = build_float_int_specs(
            x_reference,
            columns=WATER_FEATURE_COLUMNS,
            target_bits=target_bits,
            use_robust_range=use_robust_range,
            lower_quantile=lower_quantile,
            upper_quantile=upper_quantile,
            manual_steps=resolved_manual_steps,
            debug=show_debug_ranges,
        )

        if show_debug_ranges:
            print_quantization_debug(quant_specs)

        # FASE A.2: cuantizar train también para analizar duplicados/conflictos.
        x_train_encoded_df = quantize_dataframe_to_int(
            x_train,
            specs=quant_specs,
            columns=WATER_FEATURE_COLUMNS,
        )
        y_train_encoded = y_train.astype(bool).to_numpy()

        # FASE B.1: train a CaseBase .cb (entero por atributo).
        train_cb_file = os.path.join(cb_dir, f"cb_train_config_{i}.cb")
        generate_caseBase_from_xy(
            file_path=train_cb_file,
            x_iter=x_train.to_dict("records"),
            y_iter=y_train.tolist(),
            quant_specs=quant_specs,
            reorder_config_path=reorder_config_path,
        )

        # FASE B.2: test a NPZ (X en int32 listos para consumo).
        x_train_test_encoded, y_train_test_encoded = _encode_df_to_integer_arrays(
            x_train_test,
            y_train_test,
            quant_specs,
        )
        x_final_test_encoded, y_final_test_encoded = _encode_df_to_integer_arrays(
            x_final_test,
            y_final_test,
            quant_specs,
        )

        # FASE B.3: análisis de colisiones semánticas tras cuantización a enteros.
        x_train_test_encoded_df = pd.DataFrame(x_train_test_encoded, columns=WATER_FEATURE_COLUMNS)
        x_final_test_encoded_df = pd.DataFrame(x_final_test_encoded, columns=WATER_FEATURE_COLUMNS)

        train_conflicts = analyze_input_label_conflicts(x_train_encoded_df, y_train_encoded)
        train_test_conflicts = analyze_input_label_conflicts(x_train_test_encoded_df, y_train_test_encoded)
        final_test_conflicts = analyze_input_label_conflicts(x_final_test_encoded_df, y_final_test_encoded)

        x_all_encoded = pd.concat(
            [x_train_encoded_df, x_train_test_encoded_df, x_final_test_encoded_df],
            axis=0,
            ignore_index=True,
        )
        y_all_encoded = np.concatenate([y_train_encoded, y_train_test_encoded, y_final_test_encoded])
        all_conflicts = analyze_input_label_conflicts(x_all_encoded, y_all_encoded)

        print_input_label_conflict_debug("train", train_conflicts)
        print_input_label_conflict_debug("train_test", train_test_conflicts)
        print_input_label_conflict_debug("final_test", final_test_conflicts)
        print_input_label_conflict_debug("all_splits_combined", all_conflicts)

        train_test_npz_path = os.path.join(npz_dir, f"cb_train_test_config_{i}.npz")
        np.savez(
            train_test_npz_path,
            X=x_train_test_encoded,
            Y=y_train_test_encoded,
            columns=np.array(WATER_FEATURE_COLUMNS),
        )
        print(f"Train_test NPZ saved: {train_test_npz_path}")

        final_test_npz_path = os.path.join(npz_dir, f"cb_final_test_config_{i}.npz")
        np.savez(
            final_test_npz_path,
            X=x_final_test_encoded,
            Y=y_final_test_encoded,
            columns=np.array(WATER_FEATURE_COLUMNS),
        )
        print(f"Final_test NPZ saved: {final_test_npz_path}")

        info_dict = {
            "name": f"water_potability_hybrid_config_{i}",
            "reorder_config_path": reorder_config_path,
            "pathTrain": train_cb_file,
            "pathTrainTest": train_test_npz_path,
            "pathFinalTest": final_test_npz_path,
            "size_total": x_train.shape[0] + x_train_test.shape[0] + x_final_test.shape[0],
            "size_train": x_train.shape[0],
            "size_train_test": x_train_test.shape[0],
            "size_final_test": x_final_test.shape[0],
            "seed": random_state,
            "encoding": {
                "type": "float_to_int_quantization",
                "target_bits": target_bits,
                "use_robust_range": use_robust_range,
                "lower_quantile": lower_quantile,
                "upper_quantile": upper_quantile,
                "columns": WATER_FEATURE_COLUMNS,
                "quantization_specs": specs_to_serializable(quant_specs),
                "input_conflict_analysis": {
                    "train": train_conflicts,
                    "train_test": train_test_conflicts,
                    "final_test": final_test_conflicts,
                    "all_splits_combined": all_conflicts,
                },
            },
        }

        json_path = os.path.join(json_dir, f"cb_data_config_{i}.json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(info_dict, f, indent=4)

        print(f"Control JSON saved: {json_path}")
