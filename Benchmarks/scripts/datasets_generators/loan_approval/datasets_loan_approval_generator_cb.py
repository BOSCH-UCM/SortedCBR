import json
import os
from typing import Dict, Iterable, Mapping, Optional, Tuple

import flatbuffers
import numpy as np
import pandas as pd

from scripts.datasets_generators.loan_approval.clean_loan_approval_dataset import (
    generate_loan_approval_datasets_splits,
)
from scripts.datasets_generators.loan_approval.flatbuffers.Loan_approval_key import (
    Loan_approval_keyAddBankAssetValue,
    Loan_approval_keyAddCibilScore,
    Loan_approval_keyAddCommercialAssetsValue,
    Loan_approval_keyAddEducation,
    Loan_approval_keyAddIncomeAnnum,
    Loan_approval_keyAddLoanAmount,
    Loan_approval_keyAddLoanTerm,
    Loan_approval_keyAddLuxuryAssetsValue,
    Loan_approval_keyAddNoOfDependents,
    Loan_approval_keyAddResidentialAssetsValue,
    Loan_approval_keyAddSelfEmployed,
    Loan_approval_keyEnd,
    Loan_approval_keyStart,
)
from scripts.datasets_generators.loan_approval.flatbuffers.Loan_approval_value import (
    Loan_approval_valueAddLeaveOrNot,
    Loan_approval_valueAddLoanStatus,
    Loan_approval_valueEnd,
    Loan_approval_valueStart,
)
from scripts.scbr.wrapper import SCBR_CaseBaseWrapper
from scripts.utils.scbr_utils import (
    FloatIntQuantizationSpec,
    analyze_input_label_conflicts,
    build_float_int_specs,
    print_input_label_conflict_debug,
    print_quantization_debug,
    quantize_dataframe_to_int,
    quantize_row_to_int_dict,
    specs_to_serializable,
)


LOAN_CATEGORICAL_COLUMNS = [
    "education",
    "self_employed",
]

LOAN_NUMERIC_COLUMNS = [
    "no_of_dependents",
    "income_annum",
    "loan_amount",
    "loan_term",
    "cibil_score",
    "residential_assets_value",
    "commercial_assets_value",
    "luxury_assets_value",
    "bank_asset_value",
]

# Orden exacto que espera el flatbuffer Loan_approval_key.
LOAN_FEATURE_COLUMNS = [
    "no_of_dependents",
    "education",
    "self_employed",
    "income_annum",
    "loan_amount",
    "loan_term",
    "cibil_score",
    "residential_assets_value",
    "commercial_assets_value",
    "luxury_assets_value",
    "bank_asset_value",
]

# Steps manuales derivados del CSV para conservar valores observados
# (se usa el mayor step que mantiene representacion exacta por columna).
LOAN_DEFAULT_MANUAL_STEPS: Dict[str, float] = {
    "no_of_dependents": 1.0,
    "income_annum": 100000.0,
    "loan_amount": 100000.0,
    "loan_term": 2.0,
    "cibil_score": 1.0,
    "residential_assets_value": 100000.0,
    "commercial_assets_value": 100000.0,
    "luxury_assets_value": 100000.0,
    "bank_asset_value": 100000.0,
}

LOAN_CATEGORICAL_MAPS: Dict[str, Dict[str, int]] = {
    "education": {
        "Not Graduate": 0,
        "Graduate": 1,
    },
    "self_employed": {
        "No": 0,
        "Yes": 1,
    },
}

# FUTURE ONLY (no usado actualmente):
# Si en algun momento se quiere derivar steps automaticamente desde datos
# observados, se puede usar:
# from scripts.utils.scbr_utils import build_lossless_manual_steps_from_dataframe
# auto_steps = build_lossless_manual_steps_from_dataframe(x_reference_df, LOAN_NUMERIC_COLUMNS)
# Por ahora mantenemos pasos manuales fijos para trazabilidad experimental.


def _normalize_category_value(value: object) -> str:
    return str(value).strip()


def _encode_binary_categorical(column: str, raw_value: object) -> int:
    normalized = _normalize_category_value(raw_value)
    mapping = LOAN_CATEGORICAL_MAPS[column]
    if normalized not in mapping:
        raise KeyError(
            f"Unknown category '{normalized}' for column '{column}'. "
            f"Expected one of {list(mapping.keys())}."
        )
    return mapping[normalized]


def build_loan_approval_key(
    no_of_dependents: int,
    education: int,
    self_employed: int,
    income_annum: int,
    loan_amount: int,
    loan_term: int,
    cibil_score: int,
    residential_assets_value: int,
    commercial_assets_value: int,
    luxury_assets_value: int,
    bank_asset_value: int,
) -> bytes:
    """
    Construye el FlatBuffer key de loan_approval usando atributos enteros.

    - Categóricas binarias codificadas a 0/1.
    - Numéricas cuantizadas (float/int original -> int discreto).
    """

    builder = flatbuffers.Builder(64)

    Loan_approval_keyStart(builder)
    Loan_approval_keyAddNoOfDependents(builder, no_of_dependents)
    Loan_approval_keyAddEducation(builder, education)
    Loan_approval_keyAddSelfEmployed(builder, self_employed)
    Loan_approval_keyAddIncomeAnnum(builder, income_annum)
    Loan_approval_keyAddLoanAmount(builder, loan_amount)
    Loan_approval_keyAddLoanTerm(builder, loan_term)
    Loan_approval_keyAddCibilScore(builder, cibil_score)
    Loan_approval_keyAddResidentialAssetsValue(builder, residential_assets_value)
    Loan_approval_keyAddCommercialAssetsValue(builder, commercial_assets_value)
    Loan_approval_keyAddLuxuryAssetsValue(builder, luxury_assets_value)
    Loan_approval_keyAddBankAssetValue(builder, bank_asset_value)

    key = Loan_approval_keyEnd(builder)
    builder.Finish(key)

    return memoryview(builder.Bytes)[builder.Head():]


def build_loan_approval_value(loan_status: bool) -> bytes:
    """
    Construye el FlatBuffer value con etiqueta booleana loan_status.

    Nota:
    El esquema actual contiene leave_or_not heredado. Para mantener el valor
    coherente, se replica loan_status en ambos campos bool.
    """

    builder = flatbuffers.Builder(8)

    Loan_approval_valueStart(builder)
    Loan_approval_valueAddLeaveOrNot(builder, loan_status)
    Loan_approval_valueAddLoanStatus(builder, loan_status)

    value = Loan_approval_valueEnd(builder)
    builder.Finish(value)

    return memoryview(builder.Bytes)[builder.Head():]


def encode_loan_approval_key_from_row_df(
    x_row: Mapping[str, object],
    quant_specs: Mapping[str, FloatIntQuantizationSpec],
) -> memoryview:
    """
    Convierte una fila original a key FlatBuffer de loan_approval.

    1. Categóricas binarias -> 0/1.
    2. Numéricas -> enteros discretos con quant_specs.
    """

    encoded_numeric = quantize_row_to_int_dict(x_row, quant_specs, LOAN_NUMERIC_COLUMNS)

    education = _encode_binary_categorical("education", x_row["education"])
    self_employed = _encode_binary_categorical("self_employed", x_row["self_employed"])

    return build_loan_approval_key(
        no_of_dependents=encoded_numeric["no_of_dependents"],
        education=education,
        self_employed=self_employed,
        income_annum=encoded_numeric["income_annum"],
        loan_amount=encoded_numeric["loan_amount"],
        loan_term=encoded_numeric["loan_term"],
        cibil_score=encoded_numeric["cibil_score"],
        residential_assets_value=encoded_numeric["residential_assets_value"],
        commercial_assets_value=encoded_numeric["commercial_assets_value"],
        luxury_assets_value=encoded_numeric["luxury_assets_value"],
        bank_asset_value=encoded_numeric["bank_asset_value"],
    )


def encode_loan_approval_value_from_val(y_val: object) -> memoryview:
    """Convierte una etiqueta (0/1 o bool) al value FlatBuffer."""

    return build_loan_approval_value(bool(y_val))


def _encode_df_to_integer_arrays(
    x_df: pd.DataFrame,
    y_series: pd.Series,
    quant_specs: Mapping[str, FloatIntQuantizationSpec],
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Codifica un subconjunto completo para NPZ en int32/bool.

    - Numéricas: cuantización por step.
    - Categóricas binarias: 0/1 explícito.
    """

    x_numeric_encoded_df = quantize_dataframe_to_int(
        x_df,
        specs=quant_specs,
        columns=LOAN_NUMERIC_COLUMNS,
    )

    x_categorical_encoded_df = pd.DataFrame(
        {
            "education": x_df["education"].map(
                lambda v: _encode_binary_categorical("education", v)
            ),
            "self_employed": x_df["self_employed"].map(
                lambda v: _encode_binary_categorical("self_employed", v)
            ),
        },
        index=x_df.index,
    )

    x_encoded_df = pd.concat(
        [
            x_numeric_encoded_df[["no_of_dependents"]],
            x_categorical_encoded_df,
            x_numeric_encoded_df[
                [
                    "income_annum",
                    "loan_amount",
                    "loan_term",
                    "cibil_score",
                    "residential_assets_value",
                    "commercial_assets_value",
                    "luxury_assets_value",
                    "bank_asset_value",
                ]
            ],
        ],
        axis=1,
    )

    x_encoded_df = x_encoded_df[LOAN_FEATURE_COLUMNS]
    y_array = y_series.astype(bool).to_numpy()

    return x_encoded_df.to_numpy(dtype=np.int32), y_array


def debug_loan_approval_quantization_plan(
    x_reference_df: pd.DataFrame,
    target_bits: Optional[int] = None,
    use_robust_range: bool = False,
    lower_quantile: float = 0.005,
    upper_quantile: float = 0.995,
    manual_steps: Dict[str, float] = None,
) -> Dict[str, FloatIntQuantizationSpec]:
    """
    Calcula e imprime el plan de cuantización para variables numéricas.

    También imprime la codificación de variables categóricas binarias (1 bit).
    """

    resolved_manual_steps = dict(manual_steps or LOAN_DEFAULT_MANUAL_STEPS)

    specs = build_float_int_specs(
        x_reference_df,
        columns=LOAN_NUMERIC_COLUMNS,
        target_bits=target_bits,
        use_robust_range=use_robust_range,
        lower_quantile=lower_quantile,
        upper_quantile=upper_quantile,
        manual_steps=resolved_manual_steps,
        debug=True,
    )

    print("Manual steps used (numeric):")
    for col in LOAN_NUMERIC_COLUMNS:
        print(f"  - {col}: {resolved_manual_steps[col]}")

    print("Categorical binary encoding (fixed 1 bit):")
    for col in LOAN_CATEGORICAL_COLUMNS:
        print(f"  - {col}: {LOAN_CATEGORICAL_MAPS[col]} (bits=1)")

    print_quantization_debug(specs)
    return specs


def generate_caseBase_from_xy(
    file_path: str,
    x_iter: Iterable[Mapping[str, object]],
    y_iter: Iterable[object],
    quant_specs: Mapping[str, FloatIntQuantizationSpec],
    reorder_config_path: str = "./configs/loan_approval/scbr/reorder_01.cfg",
    compression_config_path: str = "./configs/loan_approval/scbr/compression.cfg",
) -> SCBR_CaseBaseWrapper:
    """
    Genera y guarda la CaseBase .cb para loan_approval.

    Requiere quant_specs ya calculadas para columnas numéricas.
    """

    case_base = SCBR_CaseBaseWrapper()

    case_base.initialize(
        serialization_format=0,
        compression_config_path=compression_config_path,
        reorder_config_path=reorder_config_path,
        order_data_schema_path="./resources/loan_approval/loan_approval_key.bfbs",
        unorder_data_schema_path="./resources/loan_approval/loan_approval_value.bfbs",
    )

    for x_row, y_val in zip(x_iter, y_iter):
        key_buffer = encode_loan_approval_key_from_row_df(x_row, quant_specs)
        value_buffer = encode_loan_approval_value_from_val(y_val)
        case_base.insert_case(key_buffer, value_buffer)

    saved = case_base.save_to_file(file_path)
    if saved:
        print(f"CaseBase saved: {file_path}")
    else:
        print(f"Error saving CaseBase: {file_path}")

    case_base.close()
    return case_base


def generateLoanApprovalDatasetsHybridCB(
    reorder_config_path: str = "./configs/loan_approval/scbr/reorder_01.cfg",
    compression_config_path: str = "./configs/loan_approval/scbr/compression.cfg",
    target_bits: Optional[int] = None,
    use_robust_range: bool = False,
    lower_quantile: float = 0.005,
    upper_quantile: float = 0.995,
    manual_steps: Dict[str, float] = None,
    show_debug_ranges: bool = True,
) -> None:
    """
    Genera datasets híbridos de loan_approval para SCBR.

    Flujo por configuración:
    1. Obtiene split (train, train_test, final_test).
    2. Calcula plan de cuantización para numéricas y bits por atributo.
    3. Codifica categóricas binarias a 1 bit (0/1).
    4. train -> .cb y tests -> .npz (arrays int32).
    5. Guarda JSON de control con specs, bits y análisis de conflictos.
    """

    print("Start generating loan_approval hybrid datasets")

    splits, random_state = generate_loan_approval_datasets_splits()

    cb_dir = "./datasets/processed/loan_approval/"
    npz_dir = "./datasets/processed/loan_approval/"
    json_dir = "./configs/loan_approval/datasets_data/"

    os.makedirs(cb_dir, exist_ok=True)
    os.makedirs(npz_dir, exist_ok=True)
    os.makedirs(json_dir, exist_ok=True)

    resolved_manual_steps = dict(manual_steps or LOAN_DEFAULT_MANUAL_STEPS)

    print("Manual steps selected for numeric columns:")
    for col in LOAN_NUMERIC_COLUMNS:
        print(f"  - {col}: {resolved_manual_steps[col]}")

    print("Categorical fixed encoding (1 bit each):")
    for col in LOAN_CATEGORICAL_COLUMNS:
        print(f"  - {col}: {LOAN_CATEGORICAL_MAPS[col]}")

    for i, split in enumerate(splits):
        print(f"\nProcessing config {i}")

        x_train, y_train, x_train_test, y_train_test, x_final_test, y_final_test = split

        x_reference = pd.concat([x_train, x_train_test, x_final_test], axis=0).reset_index(drop=True)
        quant_specs = build_float_int_specs(
            x_reference,
            columns=LOAN_NUMERIC_COLUMNS,
            target_bits=target_bits,
            use_robust_range=use_robust_range,
            lower_quantile=lower_quantile,
            upper_quantile=upper_quantile,
            manual_steps=resolved_manual_steps,
            debug=show_debug_ranges,
        )

        if show_debug_ranges:
            print_quantization_debug(quant_specs)

        x_train_encoded, y_train_encoded = _encode_df_to_integer_arrays(
            x_train,
            y_train,
            quant_specs,
        )

        train_cb_file = os.path.join(cb_dir, f"cb_train_config_{i}.cb")
        generate_caseBase_from_xy(
            file_path=train_cb_file,
            x_iter=x_train.to_dict("records"),
            y_iter=y_train.tolist(),
            quant_specs=quant_specs,
            reorder_config_path=reorder_config_path,
            compression_config_path=compression_config_path,
        )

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

        x_train_encoded_df = pd.DataFrame(x_train_encoded, columns=LOAN_FEATURE_COLUMNS)
        x_train_test_encoded_df = pd.DataFrame(x_train_test_encoded, columns=LOAN_FEATURE_COLUMNS)
        x_final_test_encoded_df = pd.DataFrame(x_final_test_encoded, columns=LOAN_FEATURE_COLUMNS)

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
            columns=np.array(LOAN_FEATURE_COLUMNS),
        )
        print(f"Train_test NPZ saved: {train_test_npz_path}")

        final_test_npz_path = os.path.join(npz_dir, f"cb_final_test_config_{i}.npz")
        np.savez(
            final_test_npz_path,
            X=x_final_test_encoded,
            Y=y_final_test_encoded,
            columns=np.array(LOAN_FEATURE_COLUMNS),
        )
        print(f"Final_test NPZ saved: {final_test_npz_path}")

        info_dict = {
            "name": f"loan_approval_hybrid_config_{i}",
            "reorder_config_path": reorder_config_path,
            "compression_config_path": compression_config_path,
            "pathTrain": train_cb_file,
            "pathTrainTest": train_test_npz_path,
            "pathFinalTest": final_test_npz_path,
            "size_total": x_train.shape[0] + x_train_test.shape[0] + x_final_test.shape[0],
            "size_train": x_train.shape[0],
            "size_train_test": x_train_test.shape[0],
            "size_final_test": x_final_test.shape[0],
            "seed": random_state,
            "encoding": {
                "type": "hybrid_binary_categorical_and_float_to_int_quantization",
                "target_bits": target_bits,
                "use_robust_range": use_robust_range,
                "lower_quantile": lower_quantile,
                "upper_quantile": upper_quantile,
                "columns": LOAN_FEATURE_COLUMNS,
                "categorical_columns": LOAN_CATEGORICAL_COLUMNS,
                "numeric_columns": LOAN_NUMERIC_COLUMNS,
                "categorical_binary_encoding": {
                    "bits_per_column": 1,
                    "maps": LOAN_CATEGORICAL_MAPS,
                },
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
