from dataclasses import asdict, dataclass
from functools import reduce
from math import gcd
from math import floor, log10
from typing import Dict, Iterable, List, Mapping, Optional, Sequence

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class FloatIntQuantizationSpec:
    """
    Especificación de cuantización para una columna numérica.

    Esta estructura describe cómo mapear valores float a enteros de forma
    reproducible para SCBR:
    - encode_min/encode_max definen el rango efectivo de codificación.
    - step define la resolución float por cada unidad entera.
    - levels indica cuántos enteros distintos se usan (0..levels-1).
    - bits es el mínimo de bits para representar esos levels.
    - coverage mide qué proporción de muestras cae dentro del rango efectivo.

    Nota importante:
    Esta clase describe la conversión float -> entero. La notación binaria concreta
    (bitstring) se deriva después a partir de integer + bits cuando haga falta.
    """

    column: str
    full_min: float
    full_max: float
    encode_min: float
    encode_max: float
    step: float
    levels: int
    bits: int
    coverage: float


def bits_required_for_levels(levels: int) -> int:
    """
    Calcula cuántos bits mínimos se requieren para representar N niveles.

    Ejemplo:
    - levels=1000 -> bits=10, porque 2^10 = 1024.
    - levels=4096 -> bits=12, porque 2^12 = 4096.
    """

    if levels <= 1:
        return 1
    return int(np.ceil(np.log2(levels)))


def _nice_step(raw_step: float) -> float:
    """
    Ajusta un step crudo al siguiente valor "legible" por humanos.

    Usa una rejilla 1, 2, 2.5, 5, 10 x 10^k y siempre retorna un step >= raw_step.
    Esto evita pasos muy "raros" y facilita depuración/manual tuning.

    Ejemplo:
    - raw_step=0.00156 -> scaled=1.56 -> step=0.002
    - raw_step=0.078 -> scaled=7.8  -> step=0.1
    """

    if raw_step <= 0:
        return 1.0

    exponent = floor(log10(raw_step))
    scaled = raw_step / (10 ** exponent)

    # Human-friendly buckets. The selected step is always >= raw_step.
    for candidate in (1.0, 2.0, 2.5, 5.0, 10.0):
        if scaled <= candidate:
            return candidate * (10 ** exponent)

    return 10.0 ** (exponent + 1)


def build_lossless_manual_steps_from_dataframe(
    df: pd.DataFrame,
    columns: Optional[Sequence[str]] = None,
) -> Dict[str, float]:
    """
    FUTURE USE: propone manual_steps sin perdida sobre valores observados.

    Regla por columna:
    - Se toman valores unicos ordenados.
    - Se calculan los saltos positivos consecutivos.
    - El step resultante es el GCD de esos saltos.

    Importante:
    - Esta funcion no se usa automaticamente en los generadores actuales.
    - Es una ayuda para calibracion manual futura de manual_steps.
    """

    if columns is None:
        columns = list(df.columns)

    steps: Dict[str, float] = {}

    for col in columns:
        if col not in df.columns:
            raise KeyError(f"Column '{col}' not found in DataFrame")

        values = pd.to_numeric(df[col], errors="coerce").dropna()
        if values.empty:
            raise ValueError(f"Column '{col}' does not contain numeric values")

        unique_vals = np.sort(values.astype(np.int64).unique())
        if unique_vals.size <= 1:
            steps[col] = 1.0
            continue

        diffs = np.diff(unique_vals)
        positive_diffs = diffs[diffs > 0]
        if positive_diffs.size == 0:
            steps[col] = 1.0
            continue

        col_step = int(reduce(gcd, positive_diffs.tolist()))
        steps[col] = float(max(col_step, 1))

    return steps


def build_float_int_specs(
    df: pd.DataFrame,
    columns: Optional[Sequence[str]] = None,
    target_bits: Optional[int] = 12,
    use_robust_range: bool = True,
    lower_quantile: float = 0.005,
    upper_quantile: float = 0.995,
    manual_steps: Optional[Mapping[str, float]] = None,
    debug: bool = False,
) -> Dict[str, FloatIntQuantizationSpec]:
    """
    Construye especificaciones float->int para un conjunto de columnas.

    Flujo por columna:
    1. Lee min/max reales (full range).
    2. Define rango efectivo de codificación:
       - robusto por cuantiles (por defecto 0.5% a 99.5%), o
       - rango completo si use_robust_range=False.
     3. Elige step:
       - manual si manual_steps trae valor para esa columna, o
         - automático para aproximar target_bits con _nice_step.
     4. Calcula levels, bits y coverage.

        Qué significa target_bits:
     - Es un objetivo de resolución para elegir step automáticamente.
     - No es "forzar exactamente ese número de bits".
     - Los bits finales se recalculan con bits_required_for_levels(levels),
        así que pueden coincidir o no con target_bits según el step resultante.

        target_bits también puede ser None:
        - Si target_bits=None, el cálculo automático de step queda deshabilitado.
        - En ese caso, debes proporcionar manual_steps para cada columna.

     Si quieres "mapear todo el rango" sin cuantiles, usa use_robust_range=False.

    Returns:
        Diccionario column -> FloatIntQuantizationSpec.
    """

    if target_bits is not None and target_bits < 1:
        raise ValueError("target_bits must be >= 1")
    if not (0.0 <= lower_quantile < upper_quantile <= 1.0):
        raise ValueError("Quantiles must satisfy 0 <= lower < upper <= 1")

    if columns is None:
        columns = list(df.columns)

    steps = dict(manual_steps or {})
    max_levels = (2 ** target_bits) - 1 if target_bits is not None else None
    specs: Dict[str, FloatIntQuantizationSpec] = {}

    for col in columns:
        if col not in df.columns:
            raise KeyError(f"Column '{col}' not found in DataFrame")

        values = pd.to_numeric(df[col], errors="coerce").dropna()
        if values.empty:
            raise ValueError(f"Column '{col}' does not contain numeric values")

        full_min = float(values.min())
        full_max = float(values.max())

        if use_robust_range and len(values) >= 20:
            encode_min = float(values.quantile(lower_quantile))
            encode_max = float(values.quantile(upper_quantile))
            if encode_max <= encode_min:
                encode_min = full_min
                encode_max = full_max
        else:
            encode_min = full_min
            encode_max = full_max

        if col in steps:
            step = float(steps[col])
            step_source = "manual"
            if step <= 0:
                raise ValueError(f"manual step for '{col}' must be > 0")
        else:
            if max_levels is None:
                raise ValueError(
                    "target_bits is None and no manual step provided for "
                    f"'{col}'. Provide manual_steps or set target_bits."
                )
            dynamic_range = max(encode_max - encode_min, 1e-12)
            step = _nice_step(dynamic_range / max_levels)
            step_source = "auto_from_target_bits"

        levels = max(2, int(np.ceil((encode_max - encode_min) / step)) + 1)
        bits = bits_required_for_levels(levels)
        coverage = float(((values >= encode_min) & (values <= encode_max)).mean())

        specs[col] = FloatIntQuantizationSpec(
            column=col,
            full_min=full_min,
            full_max=full_max,
            encode_min=encode_min,
            encode_max=encode_max,
            step=step,
            levels=levels,
            bits=bits,
            coverage=coverage,
        )

        if debug:
            target_bits_info = "None" if target_bits is None else str(target_bits)
            print(
                f"[quant][{col}] source={step_source}, full_range=({full_min:.6f}, {full_max:.6f}), "
                f"encode_range=({encode_min:.6f}, {encode_max:.6f}), step={step:.10f}, "
                f"levels={levels}, bits={bits}, target_bits={target_bits_info}, coverage={coverage:.4f}"
            )

    return specs


def quantize_series_to_int(series: pd.Series, spec: FloatIntQuantizationSpec) -> np.ndarray:
    """
    Cuantiza una serie numérica a enteros int32 según una especificación.

    Reglas:
    Procedimiento exacto por valor v:
    1. Se normaliza al grid: q_raw = (v - encode_min) / step.
    2. Se redondea: q = round(q_raw).
    3. Se satura: q = clip(q, 0, levels - 1).

    Reglas adicionales:
    - NaN se codifica como 0.

    Importante:
    Este método devuelve enteros. La representación binaria (por ejemplo
    10 bits por atributo) es una capa posterior: se obtiene del entero q
    y del campo spec.bits.
    """

    values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float64)

    scaled = np.rint((values - spec.encode_min) / spec.step)
    scaled[np.isnan(scaled)] = 0

    clipped = np.clip(scaled, 0, spec.levels - 1)
    return clipped.astype(np.int32)


def quantize_dataframe_to_int(
    df: pd.DataFrame,
    specs: Mapping[str, FloatIntQuantizationSpec],
    columns: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """
    Cuantiza un DataFrame completo columna a columna.

    Args:
        df: DataFrame de entrada con columnas numéricas.
        specs: specs de cuantización por columna.
        columns: orden de columnas a cuantizar; si es None usa specs.keys().

    Returns:
        DataFrame con las mismas filas y columnas cuantizadas en enteros.
    """

    if columns is None:
        columns = list(specs.keys())

    encoded = {}
    for col in columns:
        if col not in specs:
            raise KeyError(f"Missing quantization spec for column '{col}'")
        encoded[col] = quantize_series_to_int(df[col], specs[col])

    return pd.DataFrame(encoded, index=df.index)


def quantize_row_to_int_dict(
    row: Mapping[str, object],
    specs: Mapping[str, FloatIntQuantizationSpec],
    columns: Iterable[str],
) -> Dict[str, int]:
    """
    Cuantiza una sola fila tipo mapping (por ejemplo dict) y devuelve dict de enteros.

    Pensado para la inserción individual en la CaseBase, manteniendo la misma
    lógica de cuantización que el camino vectorizado del DataFrame.

    Fase típica:
    - Primero calculas specs (incluyendo bits por columna).
    - Después cuantizas cada fila con esas specs.
    """

    encoded: Dict[str, int] = {}
    for col in columns:
        if col not in specs:
            raise KeyError(f"Missing quantization spec for column '{col}'")
        value = float(row[col])
        spec = specs[col]
        q = int(round((value - spec.encode_min) / spec.step))
        q = max(0, min(spec.levels - 1, q))
        encoded[col] = q
    return encoded


def specs_to_dataframe(specs: Mapping[str, FloatIntQuantizationSpec]) -> pd.DataFrame:
    """
    Convierte el diccionario de specs a un DataFrame tabular para inspección.

    Útil para logging, revisión manual y exportación a CSV.
    """

    rows: List[Dict[str, object]] = []
    for col, spec in specs.items():
        rows.append(
            {
                "column": col,
                "full_min": spec.full_min,
                "full_max": spec.full_max,
                "encode_min": spec.encode_min,
                "encode_max": spec.encode_max,
                "step": spec.step,
                "levels": spec.levels,
                "bits": spec.bits,
                "coverage": spec.coverage,
            }
        )

    return pd.DataFrame(rows).sort_values("column").reset_index(drop=True)


def print_quantization_debug(specs: Mapping[str, FloatIntQuantizationSpec]) -> None:
    """
    Imprime en consola una tabla resumen del plan de cuantización.

    Incluye min/max completos, rango efectivo, step, número de niveles,
    bits necesarios y cobertura.
    """

    table = specs_to_dataframe(specs)
    print("\nQuantization plan (float -> int)")
    # Fuerza salida completa aunque haya opciones globales de pandas que trunquen.
    print(table.to_string(index=False, max_rows=None, max_cols=None))
    print(
        "Note: coverage is the fraction of original values within encode_range "
        "[encode_min, encode_max]; it is not the fraction of unique quantized values."
    )


def specs_to_serializable(specs: Mapping[str, FloatIntQuantizationSpec]) -> Dict[str, Dict[str, object]]:
    """
    Convierte las specs a diccionario serializable (JSON-friendly).

    Cada entrada mantiene todos los campos de FloatIntQuantizationSpec para
    poder reconstruir o auditar el esquema de codificación posteriormente.
    """

    return {col: asdict(spec) for col, spec in specs.items()}


def analyze_input_label_conflicts(
    x_df_int: pd.DataFrame,
    y: Sequence[object],
    label_col: str = "__label",
) -> Dict[str, int]:
    """
    Analiza duplicados de entrada y conflictos de etiqueta para datos ya cuantizados.

    Un "conflicto" es un patrón de entrada idéntico (todas las columnas iguales)
    que aparece con más de una clase distinta en y.

    Args:
        x_df_int: DataFrame de entrada ya codificado a enteros.
        y: etiquetas asociadas a cada fila (misma longitud que x_df_int).
        label_col: nombre temporal de columna para el cálculo.

    Returns:
        Diccionario con métricas de duplicados y conflictos.
    """
    if len(x_df_int) != len(y):
        raise ValueError("x_df_int and y must have the same length")

    working = x_df_int.copy().reset_index(drop=True)
    working[label_col] = pd.Series(y).reset_index(drop=True)

    input_cols = [c for c in working.columns if c != label_col]

    total_rows = int(len(working))
    unique_input_patterns = int(working[input_cols].drop_duplicates().shape[0])
    duplicated_rows = int(total_rows - unique_input_patterns)

    grouped = (
        working.groupby(input_cols, dropna=False)[label_col]
        .agg(group_size="size", unique_labels="nunique")
        .reset_index()
    )

    conflict_groups = grouped[grouped["unique_labels"] > 1]
    conflicting_input_patterns = int(conflict_groups.shape[0])
    conflicting_rows = int(conflict_groups["group_size"].sum()) if conflicting_input_patterns > 0 else 0
    max_unique_labels_per_input = int(grouped["unique_labels"].max()) if not grouped.empty else 0

    return {
        "total_rows": total_rows,
        "unique_input_patterns": unique_input_patterns,
        "duplicated_rows": duplicated_rows,
        "conflicting_input_patterns": conflicting_input_patterns,
        "conflicting_rows": conflicting_rows,
        "max_unique_labels_per_input": max_unique_labels_per_input,
    }


def print_input_label_conflict_debug(title: str, stats: Mapping[str, int]) -> None:
    """
    Imprime un resumen legible del análisis de duplicados/conflictos de etiquetas.
    """
    print(f"\nInput conflict analysis: {title}")
    print(f"  total_rows: {int(stats['total_rows'])}")
    print(f"  unique_input_patterns: {int(stats['unique_input_patterns'])}")
    print(f"  duplicated_rows: {int(stats['duplicated_rows'])}")
    print(f"  conflicting_input_patterns: {int(stats['conflicting_input_patterns'])}")
    print(f"  conflicting_rows: {int(stats['conflicting_rows'])}")
    print(f"  max_unique_labels_per_input: {int(stats['max_unique_labels_per_input'])}")
