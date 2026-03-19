import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import re
from typing import List, Optional

class BenchmarkVisualizer:
    """
    Clase para leer CSVs de benchmarks y generar gráficas comparativas por librería.
    Incluye:
    - Grid de métricas
    - Secuencial (una métrica por ventana)
    - Mostrar una métrica específica del grid en grande
    """

    def __init__(self, csv_path: str):
        self.csv_path = csv_path
        self.df = pd.read_csv(csv_path)
        sns.set(style="whitegrid")

    def plot_metric(
        self,
        metric: str,
        x_axis: str = "total_cases",
        hue: str = "library_name",
        title: Optional[str] = None,
        figsize: tuple = (8, 5),
        log_scale_x: bool = False,
        log_scale_y: bool = False,
        save_path: Optional[str] = None,
        show: bool = True,
    ):
        if metric not in self.df.columns:
            raise ValueError(f"La columna '{metric}' no existe en el CSV")

        plt.figure(figsize=figsize)
        ax = sns.lineplot(
            data=self.df,
            x=x_axis,
            y=metric,
            hue=hue,
            style=hue,
            marker="o",
            linewidth=2
        )
        ax.set_xlabel(x_axis.replace("_", " ").title())
        ax.set_ylabel(metric.replace("_", " ").title())
        if title:
            ax.set_title(title, fontsize=14)
        else:
            ax.set_title(f"{metric.replace('_', ' ').title()} vs {x_axis.replace('_', ' ').title()}", fontsize=14)
        if log_scale_x:
            ax.set_xscale("log")
        if log_scale_y:
            ax.set_yscale("log")
        plt.legend(title=hue)
        plt.tight_layout()

        if save_path:
            save_dir = os.path.dirname(save_path)
            if save_dir:
                os.makedirs(save_dir, exist_ok=True)
            plt.savefig(save_path, dpi=220, bbox_inches="tight")

        if show:
            plt.show()
        else:
            plt.close()

    def _safe_file_part(self, text: str) -> str:
        return re.sub(r"[^A-Za-z0-9_.-]+", "_", text).strip("_")

    def plot_all_metrics_grid(
        self,
        metrics: List[str],
        x_axis: str = "total_cases",
        hue: str = "library_name",
        n_cols: int = 3,
        figsize: tuple = (18, 12)
    ):
        """
        Genera un grid de gráficas para múltiples métricas.
        """
        n_metrics = len(metrics)
        n_rows = (n_metrics + n_cols - 1) // n_cols

        fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
        axes = axes.flatten()

        for i, metric in enumerate(metrics):
            if metric not in self.df.columns:
                continue
            sns.lineplot(
                data=self.df,
                x=x_axis,
                y=metric,
                hue=hue,
                style=hue,
                marker="o",
                ax=axes[i],
                linewidth=2
            )
            axes[i].set_title(metric.replace("_", " ").title())
            axes[i].set_xlabel(x_axis.replace("_", " ").title())
            axes[i].set_ylabel(metric.replace("_", " ").title())

        # Ocultar subplots vacíos
        for j in range(i+1, len(axes)):
            fig.delaxes(axes[j])

        plt.tight_layout()
        plt.show()
        return fig, axes  # Retornamos figuras y ejes para poder seleccionar uno

    def plot_metrics_sequential(
        self,
        metrics: List[str],
        x_axis: str = "total_cases",
        hue: str = "library_name",
        figsize: tuple = (8, 5),
        save_dir: Optional[str] = None,
        file_prefix: str = "",
        show: bool = True
    ):
        """
        Muestra las métricas una por una en ventanas separadas.
        """
        for metric in metrics:
            save_path = None
            if save_dir:
                file_name = f"{file_prefix}{self._safe_file_part(metric)}.png"
                save_path = os.path.join(save_dir, file_name)

            self.plot_metric(
                metric,
                x_axis=x_axis,
                hue=hue,
                figsize=figsize,
                save_path=save_path,
                show=show
            )

    def show_grid_metric_big(
        self,
        fig,
        axes,
        index: int
    ):
        """
        Permite mostrar en grande una métrica específica del grid.
        """
        if index >= len(axes):
            raise IndexError("El índice proporcionado excede el número de gráficos en el grid")

        # Crear nueva figura con la misma gráfica
        ax_old = axes[index]
        plt.figure(figsize=(10, 6))
        for line in ax_old.get_lines():
            plt.plot(line.get_xdata(), line.get_ydata(), marker='o', label=line.get_label())
        plt.title(ax_old.get_title(), fontsize=16)
        plt.xlabel(ax_old.get_xlabel())
        plt.ylabel(ax_old.get_ylabel())
        plt.legend()
        plt.tight_layout()
        plt.show()


# ---------------------------------------------------------------------------
# Lista de métricas estándar del benchmark
# ---------------------------------------------------------------------------
BENCHMARK_METRICS = [
    "build_time_avg", "build_time_min", "build_time_max", "build_time_std",
    "query_time_avg_total", "query_time_min_total", "query_time_max_total", "query_time_std_total",
    "query_time_avg_per_query", "accuracy", "precision_macro", "recall_macro", "f1_macro",
    "train_size_bytes", "train_test_size_bytes", "final_test_size_bytes", "total_disk_bytes",
    "avg_case_size_bytes",
]


def visualize_benchmarks(
    results_csv_path: str,
    export_dir: Optional[str] = None,
    show: bool = True
):
    """
    Carga un CSV de resultados de benchmark y muestra/exporta todas las métricas estándar.

    - results_csv_path: ruta al CSV generado por run_benchmark
    - export_dir: si se indica, guarda cada gráfica como PNG en esa carpeta
    - show: si False, no abre ventanas interactivas (útil para exportación silenciosa)
    """
    viz = BenchmarkVisualizer(results_csv_path)

    file_prefix = ""
    if export_dir:
        base_name = os.path.splitext(os.path.basename(results_csv_path))[0]
        file_prefix = f"{base_name}__"

    viz.plot_metrics_sequential(
        BENCHMARK_METRICS,
        save_dir=export_dir,
        file_prefix=file_prefix,
        show=show,
    )

    if export_dir:
        print(f"Gráficas exportadas en: {export_dir}")