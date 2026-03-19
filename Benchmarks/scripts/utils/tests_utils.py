
# os para manejo de archivos y rutas
import os
# numpy para manejo de arrays
import numpy as np


# sklearn para confusión matrix y metricas de clasificación
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# pyplot para mostrar la matriz de confusión
import matplotlib.pyplot as plt


from sklearn.neighbors import KNeighborsClassifier



def show_metrics_and_confMatrix(y_true, y_pred, mapping):
    """
    Muestra métricas detalladas asumiendo que el mapping está ordenado de 0 a N.
    """
    # Extraemos nombres e IDs directamente
    nombres = list(mapping.keys())
    ids = list(mapping.values())

    # 1. Classification Report con 4 decimales
    print("INFORME DE CLASIFICACIÓN")
    print("=" * 60)
    print(classification_report(y_true, y_pred, digits=4, target_names=nombres))
    print("=" * 60)

    # 2. Configuración de la Matriz de Confusión
    cm = confusion_matrix(y_true, y_pred, labels=ids)
    
    # 3. Visualización
    fig, ax = plt.subplots(figsize=(8, 6))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=nombres)
    
    # fmt='d' asegura números enteros; cmap='Blues' le da el tono azulado
    disp.plot(cmap=plt.cm.Blues, ax=ax, values_format='d')
    
    plt.title('Matriz de Confusión')
    plt.grid(False) # Evita líneas de cuadrícula molestas en algunos estilos de Jupyter
    plt.show()




def accuracy(P, Y):
    """
    Calcula el porcentaje de predicciones correctas.

    Args:
        P: predicciones del modelo
        Y: etiquetas verdaderas

    Returns:
        float: porcentaje de aciertos (0 a 1)
    """
    correct_predictions = np.sum(P == Y)
    total_predictions = len(Y)
    return correct_predictions / total_predictions

def load_configs_from_path(config_path):
    """
    Carga las configuraciones desde un archivo Python y verifica su existencia.
    Asume que el archivo define una variable 'CONFIGS'.
    """
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Error: El fichero de configuración no existe en la ruta: {config_path}")

    # Este método lee el archivo de configuración y lo ejecuta en un scope local
    # para obtener la variable CONFIGS. Es sensible a la seguridad, pero se ajusta
    # al patrón de un fichero de datos simple.
    config_data = {}
    with open(config_path, 'r', encoding='utf-8') as f:
        config_code = f.read()

    # Ejecutar el código del fichero de configuración en un namespace temporal
    exec(config_code, {}, config_data)

    if 'CONFIGS' not in config_data:
        raise ValueError(f"Error: El fichero de configuración {config_path} no define la variable 'CONFIGS'.")

    return config_data['CONFIGS']


def testKNNConfigs(x_train, x_test, y_train, y_test, config_path=None, mapping=None, configs=None, top_n=10):
    """Probar diferentes configuraciones de KNN.

    Los configs pueden venir de un fichero (config_path) o pasarse directamente
    como una lista de tuplas (nombre, params) mediante el parámetro 'configs'.
    """

    if configs is None:
        if config_path is None:
            print("Error: debes proporcionar 'config_path' o 'configs'.")
            return
        try:
            configs = load_configs_from_path(config_path)
        except (FileNotFoundError, ValueError) as e:
            print(f"Error al cargar configuraciones de KNN: {e}")
            return

    # lista de resultados para el resumen final
    resultados = []
    total = len(configs)

    for i, (nombre, params) in enumerate(configs, start=1):
        print(f"[{i}/{total}] {nombre}")
        knn = KNeighborsClassifier(**params)
        knn.fit(x_train, y_train)

        y_pred_train = knn.predict(x_train)
        y_pred_test = knn.predict(x_test)

        train_acc = accuracy(y_pred_train, y_train)
        test_acc = accuracy(y_pred_test, y_test)

        gap = train_acc - test_acc

        resultados.append({
            'nombre': nombre,
            'train': train_acc * 100,
            'test': test_acc * 100,
            'gap': gap * 100
        })

        if mapping is not None:
            print(f"{'Nombre':<40} | {'Train':>6} | {'Test':>6} | {'Gap':>6} ")
            print("-" * 90)
            print(f"{nombre:<40} | {train_acc*100:5.2f}% | {test_acc*100:5.2f}% | {gap*100:5.2f}% ")

            #desactivamos el mostrar las metricas para mayor claridad
            #show_metrics_and_confMatrix(y_test, y_pred_test, mapping)

    # Fuera del bucle, imprimimos la tabla resumen completa
    print("\n" + "="*85)
    print(f"{'RESUMEN FINAL':^85}")
    print("="*85)
    print(f"{'Nombre':<40} | {'Train':>7} | {'Test':>7} | {'Gap':>7}")
    print("-" * 85)

    for res in resultados:
        print(f"{res['nombre']:<40} | {res['train']:6.2f}% | {res['test']:6.2f}% | {res['gap']:6.2f}%")

    # Top N por accuracy en test
    if top_n and top_n > 0 and resultados:
        top = sorted(resultados, key=lambda r: r['test'], reverse=True)[:top_n]
        print("\n" + "="*85)
        print(f"{'TOP ' + str(top_n) + ' CONFIGURACIONES (por Test Accuracy)':^85}")
        print("="*85)
        print(f"{'#':<4} {'Nombre':<40} | {'Train':>7} | {'Test':>7} | {'Gap':>7}")
        print("-" * 85)
        for rank, res in enumerate(top, start=1):
            print(f"{rank:<4} {res['nombre']:<40} | {res['train']:6.2f}% | {res['test']:6.2f}% | {res['gap']:6.2f}%")
        print("="*85)


