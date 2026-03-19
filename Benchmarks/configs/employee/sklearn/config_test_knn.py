# Configuraciones para testKNNConfigs

CONFIGS = [
    # MOVIMIENTO ORTOGONAL
    (
        "k=3, Manhattan (ortogonal)",
        {
            'n_neighbors': 3,
            'metric': 'manhattan',
            'weights': 'uniform'
        }
    ),
    (
        "k=3, Manhattan, peso=distance",
        {
            'n_neighbors': 3,
            'metric': 'manhattan',
            'weights': 'distance'  # Vecinos más cercanos tienen más peso
        }
    ),
    # EQUILIBRADO (Distancia ortogonal)
    (
        "k=5, Manhattan, peso=uniforme",
        {
            'n_neighbors': 5,
            'metric': 'manhattan', # Distancia ortogonal (L1)
            'weights': 'uniform'
        }
    ),
    (
        "k=5, Chebyshev, peso=distance",
        {
            'n_neighbors': 5,
            'metric': 'chebyshev',
            'weights': 'distance'
        }
    ),
    # MOVIMIENTO EN LINEA RECTA
    (
        "k=3, Euclidean (línea recta)",
        {
            'n_neighbors': 3,
            'metric': 'euclidean',
            'weights': 'uniform'
        }
    ),
    # MOVIMIENTO MIXTO (mezcla entre ortogonal y diagonal)
    (
        "k=3, Minkowski p=1.5",
        {
            'n_neighbors': 3,
            'metric': 'minkowski',
            'p': 1.5, # Entre Manhattan(p=1) y Euclidean(p=2)
            'weights': 'uniform'
        }
    ),
    # K=1 (clasificación más estricta)
    (
        "k=1, Chebyshev",
        {
            'n_neighbors': 1,
            'metric': 'chebyshev',
            'weights': 'uniform'
        }
    ),
    (
        "k=1, Manhattan",
        {
            'n_neighbors': 1,
            'metric': 'manhattan',
            'weights': 'uniform'
        }
    ),
    # K ELEVADO para suavizado
    (
        "k=10, Manhattan, peso=distance",
        {
            'n_neighbors': 10,
            'metric': 'manhattan',
            'weights': 'distance'
        }
    ),
    (
        "k=20, Euclidean, peso=distance",
        {
            'n_neighbors': 20,
            'metric': 'euclidean',
            'weights': 'distance'
        }
    )
]
