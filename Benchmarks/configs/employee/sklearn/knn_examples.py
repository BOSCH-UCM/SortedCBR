# Configuraciones para testKNNConfigs

CONFIGS = [
   
    # MOVIMIENTO MIXTO (mezcla entre ortogonal y diagonal)
    (
        "k=3, Minkowski p=1.5",
        {
            'n_neighbors': 11,
            'metric': 'minkowski',
            'p': 1.5, # Entre Manhattan(p=1) y Euclidean(p=2)
            'weights': 'distance'
        }
    ),
    (
        "k=19, euclidean, peso=distance",
        {
            'n_neighbors': 9,
            'metric': 'euclidean',
            'weights': 'distance'
        }
    ),
    # K ELEVADO para suavizado
    (
        "k=20, Manhattan, peso=distance",
        {
            'n_neighbors': 19,
            'metric': 'manhattan',
            'weights': 'distance'
        }
    ),
    (
        "k=21, Euclidean, peso=distance",
        {
            'n_neighbors': 21,
            'metric': 'euclidean',
            'weights': 'distance'
        }
    )
]
