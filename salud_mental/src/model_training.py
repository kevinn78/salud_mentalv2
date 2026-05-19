import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from src.data_preprocessing import obtener_preprocesador

def inicializar_pipelines_base():
    """
    Crea un diccionario con los pipelines de los modelos candidatos
    utilizando sus configuraciones por defecto para la línea base.
    """
    # Importamos el transformador numérico/categórico que ya creaste
    prep = obtener_preprocesador()
    
    pipelines = {
        'LogisticRegression': Pipeline([
            ('prep', prep), 
            ('clf', LogisticRegression(random_state=42, max_iter=1000))
        ]),
        'RandomForest': Pipeline([
            ('prep', prep), 
            ('clf', RandomForestClassifier(random_state=42))
        ])
    }
    return pipelines