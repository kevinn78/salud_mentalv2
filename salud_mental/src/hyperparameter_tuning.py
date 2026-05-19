from sklearn.model_selection import GridSearchCV

def optimizar_random_forest(pipeline_rf, X_train, y_train):
    """
    Ejecuta una búsqueda exhaustiva en grilla mediante GridSearchCV
    con una validación cruzada parametrizada en cv=5.
    """
    # Definimos los hiperparámetros a evaluar en el estimador del pipeline
    param_grid = {
        'clf__n_estimators': [50, 100],
        'clf__max_depth': [5, 10],
        'clf__min_samples_split': [2, 5]
    }
    
    # Creamos el objeto de búsqueda optimizando la métrica F1-Score
    grid_search = GridSearchCV(
        estimator=pipeline_rf, 
        param_grid=param_grid, 
        cv=5, 
        scoring='f1', 
        n_jobs=-1
    )
    
    # Ajustamos el modelo con los datos de entrenamiento
    grid_search.fit(X_train, y_train)
    return grid_search