import pandas as pd
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer

def obtener_preprocesador():
    """
    Crea un ColumnTransformer que estandariza las variables numéricas
    y codifica las variables categóricas mediante One-Hot.
    """
    features_num = ['age', 'stress_level', 'sleep_hours', 'physical_activity_days',
                    'depression_score', 'anxiety_score', 'social_support_score', 'productivity_score']

    features_cat = ['gender', 'employment_status', 'work_environment',
                    'mental_health_history', 'seeks_treatment', 'Country']

    preprocesador = ColumnTransformer(transformers=[
        ('num', StandardScaler(), features_num),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), features_cat)
    ])
    return preprocesador

