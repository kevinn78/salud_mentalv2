import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix

def evaluar_modelo(model, X_test, y_test, nombre_modelo):
    """
    Calcula las predicciones de prueba, imprime el reporte técnico 
    de clasificación en la consola y retorna la matriz de confusión.
    """
    y_pred = model.predict(X_test)
    print(f"\n📊 --- REPORTE DE CLASIFICACIÓN: {nombre_modelo} ---")
    print(classification_report(y_test, y_pred))
    
    cm = confusion_matrix(y_test, y_pred)
    return cm

def guardar_grafico_matriz(cm, nombre_modelo, ruta_salida):
    """
    Genera un mapa de calor visual para la matriz de confusión 
    y lo almacena físicamente en la bandeja de resultados.
    """
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False)
    plt.title(f'Matriz de Confusión - {nombre_modelo}')
    plt.ylabel('Realidad (Etiqueta Real)')
    plt.xlabel('Predicción (Modelo)')
    plt.tight_layout()
    plt.savefig(ruta_salida)
    plt.close()