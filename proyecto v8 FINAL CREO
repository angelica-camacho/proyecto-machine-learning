import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# cargar y separar datos de etiqueta
df = pd.read_csv('rsTrain.dat', sep='\s+', header=None)
# barajear los datos
df = df.sample(frac=1, random_state=42).reset_index(drop=True)
X = df.iloc[:, :-1]  # datos
y = df.iloc[:, -1]   # etiqueta (agua o tierra)
# definir el nombre las columnas (bandas)
X.columns = ['Banda 1', 'Banda 2', 'Banda 3', 'Banda 4']
# analizar correlación
corr = X.corr().abs()
upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
umbral = 0.90
columnas_eliminadas = [col for col in upper.columns if any(upper[col] > umbral)]
X_corr = X.drop(columns=columnas_eliminadas)
# visualizacion de análisis de correlacion
print("\n--- Resultados del Filtro de Correlación ---")
print(f"Columnas eliminadas (Corr > {umbral}): {columnas_eliminadas}")
print(f"Dimensiones: Original = {X.shape[1]} bandas | Tras filtro = {X_corr.shape[1]} bandas\n")
print("--- Dataframe con correlación aplicada (únicamente banda 1 y 4) ---")
print(X_corr)
# pipeline para estandarizar, análisis de componentes principales y knn
pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("pca", PCA(n_components=2)),
    ("KNN", KNeighborsClassifier(weights="distance"))
])
# función para calcular métricas
def calcular_metricas(y_real, y_pred):
    acc = accuracy_score(y_real, y_pred)
    prec = precision_score(y_real, y_pred, zero_division=0)
    rec = recall_score(y_real, y_pred)
    f1 = f1_score(y_real, y_pred)
    return acc, prec, rec, f1
# pruebas para ver cual modelo de KNN es mejor
valores_k = [3, 7, 9, 51]
n_ejecuciones = 30
print(f"--- Resultados de Evaluación ({n_ejecuciones} ejecuciones por K) ---")
# listas para guardar la varianza del PCA a través de las iteraciones
pca_var_pc1 = []
pca_var_pc2 = []
# listas para guardar los promedios de cada iteración y poder graficar
promedios_acc = []
promedios_prec = []
promedios_rec = []
promedios_f1 = []
for k in valores_k:
        pipe.set_params(KNN__n_neighbors=k)
        # listas para almacenar cada valor para cada métrica en las 30 iteraciones
        acc_lista, prec_lista, rec_lista, f1_lista = [], [], [], []
        for i in range(n_ejecuciones):
                # random_state=i asegura que cada una de las 30 ejecuciones use una partición distinta
                X_train, X_test, y_train, y_test = train_test_split(X_corr, y, test_size=0.25, random_state=i,stratify=y)
                # entrenar y predecir
                pipe.fit(X_train, y_train)
                y_pred = pipe.predict(X_test)
                # sacar las métricas de acuerdo a las predicciones realizadas
                # almacenar en lista cada valor en cada iteración
                acc, prec, rec, f1 = calcular_metricas(y_test, y_pred)
                acc_lista.append(acc)
                prec_lista.append(prec)
                rec_lista.append(rec)
                f1_lista.append(f1)
                # extraer info del PCA
                if k == valores_k[0]:
                        pca_step = pipe.named_steps['pca']
                        pca_var_pc1.append(pca_step.explained_variance_ratio_[0])
                        pca_var_pc2.append(pca_step.explained_variance_ratio_[1])
        # añadir a la lista de promedios para almacenar valores y mandarlos a graficar
        promedios_acc.append(np.mean(acc_lista))
        promedios_prec.append(np.mean(prec_lista))
        promedios_rec.append(np.mean(rec_lista))
        promedios_f1.append(np.mean(f1_lista))
        # imprimir resultados en cada iteración y calcular el promedio de las 30 iteraciones para cada métrica
        print(f"--- Resultados para K = {k}: ---")
        print(f"  Exactitud (Acc): Promedio : {np.mean(acc_lista):.4f} | Desv Est: {np.std(acc_lista):.4f} | Peor valor: {np.min(acc_lista):.4f} | Mejor valor: {np.max(acc_lista):.4f}")
        print(f"  Precisión:      Promedio: {np.mean(prec_lista):.4f} | Desv Est: {np.std(prec_lista):.4f} | Peor valor: {np.min(prec_lista):.4f} | Mejor valor: {np.max(prec_lista):.4f}")
        print(f"  Sensibilidad:   Promedio: {np.mean(rec_lista):.4f} | Desv Est: {np.std(rec_lista):.4f} | Peor valor: {np.min(rec_lista):.4f} | Mejor valor: {np.max(rec_lista):.4f}")
        print(f"  F1-Score:       Promedio: {np.mean(f1_lista):.4f} | Desv Est: {np.std(f1_lista):.4f} | Peor valor: {np.min(f1_lista):.4f} | Mejor valor: {np.max(f1_lista):.4f}\n")
# hacer graficas para cada métrica incluyendo el modelo
plt.figure(figsize=(10, 6))
plt.plot(valores_k, promedios_acc, marker='o', linestyle='-', color='blue', label='Exactitud (Acc)')
plt.plot(valores_k, promedios_f1, marker='s', linestyle='--', color='green', label='F1-Score')
plt.plot(valores_k, promedios_prec, marker='^', linestyle='-.', color='orange', label='Precisión')
plt.plot(valores_k, promedios_rec, marker='d', linestyle=':', color='red', label='Sensibilidad (Recall)')
# diseño para la gráfica de desempeño
plt.title("Desempeño del Modelo KNN según el número de vecinos (K)", fontsize=14, pad=15)
plt.xlabel("Número de Vecinos (K)", fontsize=12)
plt.ylabel("Valor Promedio", fontsize=12)
plt.xticks(valores_k)
plt.legend(loc="lower right")
plt.grid(True, linestyle='--', alpha=0.6)
plt.tight_layout()

# guardar la gráfica en formato png
plt.savefig("grafica_desempeno_knn.png", dpi=300)
print ("--- Gráfica de desempeño de los modelos KNN ---")
plt.show()
# visualización de pca
# sacar el promedio  de cada componente de pca durante las 30 iteraciones
promedio_pc1 = np.mean(pca_var_pc1)
promedio_pc2 = np.mean(pca_var_pc2)
total_var = promedio_pc1 + promedio_pc2
print("--- Análisis de Componentes Principales (PCA) Promedio ---")
print(f"Componentes usados: 2 (reducido de {X.shape[1]} bandas)")
print(f"Varianza explicada por PC1: {promedio_pc1:.4f}")
print(f"Varianza explicada por PC2: {promedio_pc2:.4f}")
print(f"Varianza TOTAL conservada:  {total_var:.4f} ({(total_var*100):.2f}% de la información original)\n")

# entrenamiento final del modelo
# crear un pipeline para evitar fugas de datos
pipe_final = Pipeline([
    ("scaler", StandardScaler()),
    ("pca", PCA(n_components=2)),
    ("KNN", KNeighborsClassifier(n_neighbors=7, weights="distance"))
])
# aplicar el pipe a X y y
pipe_final.fit(X, y)
# abrir archivos de las bandas
vector_b1 = np.fromfile('band1.irs', dtype=np.uint8)
vector_b2 = np.fromfile('band2.irs', dtype=np.uint8)
vector_b3 = np.fromfile('band3.irs', dtype=np.uint8)
vector_b4 = np.fromfile('band4.irs', dtype=np.uint8)
# juntar los 4 vectores (bandas) en un dataframe
df_imagen = pd.DataFrame({
    'Banda 1': vector_b1,
    'Banda 2': vector_b2,
    'Banda 3': vector_b3,
    'Banda 4': vector_b4
})
# hacer predicciones aplicando el pipeline utilizando las 4 bandas juntas
predicciones = pipe_final.predict(df_imagen)
# redimensionar la imagen a 512 x 512
imagen_binaria = predicciones.reshape(512, 512)
# crear gráfica (imagen)
plt.figure(figsize=(10, 10))
# dar diseño a la imagen, agregarle titulo, guardar la imagen, y mostrar mensaje de éxito
plt.imshow(imagen_binaria, cmap='gray')
plt.title(f"Clasificación Satelital Binaria (KNN)\nPCA: 2 Componentes", fontsize=14)
plt.savefig('mapa_clasificado_kolkata.png', bbox_inches='tight', dpi=300)
print ("--- Imagen binaria clasificada ---")
plt.show()
print("Imagen guardada como 'mapa_clasificado_kolkata.png'.")
