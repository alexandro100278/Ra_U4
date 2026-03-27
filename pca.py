import numpy as np
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt

edad = np.array([18,22,25,35,40,45,23,38]).reshape(-1,1)
ingreso = np.array([2000,2500,3000,8000,8500,9000,2700,7800])
gasto = np.array([500,700,800,2000,2200,2500,750,2100])

datos = np.hstack((edad, ingreso.reshape(-1,1), gasto.reshape(-1,1)))
modelo = PCA(n_components=2)
datos_reducidos = modelo.fit_transform(datos)

nuevo_cliente = np.array([[30, 5000, 1200]])
nuevo_reducido = modelo.transform(nuevo_cliente)

print("Datos reducidos:")
print(datos_reducidos)

print(f"Nuevo cliente en componentes principales: {nuevo_reducido[0]}")

plt.scatter(datos_reducidos[:,0], datos_reducidos[:,1],color='blue', label='Datos reducidos')
plt.scatter(nuevo_reducido[0,0], nuevo_reducido[0,1],color='green', marker='X', s=100, label='Nuevo cliente')

plt.xlabel("Componente Principal 1")
plt.ylabel("Componente Principal 2")
plt.title("Reducción de Dimensionalidad con PCA")
plt.legend()
plt.grid(True)
plt.show()