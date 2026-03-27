import numpy as np
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt

edad = np.array([18,22,25,35,40,45,23,38]).reshape(-1,1)
ingreso = np.array([2000,2500,3000,8000,8500,9000,2700,7800])
datos = np.hstack((edad, ingreso.reshape(-1,1)))
modelo = KMeans(n_clusters=3, random_state=0)
modelo.fit(datos)
labels = modelo.labels_
centroides = modelo.cluster_centers_
nuevo_cliente = np.array([[30, 5000]])
cluster_nuevo = modelo.predict(nuevo_cliente)

print(f"El nuevo cliente pertenece al cluster: {cluster_nuevo[0]}")
plt.scatter(datos[:,0], datos[:,1], c=labels, label='Clientes')
plt.scatter(centroides[:,0], centroides[:,1],color='red', marker='X', s=200, label='Centroides')
plt.scatter(nuevo_cliente[0,0], nuevo_cliente[0,1],color='green', marker='X', s=100, label='Nuevo cliente')
plt.xlabel("Edad")
plt.ylabel("Ingreso")
plt.title("Segmentación de Clientes con K-Means")
plt.legend()
plt.grid(True)
plt.show()