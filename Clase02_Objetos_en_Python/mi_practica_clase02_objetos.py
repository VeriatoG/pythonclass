# %% [markdown]
# # Sesión 02 — Trabajando con Objetos en Python
# **Programa:** Máster en Big Data & Business Intelligence · **Asignatura:** Fundamentos de Análisis y Preprocesamiento de Datos
#
# Cada ejercicio está resuelto en una celda independiente.

# %% [markdown]
# ## 01 · Programación orientada a objetos y creación de objetos básicos
# ### Ejercicio 1.1: Creación, reglas de nombrado e inspección de variables

# %%
# 1. Cuatro variables (snake_case, sin espacios ni palabras reservadas)
nombre = "Gabriela"        # str
edad = 30                  # int
altura = 1.65              # float (metros)
es_estudiante = True       # bool

# 2. Valor y clase de cada objeto
for objeto in (nombre, edad, altura, es_estudiante):
    print(f"{objeto!r:12} -> {type(objeto)}")

# %%
# 3. dir() para comprobar que las variables están en el espacio de nombres activo
nombres_usuario = [n for n in dir() if not n.startswith("_")]
print(nombres_usuario)
print(all(v in dir() for v in ("nombre", "edad", "altura", "es_estudiante")))

# %% [markdown]
# ### Ejercicio 1.2: Conversión de tipos — casting explícito y coerción implícita

# %%
# 1. De String a Entero (casting explícito)
codigo_str = "105"
codigo_int = int(codigo_str)
print(codigo_int + 5, type(codigo_int))

# 2. Otros casts explícitos con constructores
print(float(altura), str(edad), bool(0), bool("hola"), int(3.9))

# %%
# 3. Coerción implícita: int + float -> float
resultado = 3 + 2.5
print(resultado, type(resultado))

# %% [markdown]
# ## 02 · Objetos numéricos, operaciones e inmutabilidad en memoria
# ### Ejercicio 2.1: Simulación de viaje espacial (operadores y funciones matemáticas)

# %%
# Fase 1 — Definición
distancia = 384400        # km Tierra-Luna (int)
velocidad = 28000.5       # km/h (float)
dias_mision = 7           # int

# %%
# Fase 2 — Cálculos y redondeo
tiempo_viaje = distancia / velocidad
print(f"Tiempo de viaje: {round(tiempo_viaje, 1)} horas")

# %%
# 3. Raíz cuadrada con el módulo math
import math
print(math.sqrt(distancia))

# %% [markdown]
# ## 03 · Objetos secuenciales (listas, tuplas, cadenas) y conjuntos
# ### Ejercicio 3.1: Listas — modificación in-place, indexación y slicing

# %%
# 1. Indexación positiva y negativa
frutas = ["manzana", "banana", "cereza", "dátil"]
print(frutas[2])    # tercer elemento
print(frutas[-1])   # último

# %%
# 2. append, insert, pop (in-place)
frutas.append("mango")
frutas.insert(1, "pera")
eliminado = frutas.pop(2)
print(frutas, "| eliminado:", eliminado)

# %%
# 3. Slicing: del segundo al cuarto elemento (ambos incluidos)
numeros = [10, 20, 30, 40, 50, 60]
sub_lista_a = numeros[1:4]
print(sub_lista_a)

# %% [markdown]
# ### Ejercicio 3.2: Tuplas y cadenas de texto (secuencias inmutables)

# %%
# 1. Tupla: count, len, min, max
datos = (1, 5, 2, 5, 8, 5, 3)
print("Apariciones del 5:", datos.count(5))
print("Longitud:", len(datos), "| mínimo:", min(datos), "| máximo:", max(datos))

# %%
# 2. Cadenas: strip, split y slicing
texto = "  Programar en Python es divertido  "
texto = texto.strip()
texto_lista = texto.split()
print(texto_lista)
print(texto_lista[1:2])   # slicing -> ['Python']
print(texto_lista[1])     # elemento -> 'Python'

# %% [markdown]
# ### Ejercicio 3.3: Conjuntos (set) y eliminación de duplicados

# %%
# 1. Lista -> conjunto
numeros_duplicados = [1, 2, 2, 3, 4, 4, 4]
numeros_set = set(numeros_duplicados)
print(numeros_set)

# %%
# 2. add y remove
numeros_set.add(5)
numeros_set.remove(2)
print(numeros_set)

# %% [markdown]
# ## 04 · Objetos de mapeo (diccionarios) y DataFrames en Pandas
# ### Ejercicio 4.1: Creación, acceso y actualización de diccionarios

# %%
# 1. Diccionario
info_libro = {"titulo": "Cien años de soledad", "autor": "Gabriel García Márquez", "año": 1967}

# %%
# 2. Acceso, nueva clave y actualización
print(info_libro["autor"])
info_libro["paginas"] = 417
info_libro["año"] = 1970
print(info_libro)

# %% [markdown]
# ### Ejercicio 4.2: Creación de DataFrame, selección (.iloc) y filtrado (.isin)

# %%
# 1. Diccionario -> DataFrame
import pandas as pd

datos_empleados = {
    "ID": [101, 102, 103, 104],
    "Nombre": ["Ana", "Luis", "Marta", "Carlos"],
    "Departamento": ["Ventas", "IT", "Ventas", "Marketing"],
    "Ciudad": ["Madrid", "Valencia", "Madrid", "Sevilla"],
    "Salario": [50000, 65000, 52000, 48000],
}
df_empleados = pd.DataFrame(datos_empleados)
df_empleados

# %%
# 2. Columnas y acceso con corchetes
print(df_empleados.columns)
print(df_empleados["Salario"])

# %%
# 3. Indexación posicional: 2 primeras filas y 3 primeras columnas
print(df_empleados.iloc[0:2, 0:3])

# %%
# 4. Filtrado por condición y con .isin()
df_ventas = df_empleados[df_empleados["Departamento"] == "Ventas"]
df_ciudades = df_empleados[df_empleados["Ciudad"].isin(["Madrid", "Sevilla"])]
print(df_ventas, "\n")
print(df_ciudades)

# %% [markdown]
# ### Ejercicio 4.3: Combinación de DataFrames (pd.concat y pd.merge)

# %%
# 1. pd.concat: añadir una empleada
df_nuevo = pd.DataFrame({"ID": [105], "Nombre": ["Elena"], "Departamento": ["BI"],
                         "Ciudad": ["Bilbao"], "Salario": [58000]})
df_empleados = pd.concat([df_empleados, df_nuevo], ignore_index=True)
df_empleados

# %%
# 2. pd.merge: inner vs left
df_proyectos = pd.DataFrame({"ID": [101, 103, 106],
                             "Proyecto": ["IA Generativa", "ETL Cloud", "Data Lake"]})
inner = pd.merge(df_empleados, df_proyectos, on="ID", how="inner")
left = pd.merge(df_empleados, df_proyectos, on="ID", how="left")
print("INNER (solo IDs presentes en ambas tablas):\n", inner, "\n")
print("LEFT (todos los empleados; NaN si no tienen proyecto):\n", left)

# %% [markdown]
# **Comparación:** `inner` conserva solo los IDs 101 y 103 (coinciden en ambas tablas);
# `left` conserva los 5 empleados y deja `NaN` en `Proyecto` cuando no hay coincidencia.
# El ID 106 (solo en `df_proyectos`) no aparece en ninguno de los dos.
