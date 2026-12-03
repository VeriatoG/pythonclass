# %% [markdown]
# # Sesión 02 — Trabajando con Estructuras de Control y Funciones
# **Programa:** Máster en Big Data & Business Intelligence · **Asignatura:** Fundamentos de Análisis y Preprocesamiento de Datos

# %% [markdown]
# ## 05 · Estructuras de control: condicionales y bucles
# ### Ejercicio 5.1: Clasificación condicional con if / elif / else

# %%
latencia_ms = 120

if latencia_ms < 50:
    print("Conexión óptima")
elif 50 <= latencia_ms <= 150:
    print("Conexión aceptable")
else:
    print("Conexión lenta")

# %% [markdown]
# ### Ejercicio 5.2: Bucles for, while y control de flujo (continue y break)

# %%
# 1. for con range(1, 11)
for i in range(1, 11):
    print(i, end=" ")
print()

# %%
# 2. continue en el 5 y break al llegar al 8
for i in range(1, 11):
    if i == 5:
        continue
    if i == 8:
        break
    print(i, end=" ")
print()

# %%
# 3. while con contador
contador = 0
while contador < 3:
    print("Iteración:", contador)
    contador += 1   # imprescindible para evitar bucles infinitos

# %% [markdown]
# ## 06 · Definición de funciones
# ### Ejercicio 6.1: Parámetros posicionales, nombrados y valores por defecto

# %%
def calcular_precio_final(precio, iva=0.21):
    """Calcula el importe final de un producto con impuesto incluido.

    Parámetros
    ----------
    precio : float
        Precio base sin impuestos.
    iva : float, opcional
        Tipo de IVA expresado en tanto por uno (por defecto 0.21).

    Devuelve
    --------
    float
        Precio con el IVA aplicado.
    """
    return precio * (1 + iva)


# %%
print(calcular_precio_final(100))                 # (a) IVA por defecto
print(calcular_precio_final(100, 0.10))           # (b) posicional
print(calcular_precio_final(iva=0.04, precio=250))  # (c) nombrados, distinto orden
help(calcular_precio_final)

# %% [markdown]
# ### Ejercicio 6.2: Argumentos variables (*args y **kwargs)

# %%
def promedio(*numeros):
    """Media aritmética de un número variable de argumentos."""
    return sum(numeros) / len(numeros)


print(promedio(4, 6))
print(promedio(1, 2, 3, 4, 5))

# %%
def configurar_pipeline(**opciones):
    """Imprime cada par clave: valor recibido."""
    for clave, valor in opciones.items():
        print(f"{clave}: {valor}")


configurar_pipeline(fuente="SQL", limpiar_nulos=True, formato="parquet")
