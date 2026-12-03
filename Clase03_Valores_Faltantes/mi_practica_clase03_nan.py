# %% [markdown]
# # Sesión 03 — Trabajando con Valores Faltantes
# Dataset: `DATA_Clientes_NaN.csv` (debe estar en el mismo directorio que este archivo).

# %% [markdown]
# ## 01 · Diagnóstico de completitud y riesgo matemático (isna)
# ### Ejercicio 1.1: Carga del dataset e inspección estructural

# %%
import pandas as pd
import numpy as np
from IPython.display import display

df = pd.read_csv("DATA_Clientes_NaN.csv")

# %%
print(df.shape)
display(df.head(8))
df.info()

# %% [markdown]
# ### Ejercicio 1.2: Auditoría cuantitativa de valores faltantes

# %%
# 1. Máscara booleana de ausentes (True = faltante)
df.isna().head(10)

# %%
# 2. Conteo por variable y total global
print(df.isna().sum())
print("Total de celdas ausentes:", df.isna().sum().sum())

# %%
# 3. Porcentaje de incompletitud por columna
pct_nan = (df.isna().mean() * 100).round(2)
pct_nan

# %% [markdown]
# **Respuesta:** la única variable que supera el 50 % de ausentes es `codigo_referido_antiguo` (75 %).
# Con ausencia moderada (< 20 %) aparecen `fecha_registro`, `ciudad`, `edad`, `ingresos_mensuales`, `gasto_mensual`
# y `bono_fidelidad` (ver porcentajes exactos arriba).

# %% [markdown]
# ### Ejercicio 1.3: Demostración empírica del riesgo matemático

# %%
# 1. Columna temporal
df["ahorro_bruto"] = df["ingresos_mensuales"] - df["gasto_mensual"]

# 2. Filas donde el resultado es NaN: basta un NaN en cualquier operando
df[df["ahorro_bruto"].isna()]

# %%
# 3. Eliminamos la columna temporal
df.drop("ahorro_bruto", axis=1, inplace=True)
df.columns.tolist()

# %% [markdown]
# ## 02 · Estrategia 1: Eliminación de registros y variables (dropna y drop)
# ### Ejercicio 2.1: Impacto de la eliminación global

# %%
# 1. dropna por filas
df_sin_filas = df.dropna()
print("Filas que sobreviven:", len(df_sin_filas), "de", len(df))
print(f"Volumen perdido: {(1 - len(df_sin_filas) / len(df)) * 100:.1f} %")

# %%
# 2. dropna por columnas
df_sin_cols = df.dropna(axis=1)
print("Columnas que quedan:", df_sin_cols.columns.tolist())

# %% [markdown]
# `dropna()` indiscriminado es inviable: casi todas las columnas tienen algún NaN, por lo que se perdería
# la mayor parte de las filas (o de las variables). Solo es recomendable cuando < 5 % de las filas están incompletas.

# %% [markdown]
# ### Ejercicio 2.2: Eliminación selectiva y quirúrgica

# %%
# 1. Eliminamos solo la variable obsoleta (75 % de ausentes)
df_limpio = df.drop(["codigo_referido_antiguo"], axis=1)
print(df_limpio.shape)

# %%
# 2. Eliminación puntual por etiqueta de índice sobre una copia
df_prueba = df_limpio.copy()
df_prueba = df_prueba.drop([3, 7])
print(df_prueba.shape)

# %% [markdown]
# ## 03 · Estrategia 2: Imputación de valores faltantes (fillna)
# ### Ejercicio 3.1: Imputación por valor fijo — fillna(0)

# %%
# 1. Copia de trabajo
df_imputado = df_limpio.copy()

# 2. Bono ausente = sin bono asignado -> 0 €
df_imputado["bono_fidelidad"] = df_imputado["bono_fidelidad"].fillna(0)
print(df_imputado["bono_fidelidad"].isna().sum())

# %% [markdown]
# ### Ejercicio 3.2: Imputación secuencial en fechas (ffill vs bfill)

# %%
# 1. Comparativa ffill vs bfill (índices 2, 7 y 14)
comparacion = pd.DataFrame({
    "original": df_imputado["fecha_registro"],
    "ffill": df_imputado["fecha_registro"].ffill(),
    "bfill": df_imputado["fecha_registro"].bfill(),
}).loc[[2, 7, 14]]
comparacion

# %%
# 2. Propagación hacia adelante definitiva
df_imputado["fecha_registro"] = df_imputado["fecha_registro"].ffill()
df_imputado["fecha_registro"].isna().sum()

# %% [markdown]
# ### Ejercicio 3.3: Imputación por medidas de centralidad

# %%
# 1. Edad (simétrica) -> media
print("Media de edad:", df_imputado["edad"].mean().round(2))
df_imputado["edad"] = df_imputado["edad"].fillna(df_imputado["edad"].mean())

# %%
# 2. Variables con atípicos -> mediana (comparativa media vs mediana)
for col in ["ingresos_mensuales", "gasto_mensual"]:
    print(f"{col}: media = {df_imputado[col].mean().round(2)} | mediana = {df_imputado[col].median().round(2)}")

df_imputado["ingresos_mensuales"] = df_imputado["ingresos_mensuales"].fillna(df_imputado["ingresos_mensuales"].median())
df_imputado["gasto_mensual"] = df_imputado["gasto_mensual"].fillna(df_imputado["gasto_mensual"].median())

# %%
# 3. Variable categórica -> moda
moda_ciudad = df_imputado["ciudad"].mode()[0]
print("Ciudad más frecuente:", moda_ciudad)
df_imputado["ciudad"] = df_imputado["ciudad"].fillna(moda_ciudad)

# %%
# 4. Certificación del 100 % de completitud
print(df_imputado.isna().sum())
df_imputado.info()

# %% [markdown]
# **Reflexión analítica:** imputar con media/mediana/moda conserva el 100 % de los registros (24 filas),
# pero concentra artificialmente los datos en torno a un valor central y reduce la varianza real.
# Variables imputadas: `bono_fidelidad` (0), `fecha_registro` (ffill), `edad` (media),
# `ingresos_mensuales` y `gasto_mensual` (mediana), `ciudad` (moda). `codigo_referido_antiguo` se eliminó.
