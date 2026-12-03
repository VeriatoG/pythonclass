# %% [markdown]
# # Sesión 05 — EDA Univariante (Palmer Penguins)
# Librerías: pandas, numpy, scipy, matplotlib, seaborn, palmerpenguins.

# %% [markdown]
# ## 01 · Exploración estructural y auditoría del dataset
# ### Ejercicio 1.1: Carga e inspección inicial

# %%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from IPython.display import display
from palmerpenguins import load_penguins

penguins = load_penguins()
df = penguins.copy()

# %%
display(df.head())
print(type(df))
print(df.shape)       # (344, 8)
df.info()

# %% [markdown]
# ### Ejercicio 1.2: Auditoría de NaN y conversión categórica

# %%
print("NaN totales:", df.isna().sum().sum())
print(df.isna().sum())
print((df.isna().mean() * 100).round(2))

# %%
# Cardinalidad de las columnas de texto
print(df.select_dtypes(include=['object', 'string']).nunique())

# Conversión vectorizada de variables categóricas de baja cardinalidad a tipo 'category'
cols_categoricas = ['species', 'island', 'sex']
df[cols_categoricas] = df[cols_categoricas].astype('category')
df_clean = df.dropna().copy()
df.info()
print(df_clean.shape)

# %% [markdown]
# ## 02 · EDA univariante de variables discretas y categóricas
# ### Ejercicio 2.1: Valores únicos y tablas de frecuencias

# %%
print(df['species'].unique())
print(df['island'].unique())
print(df['sex'].unique())

# %%
# Tabla completa de frecuencias para 'species' (n = 344)
fi = df['species'].value_counts()
Fi = fi.cumsum()
ni = fi / fi.sum() * 100
Ni = ni.cumsum()

tabla_frecuencias = pd.DataFrame({
    'fi': fi,
    'Fi': Fi,
    'ni (%)': ni,
    'Ni (%)': Ni
}).round(2)
print(tabla_frecuencias)

# %%
# Mismo procedimiento para 'island'
fi_i = df['island'].value_counts()
tabla_island = pd.DataFrame({
    'fi': fi_i,
    'Fi': fi_i.cumsum(),
    'ni (%)': fi_i / fi_i.sum() * 100,
    'Ni (%)': (fi_i / fi_i.sum() * 100).cumsum(),
}).round(2)
print(tabla_island)

# %% [markdown]
# **(a) Moda:** `species` → *Adelie* (152); `island` → *Biscoe* (168).
# **(b)** Biscoe (48,84 %) + Dream (36,05 %) ⇒ **Ni = 84,88 %** del total (el acumulado en el orden de la tabla).

# %% [markdown]
# ### Ejercicio 2.2: Diagramas de barras (sns.countplot)

# %%
sns.countplot(data=df, x='species')
plt.title('Frecuencia absoluta por especie')
plt.xlabel('Especie')
plt.ylabel('Número de pingüinos')
plt.ylim(0, df['species'].value_counts().max() * 1.15)
plt.show()

# %%
sns.countplot(data=df, y='island', order=df['island'].value_counts().index)
plt.title('Frecuencia absoluta por isla')
plt.xlabel('Número de pingüinos')
plt.ylabel('Isla')
plt.show()

# %% [markdown]
# ### Ejercicio 2.3: Gráficos de sectores (plt.pie)

# %%
frec_abs = df['species'].value_counts()
plt.figure(figsize=(6, 6))
plt.pie(
    frec_abs.values,
    labels=frec_abs.index,
    autopct='%1.1f%%',
    startangle=90,
    counterclock=False,
    colors=['lightblue', 'lightgreen', 'lightsalmon'],
    wedgeprops={'edgecolor': 'black'}
)
plt.title('Distribución porcentual por especie (species)')
plt.axis('equal')
plt.show()

# %%
# Mismo gráfico sobre df_clean['sex']
frec_sex = df_clean['sex'].value_counts()
plt.figure(figsize=(6, 6))
plt.pie(frec_sex.values, labels=frec_sex.index, autopct='%1.1f%%', startangle=90,
        counterclock=False, colors=['lightblue', 'lightsalmon'], wedgeprops={'edgecolor': 'black'})
plt.title('Distribución porcentual por sexo (sex)')
plt.axis('equal')
plt.show()

# %% [markdown]
# **¿Por qué el pie chart funciona con 2–3 categorías?** Porque el ojo compara fácilmente pocos sectores y sus
# proporciones respecto al todo. Con 8 o más categorías los sectores son diminutos, los colores se repiten y es
# imposible comparar ángulos: un diagrama de barras ordenado es mucho más legible.

# %% [markdown]
# ## 03 · EDA univariante de variables continuas
# ### Ejercicio 3.1: Tabla de frecuencias agrupadas (pd.cut y marca de clase)

# %%
serie_bm = df['body_mass_g'].dropna()
intervalos = pd.cut(serie_bm, bins=6)

freq = intervalos.value_counts().sort_index()
f_rel = freq / len(serie_bm)

tabla_agrupada = pd.DataFrame({
    'Freq': freq,
    'F.Acum': freq.cumsum(),
    'F.R': f_rel.round(4),
    'F.R.Acum': f_rel.cumsum().round(4),
    'FR.Porc (%)': (f_rel * 100).round(2),
    'FRA.Porc (%)': (f_rel.cumsum() * 100).round(2),
    'MC': [round((iv.left + iv.right) / 2, 1) for iv in freq.index]
})
print(tabla_agrupada)

# %%
# Comparativa con bins=10 y regla de Sturges: k = 1 + log2(n)
k_sturges = int(np.ceil(1 + np.log2(len(serie_bm))))
print("k según Sturges:", k_sturges)
print(pd.cut(serie_bm, bins=10).value_counts().sort_index())

# %% [markdown]
# ### Ejercicio 3.2: Tendencia central, posición y dispersión (global vs. robusta)

# %%
cols_num = ['bill_length_mm', 'bill_depth_mm', 'flipper_length_mm', 'body_mass_g']
resumen = {}
for col in cols_num:
    s = df[col].dropna()
    cuartiles = s.quantile([0.25, 0.50, 0.75])
    iqr = cuartiles[0.75] - cuartiles[0.25]
    resumen[col] = {
        'media': s.mean(), 'mediana': s.median(), 'moda': s.mode()[0],
        'Q1': cuartiles[0.25], 'Q3': cuartiles[0.75],
        'P5': s.quantile(0.05), 'P95': s.quantile(0.95),
        'rango': s.max() - s.min(), 'varianza': s.var(), 'desv.std': s.std(),
        'CV (%)': s.std() / s.mean() * 100, 'IQR': iqr,
    }
resumen = pd.DataFrame(resumen).round(2)
display(resumen)

# %%
# Los 99 percentiles de body_mass_g
percentiles = df['body_mass_g'].dropna().quantile([i / 100 for i in range(1, 100)])
print(percentiles.head(10))

# %% [markdown]
# **Dispersión global vs. robusta:** la global (rango, varianza, desviación estándar) usa el 100 % de los datos y
# se dispara con los *outliers*. La robusta (IQR) mide solo el 50 % central alrededor de la mediana y no se ve
# afectada por valores extremos. Por eso en preprocesamiento se recomienda **Mediana + IQR** (`RobustScaler`)
# frente a **Media + Desviación estándar** cuando hay atípicos o asimetría.

# %% [markdown]
# ### Ejercicio 3.3: Asimetría de Fisher y curtosis

# %%
from scipy.stats import skew, kurtosis

for col in cols_num:
    s = df[col].dropna()
    print(f"{col:18s} | Skew: {skew(s):+.4f} | Curtosis Bruta: {kurtosis(s, fisher=False):.4f} | Ajustada: {kurtosis(s, fisher=True):+.4f}")

# %% [markdown]
# **Clasificación:** `bill_length_mm` ≈ simétrica (leve positiva); `bill_depth_mm` ≈ simétrica; `flipper_length_mm`
# y `body_mass_g` con asimetría positiva moderada. Las 4 variables tienen curtosis ajustada negativa →
# **platicúrticas** (curtosis bruta < 3) porque el dataset global mezcla tres especies de tamaños muy distintos.

# %% [markdown]
# ## 04 · Visualización univariante continua
# ### Ejercicio 4.1: Histogramas y curva de densidad superpuesta

# %%
plt.figure(figsize=(8, 5))
sns.histplot(data=df, x='body_mass_g', bins=10, kde=True, color='steelblue', edgecolor='black')

plt.axvline(df['body_mass_g'].mean(), color='red', linestyle='--', linewidth=1.5,
            label=f"Media: {df['body_mass_g'].mean():.1f} g")
plt.axvline(df['body_mass_g'].median(), color='darkorange', linestyle='-', linewidth=1.5,
            label=f"Mediana: {df['body_mass_g'].median():.1f} g")

plt.title('Distribución de la masa corporal (body_mass_g)')
plt.xlabel('Masa corporal (g)')
plt.ylabel('Frecuencia absoluta')
plt.legend()
plt.tight_layout()
plt.show()

# %%
plt.figure(figsize=(8, 5))
sns.histplot(data=df, x='body_mass_g', bins=10, kde=True, stat='density', color='steelblue', edgecolor='black')
plt.title('Histograma con stat="density"')
plt.xlabel('Masa corporal (g)')
plt.ylabel('Densidad')
plt.tight_layout()
plt.show()

# %% [markdown]
# Con `stat='density'` el eje Y deja de contar observaciones y pasa a medir **densidad**: la altura de cada barra se
# normaliza para que el **área total del histograma (y bajo la curva KDE) sea igual a 1**, como en una función de densidad.

# %% [markdown]
# ### Ejercicio 4.2: KDE y diagnóstico de modalidad

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
sns.kdeplot(data=df, x='body_mass_g', fill=True, ax=axes[0])
sns.kdeplot(data=df, x='flipper_length_mm', fill=True, ax=axes[1])
axes[0].axvline(df['body_mass_g'].mean(), color='red', linestyle='--', linewidth=1.5)
axes[0].axvline(df['body_mass_g'].median(), color='darkorange', linestyle='-', linewidth=1.5)
axes[1].axvline(df['flipper_length_mm'].mean(), color='red', linestyle='--', linewidth=1.5)
axes[1].axvline(df['flipper_length_mm'].median(), color='darkorange', linestyle='-', linewidth=1.5)
plt.tight_layout()
plt.show()

# %% [markdown]
# **Ventaja del KDE:** no depende de la elección arbitraria de `bins` (ni de su origen) y ofrece una curva suave
# comparable entre variables. La variable que muestra claramente una distribución **bimodal** es `flipper_length_mm`
# (dos picos: Adelie/Chinstrap frente a Gentoo).

# %% [markdown]
# ### Ejercicio 4.3: Boxplots con media marcada y detección de outliers (1,5·IQR)

# %%
plt.figure(figsize=(6, 5))
sns.boxplot(
    data=df,
    y='body_mass_g',
    width=0.35,
    color='steelblue',
    showmeans=True,
    meanprops={'marker': 'o', 'markerfacecolor': 'white', 'markeredgecolor': 'crimson', 'markersize': 7}
)
plt.title('Diagrama de caja (Boxplot) de body_mass_g')
plt.ylabel('Masa corporal (g)')
plt.grid(axis='y', linestyle='--', alpha=0.5)
plt.tight_layout()
plt.show()

# %%
# Boxplots de las restantes variables continuas y regla de Tukey
fig, axes = plt.subplots(1, 3, figsize=(14, 4))
for ax, col in zip(axes, ['bill_length_mm', 'bill_depth_mm', 'flipper_length_mm']):
    sns.boxplot(data=df, y=col, ax=ax, width=0.35, color='steelblue', showmeans=True,
                meanprops={'marker': 'o', 'markerfacecolor': 'white', 'markeredgecolor': 'crimson'})
    ax.set_title(col)
plt.tight_layout()
plt.show()

for col in cols_num:
    s = df[col].dropna()
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    iqr = q3 - q1
    lim_inf, lim_sup = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    outliers = s[(s < lim_inf) | (s > lim_sup)]
    print(f"{col:18s} | límites Tukey: [{lim_inf:.1f}, {lim_sup:.1f}] | outliers: {len(outliers)}")

# %% [markdown]
# **Reflexión:** analizar cada variable por separado evita errores críticos antes de modelar: la bimodalidad de
# `flipper_length_mm` y la curtosis platicúrtica global advierten de que no debemos asumir una única campana de Gauss
# sin segmentar por especie, ni aplicar escalados sensibles a extremos (`StandardScaler`) cuando haya asimetrías o
# atípicos, donde `RobustScaler` preserva mejor la estructura central.
