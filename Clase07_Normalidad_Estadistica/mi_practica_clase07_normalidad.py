# %% [markdown]
# # Sesión 07 — Normalidad Estadística
# Diagnóstico gráfico (histograma, boxplot, QQ-plot), tests de normalidad y transformaciones. Dataset: Wine (scikit-learn, n = 178).

# %% [markdown]
# ## 00 · Preparación del entorno y carga del dataset

# %%
import numpy as np
import pandas as pd
import scipy.stats as stats
import statsmodels.api as sm
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_wine
from sklearn.preprocessing import PowerTransformer

# Carga del dataset wine (n = 178 observaciones, 13 variables cuantitativas continuas)
wine = load_wine(as_frame=True).frame
print(f"Dimensiones del dataset: {wine.shape}")

# %% [markdown]
# ## 01 · Actividad 1: Exploración descriptiva y diagnóstico gráfico integral
# Variables: `alcalinity_of_ash` y `color_intensity`. Estadísticos + histograma/KDE + boxplot + QQ-plot.

# %%
variables = ['alcalinity_of_ash', 'color_intensity']
for col in variables:
    s = wine[col]
    modas = s.mode().tolist()  # Devuelve lista por si existen empates multimodales
    print(f"=== {col} ===")
    print(f"Media: {s.mean():.4f} | Mediana: {s.median():.4f} | Moda(s): {modas} | Desv. Típica: {s.std():.4f}")
    print(f"Asimetría (Skewness): {stats.skew(s):+.4f} | Curtosis (exceso): {stats.kurtosis(s):+.4f}\n")

fig, axes = plt.subplots(2, 3, figsize=(13.5, 6.8))
for i, col in enumerate(variables):
    color_plot = '#1E4E8C' if i == 0 else '#D97706'
    # 1. Histograma + KDE
    sns.histplot(wine[col], kde=True, ax=axes[i, 0], color=color_plot)
    axes[i, 0].set_title(f'Histograma y Densidad: {col}')
    # 2. Boxplot horizontal (detección de asimetría y outliers)
    sns.boxplot(x=wine[col], ax=axes[i, 1], color=color_plot, width=0.4)
    axes[i, 1].set_title(f'Boxplot: {col}')
    # 3. QQ-Plot frente a distribución normal
    stats.probplot(wine[col], dist="norm", plot=axes[i, 2])
    axes[i, 2].set_title(f'QQ-Plot: {col}')

plt.tight_layout()
plt.show()

# %% [markdown]
# **Interpretación:** `alcalinity_of_ash` tiene media ≈ mediana, asimetría próxima a 0 y puntos alineados en el
# QQ-plot → se ajusta a una normal. `color_intensity` tiene media > mediana, asimetría ≈ +0,86, atípicos superiores y
# curvatura en los extremos del QQ-plot → se descarta visualmente la normalidad.

# %% [markdown]
# ## 02 · Actividad 2: Contrastes formales de normalidad (Shapiro-Wilk y Lilliefors)

# %%
# 1. Contrastes en la muestra completa (n = 178 > 50)
for col in ['alcalinity_of_ash', 'color_intensity']:
    sw_stat, sw_p = stats.shapiro(wine[col])
    lf_stat, lf_p = sm.stats.lilliefors(wine[col], dist='norm')
    print(f"{col}:")
    print(f"  Shapiro-Wilk -> W = {sw_stat:.4f}, p-value = {sw_p:.4f}")
    print(f"  Lilliefors   -> D = {lf_stat:.4f}, p-value = {lf_p:.4f}\n")

# 2. Contraste en submuestra pequeña (target == 2, n = 48 < 50)
sub_alcohol = wine[wine['target'] == 2]['alcohol']
sw_sub_stat, sw_sub_p = stats.shapiro(sub_alcohol)
print(f"Alcohol (clase 2, n={len(sub_alcohol)}): W = {sw_sub_stat:.4f}, p-value = {sw_sub_p:.4f}")

# %% [markdown]
# **Decisión (α = 0,05):** `alcalinity_of_ash` no rechaza normalidad; `color_intensity` sí la rechaza; `alcohol` en la
# clase 2 (n = 48) es normal según Shapiro-Wilk. En Big Data cualquier test formal rechaza ante desviaciones
# mínimas, por lo que conviene priorizar QQ-plot y asimetría/curtosis frente al p-valor aislado.

# %% [markdown]
# ## 03 · Actividad 3: Transformación de variables asimétricas (clásicas, Box-Cox y Yeo-Johnson)

# %%
# Transformación Box-Cox óptima (estima lambda automáticamente para valores > 0)
color_boxcox, lambda_opt = stats.boxcox(wine['color_intensity'])
print(f"Parámetro lambda óptimo de Box-Cox: {lambda_opt:.4f}")

# Transformación Yeo-Johnson óptima (admite positivos, ceros y negativos)
color_yj, lambda_yj = stats.yeojohnson(wine['color_intensity'])
print(f"Parámetro lambda óptimo de Yeo-Johnson: {lambda_yj:.4f}\n")

transformaciones = {
    'Original (sin transformar)': wine['color_intensity'],
    'Raíz cuadrada: sqrt(x)': np.sqrt(wine['color_intensity']),
    'Logaritmo natural: ln(x)': np.log(wine['color_intensity']),
    'Inversa: 1/x': 1 / wine['color_intensity'],
    f'Box-Cox (lambda={lambda_opt:.2f})': pd.Series(color_boxcox),
    f'Yeo-Johnson (lambda={lambda_yj:.2f})': pd.Series(color_yj),
}

for nombre, serie_t in transformaciones.items():
    skew_t = stats.skew(serie_t)
    sw_p = stats.shapiro(serie_t).pvalue
    lf_p = sm.stats.lilliefors(serie_t, dist='norm')[1]
    print(f"{nombre:32s} | Skew: {skew_t:+.4f} | p-SW: {sw_p:.4f} | p-LF: {lf_p:.4f}")

# %% [markdown]
# **Conclusión:** el logaritmo natural reduce la asimetría de +0,86 a ≈ −0,08 y eleva los p-valores por encima de 0,05;
# Box-Cox (λ ≈ +0,07) y Yeo-Johnson (λ ≈ −0,10) la dejan prácticamente en 0. La raíz cuadrada es insuficiente y la
# inversa sobrecorrige. En Scikit-Learn: `PowerTransformer(method='box-cox')` (solo positivos) o `'yeo-johnson'`.

# %% [markdown]
# ## 04 · Actividad 4: Validación visual antes y después de la transformación

# %%
# 1. Preparar datos usando PowerTransformer (Yeo-Johnson)
serie_original = wine['color_intensity']
pt = PowerTransformer(method='yeo-johnson', standardize=False)
color_yj_pt = pt.fit_transform(wine[['color_intensity']]).ravel()
lambda_yj_pt = pt.lambdas_[0]
serie_transformada = pd.Series(color_yj_pt)

# 2. Figura 2x2
fig, axes = plt.subplots(2, 2, figsize=(13, 8))
fig.suptitle(f'Comparación de asimetría: Original vs. PowerTransformer Yeo-Johnson (λ = {lambda_yj_pt:.2f})',
             fontsize=13, fontweight='bold')

# --- FILA 1: ORIGINAL (asimétrica) ---
sns.histplot(serie_original, kde=True, ax=axes[0, 0], color='#D97706', bins=20)
axes[0, 0].axvline(serie_original.mean(), color='black', linestyle='--', label='Media')
axes[0, 0].axvline(serie_original.median(), color='#1E4E8C', linestyle='-', label='Mediana')
axes[0, 0].set_title(f'Original - Histograma y KDE (Skew: {stats.skew(serie_original):+.2f})')
axes[0, 0].legend()
sns.boxplot(x=serie_original, ax=axes[0, 1], color='#D97706')
axes[0, 1].set_title('Original - Boxplot (asimetría y atípicos a la derecha)')

# --- FILA 2: TRANSFORMADA (simétrica) ---
sns.histplot(serie_transformada, kde=True, ax=axes[1, 0], color='#1E4E8C', bins=20)
axes[1, 0].axvline(serie_transformada.mean(), color='black', linestyle='--', label='Media')
axes[1, 0].axvline(serie_transformada.median(), color='#D97706', linestyle='-', label='Mediana')
axes[1, 0].set_title(f'Transformada PowerTransformer - Histograma y KDE (Skew: {stats.skew(serie_transformada):+.2f})')
axes[1, 0].legend()
sns.boxplot(x=serie_transformada, ax=axes[1, 1], color='#1E4E8C')
axes[1, 1].set_title('Transformada PowerTransformer - Boxplot (distribución centrada)')

plt.tight_layout()
plt.show()

# %%
# Reversión de escala (inverse_transform) para comunicar resultados en unidades originales
recuperada = pt.inverse_transform(color_yj_pt.reshape(-1, 1)).ravel()
print("Reversión exacta:", np.allclose(recuperada, serie_original.values))

# %% [markdown]
# **Tip práctico:** tras transformar, la variable deja de medirse en sus unidades originales. Si transformas la
# variable objetivo, debes aplicar la transformación inversa (`exp(ŷ)` para logaritmos o
# `transformer.inverse_transform`) antes de calcular métricas de error reales (RMSE, MAE) o comunicar a negocio.
