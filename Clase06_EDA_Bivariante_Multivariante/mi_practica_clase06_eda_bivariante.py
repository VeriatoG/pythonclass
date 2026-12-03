# %% [markdown]
# # Sesión 06 — EDA Bivariante y Multivariante (Palmer Penguins)
# Métricas de asociación (V de Cramér, Eta cuadrado), correlaciones, paradoja de Simpson y VIF.

# %% [markdown]
# ## 01 · Preparación del entorno y auditoría bivariante
# ### Ejercicio 1.1: Carga, tipado categórico y auditoría de pares válidos

# %%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from IPython.display import display
from palmerpenguins import load_penguins

# 1. Carga y copia explícita para preservar el dataset original
penguins = load_penguins()
df = penguins.copy()

# 2. Conversión vectorizada de variables cualitativas a 'category'
cols_cat = ['species', 'island', 'sex']
df[cols_cat] = df[cols_cat].astype('category')

# 3. Copia limpia sin valores NaN para análisis multivariantes
df_clean = df.dropna().copy()

print(f"Dimensiones df original: {df.shape} | NaN totales: {df.isna().sum().sum()}")
print(f"Dimensiones df_clean : {df_clean.shape} | NaN totales: {df_clean.isna().sum().sum()}")

# %% [markdown]
# ## 02 · EDA bivariante de dos variables categóricas
# ### Ejercicio 2.1: Tablas de contingencia simples y multivariantes

# %%
# (a) Tabla de contingencia absoluta con marginales
ct_abs = pd.crosstab(df['species'], df['island'], margins=True, margins_name='Total')
print("--- Tabla de Contingencia Absoluta ---")
print(ct_abs)

# (b) Tabla multivariante jerárquica (3 variables categóricas)
ct_3vars = pd.crosstab(index=[df['species'], df['island']], columns=df['sex'], margins=True,
                       margins_name='Total')
print("\n--- Tabla Multivariante [species, island] x sex ---")
print(ct_3vars)

# %% [markdown]
# ### Ejercicio 2.2: Tablas de contingencia porcentuales

# %%
# (c) Porcentajes sobre el total global (toda la tabla suma 100%)
ct_all = (pd.crosstab(df['species'], df['island'], normalize='all', margins=True,
                      margins_name='Total') * 100).round(2)
# (d) Porcentajes por fila / especie (cada fila suma 100% en horizontal)
ct_index = (pd.crosstab(df['species'], df['island'], normalize='index', margins=True,
                        margins_name='Total') * 100).round(2)
# (e) Porcentajes por columna / isla (cada columna suma 100% en vertical)
ct_columns = (pd.crosstab(df['species'], df['island'], normalize='columns', margins=True,
                          margins_name='Total') * 100).round(2)
for nombre, t in [("ALL", ct_all), ("INDEX", ct_index), ("COLUMNS", ct_columns)]:
    print(f"--- normalize='{nombre.lower()}' ---")
    print(t, "\n")

# %% [markdown]
# ### Ejercicio 2.3: Barras apiladas (stacked) y porcentuales (fill)

# %%
ct_isl_sp = pd.crosstab(df['island'], df['species'])

# (a) Barras apiladas absolutas (stacked)
ct_isl_sp.plot(kind='bar', stacked=True, figsize=(7.5, 4.5), color=['#2B6CB0', '#E07A5F', '#2A9D8F'], edgecolor='black')
plt.title('Barras apiladas: Distribución de especies por isla')
plt.xlabel('Isla de muestreo (island)'); plt.ylabel('Frecuencia absoluta (nº pingüinos)')
plt.xticks(rotation=0); plt.tight_layout(); plt.show()

# (b) Barras apiladas al 100% (fill)
ct_pct = ct_isl_sp.div(ct_isl_sp.sum(axis=1), axis=0) * 100
ct_pct.plot(kind='bar', stacked=True, figsize=(7.5, 4.5), color=['#2B6CB0', '#E07A5F', '#2A9D8F'], edgecolor='black')
plt.title('Barras apiladas al 100% (Fill): Proporción de especies por isla')
plt.xlabel('Isla de muestreo (island)'); plt.ylabel('Porcentaje acumulado (%)')
plt.xticks(rotation=0); plt.tight_layout(); plt.show()

# %% [markdown]
# ### Ejercicio 2.4: Intensidad de asociación mediante V de Cramér

# %%
from scipy.stats.contingency import association

# 1. Tablas de contingencia sin marginales (requeridas por association)
ct_sp_isl = pd.crosstab(df['species'], df['island'])
ct_sp_sex = pd.crosstab(df['species'], df['sex'])

# 2. V de Cramér (métrica descriptiva entre 0 y 1)
v_sp_isl = association(ct_sp_isl, method='cramer')
v_sp_sex = association(ct_sp_sex, method='cramer')

print(f"V de Cramér (species x island) = {v_sp_isl:.4f}")
print(f"V de Cramér (species x sex)    = {v_sp_sex:.4f}")

# %% [markdown]
# **Interpretación:** Chinstrap (100 % en Dream) y Gentoo (100 % en Biscoe) son endémicas de una sola isla; Adelie
# se reparte entre las tres. V ≈ 0,66 entre species e island → asociación estructural fuerte (V ≥ 0,50);
# V ≈ 0,02 entre species y sex → ausencia de asociación (balance 50/50 de sexos).

# %% [markdown]
# ## 03 · EDA bivariante: categórica × cuantitativa
# ### Ejercicio 3.1: Tabla comparativa de métricas por grupo (groupby + agg)

# %%
# 1. Tabla comparativa por especie (sobre df para auditar también los NaN)
resumen_especie = (
    df.groupby("species", observed=True)["body_mass_g"]
    .agg(
        n="count",
        NaN=lambda s: s.isna().sum(),
        mean="mean",
        median="median",
        std="std",
        IQR=lambda s: s.quantile(0.75) - s.quantile(0.25),
    )
    .round(2)
)
print(resumen_especie)

# 2. Tabla comparativa por especie y sexo (sobre df_clean)
resumen_esp_sex = (
    df_clean.groupby(["species", "sex"], observed=True)["body_mass_g"]
    .agg(n="count", mean="mean", median="median", std="std", IQR=lambda s: s.quantile(0.75) - s.quantile(0.25))
    .round(2)
)
print(resumen_esp_sex)

# %% [markdown]
# ### Ejercicio 3.2: Comparación visual mediante boxplots por grupo

# %%
# Boxplot comparativo por especie con marcador de media
plt.figure(figsize=(7.5, 4.6))
sns.boxplot(data=df, x='species', y='body_mass_g', hue='species', palette='Set2', width=0.45, showmeans=True,
            meanprops={'marker': 'o', 'markerfacecolor': 'white', 'markeredgecolor': 'crimson', 'markersize': 7},
            legend=False)
plt.title('Distribución de masa corporal (body_mass_g) por especie')
plt.xlabel('Especie'); plt.ylabel('Masa corporal (g)'); plt.grid(axis='y', linestyle='--', alpha=0.45)
plt.tight_layout(); plt.show()

# %%
# Boxplot desagregado por especie y sexo (hue='sex')
plt.figure(figsize=(8.2, 4.8))
sns.boxplot(data=df_clean, x='species', y='body_mass_g', hue='sex', palette=['#4EA8DE', '#F4A261'],
            width=0.55, showmeans=True,
            meanprops={'marker': 'o', 'markerfacecolor': 'white', 'markeredgecolor': 'crimson', 'markersize': 6})
plt.title('Masa corporal por especie y sexo (Dimorfismo sexual)')
plt.xlabel('Especie'); plt.ylabel('Masa corporal (g)'); plt.grid(axis='y', linestyle='--', alpha=0.45)
plt.tight_layout(); plt.show()

# %% [markdown]
# ### Ejercicio 3.3: Proporción de varianza explicada — Eta cuadrado (η²)

# %%
def calcular_eta_cuadrado(df_in, col_cat, col_num):
    sub = df_in[[col_cat, col_num]].dropna()
    media_global = sub[col_num].mean()
    ss_total = ((sub[col_num] - media_global) ** 2).sum()
    ss_entre = sum(
        len(grupo) * (grupo[col_num].mean() - media_global) ** 2
        for _, grupo in sub.groupby(col_cat, observed=True)
    )
    return ss_entre / ss_total

eta2_species = calcular_eta_cuadrado(df, 'species', 'body_mass_g')
eta2_island = calcular_eta_cuadrado(df, 'island', 'body_mass_g')

print(f"Eta cuadrado (species -> body_mass_g) = {eta2_species:.4f} ({eta2_species*100:.1f}% varianza explicada)")
print(f"Eta cuadrado (island  -> body_mass_g) = {eta2_island:.4f} ({eta2_island*100:.1f}% varianza explicada)")

# %% [markdown]
# **Hallazgos:** los machos superan a las hembras en masa media en todas las especies (dimorfismo sexual
# consistente). `species` explica ≈ 67 % de la variabilidad de la masa (η² fuerte ≥ 0,14); `island` ≈ 39 %,
# únicamente por arrastre de la segregación geográfica de Gentoo en Biscoe.

# %% [markdown]
# ## 04 · EDA bivariante: dos variables continuas
# ### Ejercicios 4.1 y 4.2: Matriz de correlación de Pearson, heatmap y scatterplot

# %%
cols_num = ['bill_length_mm', 'bill_depth_mm', 'flipper_length_mm', 'body_mass_g']
matriz_correlacion = df[cols_num].corr(method='pearson')

plt.figure(figsize=(7.2, 5.2))
sns.heatmap(matriz_correlacion, annot=True, cmap='coolwarm', fmt='.2f', linewidths=0.8, vmin=-1, vmax=1)
plt.title('Mapa de calor: Matriz de correlación (Pearson)')
plt.xticks(rotation=45, ha='right'); plt.yticks(rotation=0); plt.tight_layout(); plt.show()

# %%
par_principal = df[['flipper_length_mm', 'body_mass_g']].dropna()
r1 = par_principal['flipper_length_mm'].corr(par_principal['body_mass_g'], method='pearson')
print(f"flipper vs body_mass -> r = {r1:.4f} | R^2 = {r1**2:.4f} ({r1**2*100:.1f}% varianza explicada)")

plt.figure(figsize=(8, 5.2))
sns.regplot(data=par_principal, x='flipper_length_mm', y='body_mass_g', ci=None,
            scatter_kws={'color': '#2563EB', 'edgecolor': 'black', 'alpha': 0.65, 's': 45},
            line_kws={'color': '#DC2626', 'linewidth': 2, 'label': f'Tendencia lineal (r = {r1:.2f}, R² = {r1**2:.2f})'})
plt.title(f'Longitud de Aleta vs. Masa Corporal (r = {r1:.4f}, R² = {r1**2:.4f})')
plt.legend(loc='upper left'); plt.grid(True, linestyle='--', alpha=0.4); plt.tight_layout(); plt.show()

# %% [markdown]
# ### Ejercicio 4.3: Pearson (r) vs. Spearman (rho) e impacto de variables discretas

# %%
cols_num_year = ['bill_length_mm', 'bill_depth_mm', 'flipper_length_mm', 'body_mass_g', 'year']
corr_pearson = df[cols_num_year].corr(method='pearson')
corr_spearman = df[cols_num_year].corr(method='spearman')

fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
sns.heatmap(corr_pearson, annot=True, cmap='coolwarm', fmt='.2f', vmin=-1, vmax=1, ax=axes[0], linewidths=0.6)
axes[0].set_title('Correlación Lineal de Pearson (r)', fontweight='bold')
sns.heatmap(corr_spearman, annot=True, cmap='coolwarm', fmt='.2f', vmin=-1, vmax=1, ax=axes[1], linewidths=0.6)
axes[1].set_title('Correlación Monótona de Spearman (rho)', fontweight='bold')
plt.tight_layout(); plt.show()

# %%
rho_bio = df['flipper_length_mm'].corr(df['body_mass_g'], method='spearman')
rho_year = df['year'].corr(df['body_mass_g'], method='spearman')
print(f"flipper vs body_mass (Spearman) -> rho = {rho_bio:.4f}")
print(f"year vs body_mass (Spearman)    -> rho = {rho_year:.4f} (relación nula)")

# %% [markdown]
# ## 05 · EDA multivariante: colinealidad, paradoja de Simpson y VIF
# ### Ejercicios 5.1, 5.2 y 5.3: Pairplot numérico y por especie

# %%
df_num = df[cols_num].dropna().copy()
df_multi = df_clean.drop(columns=['year'], errors='ignore').copy()

# Pairplot multivariante con variable explicativa categórica
g = sns.pairplot(df_multi, hue='species', diag_kind='kde', corner=True, palette='Set1',
                 plot_kws={'alpha': 0.72, 'edgecolor': 'black', 'linewidth': 0.4})
g.figure.suptitle('EDA Multivariante: Colinealidad y Separación por Especie', y=1.02, fontweight='bold')
plt.show()

# %% [markdown]
# ### Ejercicio 5.4: Paradoja de Simpson y VIF numérico

# %%
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor

# Parte (A): Paradoja de Simpson (bill_depth_mm vs. body_mass_g)
r_global = df_clean['bill_depth_mm'].corr(df_clean['body_mass_g'], method='pearson')
plt.figure(figsize=(9.2, 5.8))
sns.scatterplot(data=df_clean, x='bill_depth_mm', y='body_mass_g', hue='species', size='flipper_length_mm',
                palette='Set1', sizes=(30, 220), alpha=0.78, edgecolor='black', linewidth=0.5)

for especie, color in zip(df_clean['species'].cat.categories, sns.color_palette('Set1', 3)):
    sub = df_clean[df_clean['species'] == especie]
    r_esp = sub['bill_depth_mm'].corr(sub['body_mass_g'], method='pearson')
    sns.regplot(data=sub, x='bill_depth_mm', y='body_mass_g', scatter=False, ci=None, color=color,
                line_kws={'linestyle': '--', 'linewidth': 1.8, 'label': f'Tendencia {especie} (r = {r_esp:+.2f})'})
plt.title(f'Paradoja de Simpson: Global r = {r_global:.2f} vs. Correlación positiva intra-especie', fontweight='bold')
plt.xlabel('Profundidad del pico (bill_depth_mm)')
plt.ylabel('Masa corporal (g)')
plt.legend(bbox_to_anchor=(1.02, 1), loc='upper left'); plt.grid(True, linestyle='--', alpha=0.4)
plt.tight_layout(); plt.show()

# %%
# Parte (B): VIF puramente numérico
X_vif = sm.add_constant(df_num[['bill_length_mm', 'bill_depth_mm', 'flipper_length_mm']])
tabla_vif = pd.DataFrame({
    'Variable': X_vif.columns,
    'VIF': [variance_inflation_factor(X_vif.values, i) for i in range(X_vif.shape[1])]
})
print("--- VIF Solo Variables Numéricas ---")
print(tabla_vif[tabla_vif['Variable'] != 'const'].round(2).to_string(index=False))

# %% [markdown]
# ### Ejercicio 5.5: Auditoría VIF tras codificación One-Hot (pd.get_dummies)

# %%
# 1. Matriz predictora mixta (Numéricas + One-Hot)
X_mix = pd.get_dummies(
    df_clean[['bill_length_mm', 'bill_depth_mm', 'flipper_length_mm', 'species']],
    columns=['species'],
    drop_first=True,
    dtype=int
)
X_mix_const = sm.add_constant(X_mix)

# 2. VIF global
tabla_vif_full = pd.DataFrame({
    'Variable': X_mix_const.columns,
    'VIF': [variance_inflation_factor(X_mix_const.values, i) for i in range(X_mix_const.shape[1])]
})
print("--- VIF con Codificación One-Hot de Especie ---")
print(tabla_vif_full[tabla_vif_full['Variable'] != 'const'].round(2).to_string(index=False))

# %% [markdown]
# **Conclusiones:** (1) Paradoja de Simpson: al cruzar `bill_depth_mm` con `body_mass_g` sin segmentar, la
# correlación global es negativa (≈ −0,47) pero dentro de cada especie es positiva (Adelie ≈ +0,58,
# Chinstrap ≈ +0,60, Gentoo ≈ +0,72). (2) Al añadir las dummies de `species` el VIF supera el umbral crítico
# de 5 (species_Gentoo ≈ 15), porque la especie explica gran parte de la morfología → conviene regularización
# (Ridge/Lasso) o selección de variables.
