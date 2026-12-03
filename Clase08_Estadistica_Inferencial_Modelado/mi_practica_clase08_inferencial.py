# %% [markdown]
# # Sesión 08 — Estadística Inferencial, Contrastes y Preparación para Modelado
# Datasets: Palmer Penguins, Wine Quality (UCI) y NYC Flights (`nycflights13`).
# Librerías: pandas, numpy, scipy, statsmodels, scikit-learn.

# %% [markdown]
# ## 00 · Carga de datos

# %%
import numpy as np
import pandas as pd
import scipy.stats as stats
import statsmodels.api as sm
from IPython.display import display
from palmerpenguins import load_penguins
from nycflights13 import flights, planes

# Wine Quality (blancos). Se guarda una copia local en la carpeta (caché) para poder trabajar sin conexión.
import os
url_wine = "https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-white.csv"
cache_wine = "winequality-white.csv"
if os.path.exists(cache_wine):
    datawine = pd.read_csv(cache_wine, sep=';')
else:
    datawine = pd.read_csv(url_wine, sep=';')
    datawine.to_csv(cache_wine, sep=';', index=False)
print(datawine.shape, flights.shape, planes.shape)

# %% [markdown]
# ## 01 · Estimación puntual e intervalos de confianza (IC 95 %)
# ### Ejercicio 1.1: IC con t de Student (Wine Quality y Penguins)

# %%
# 1. Intervalo de confianza al 95% y 99% para alcohol (dataset Wine Quality)
x_bar = datawine['alcohol'].mean()
s = datawine['alcohol'].std(ddof=1)
n = len(datawine['alcohol'])
se = s / np.sqrt(n)

ic_95 = stats.t.interval(confidence=0.95, df=n-1, loc=x_bar, scale=se)
ic_99 = stats.t.interval(confidence=0.99, df=n-1, loc=x_bar, scale=se)
print(f"Wine Alcohol (n={n}) -> Media: {x_bar:.2f} | SE: {se:.4f} | IC 95%: ({ic_95[0]:.2f}, {ic_95[1]:.2f}) | IC 99%: ({ic_99[0]:.2f}, {ic_99[1]:.2f})")

# 2. Intervalos de confianza al 95% por especie en Palmer Penguins
penguins = load_penguins().dropna(subset=['body_mass_g'])
for sp, grupo in penguins.groupby('species', observed=True):
    m = grupo['body_mass_g'].mean()
    sem = stats.sem(grupo['body_mass_g'])
    ic = stats.t.interval(0.95, df=len(grupo)-1, loc=m, scale=sem)
    print(f"{sp:10s} (n={len(grupo):3d}) -> Media: {m:7.2f} g | SE: {sem:5.2f} g | IC 95%: [{ic[0]:7.2f}, {ic[1]:7.2f}]")

# %% [markdown]
# Con n = 4898 el error estándar es muy pequeño, lo que acota la media poblacional en un rango estrecho. Los IC de
# Adelie y Chinstrap se solapan; Gentoo queda completamente separado → anticipa significación en el ANOVA.

# %% [markdown]
# ### Ejercicio 1.2: Valores críticos, margen de error y amplitud

# %%
# 1. Precisión vs. confianza en Wine Quality (alcohol)
print("--- DESGLOSE DE PRECISIÓN Y AMPLITUD (Wine Quality: alcohol) ---")
for conf in [0.95, 0.99]:
    alpha = 1 - conf
    t_crit = stats.t.ppf(1 - alpha/2, df=n-1)
    margen_error = t_crit * se
    lim_inf, lim_sup = x_bar - margen_error, x_bar + margen_error
    amplitud = lim_sup - lim_inf  # Equivalente a 2 * margen_error
    print(f"Confianza {int(conf*100)}% -> t_crit = {t_crit:.4f} | ME = ±{margen_error:.4f} | "
          f"IC: ({lim_inf:.4f}, {lim_sup:.4f}) | Amplitud = {amplitud:.4f}")

# 2. Efecto del tamaño muestral (n) en la amplitud (Penguins: body_mass_g al 95%)
print("\n--- EFECTO DEL TAMAÑO MUESTRAL EN LA AMPLITUD (Penguins: IC 95%) ---")
for sp, grupo in penguins.groupby('species', observed=True):
    n_sp = len(grupo)
    m = grupo['body_mass_g'].mean()
    sem = stats.sem(grupo['body_mass_g'])
    t_crit = stats.t.ppf(0.975, df=n_sp-1)
    me = t_crit * sem
    amplitud = 2 * me
    print(f"{sp:10s} (n={n_sp:3d}) -> t_crit = {t_crit:.4f} | SE = {sem:5.2f} g | ME = ±{me:6.2f} g | Amplitud = {amplitud:6.2f} g")

# %% [markdown]
# Subir la confianza de 95 % a 99 % aumenta `t_crit` y, con él, el margen de error y la amplitud del intervalo
# (menos precisión). Un tamaño muestral menor (Chinstrap, n = 68) eleva `t_crit` y el SE, ensanchando el IC.

# %% [markdown]
# ## 02 · Contrastes de normalidad y bondad de ajuste
# ### Ejercicio 2.1: Shapiro-Wilk vs. Lilliefors

# %%
from scipy.stats import shapiro

# 1. Test de Lilliefors para muestras grandes (Wine Quality, n = 4898)
stat_lil, p_lil = sm.stats.lilliefors(datawine['alcohol'], dist='norm')
print(f"Lilliefors (Wine alcohol) -> Estadístico: {stat_lil:.4f} | p-valor: {p_lil:.4e}")

# 2. Test de Shapiro-Wilk por especie en Palmer Penguins
for sp, grupo in penguins.groupby('species', observed=True):
    stat_sw, p_sw = shapiro(grupo['body_mass_g'])
    decision = "Normal (No rechazar H0)" if p_sw > 0.05 else "No normal (Rechazar H0)"
    print(f"Shapiro-Wilk ({sp:9s}) -> W = {stat_sw:.4f} | p-valor = {p_sw:.4f} -> {decision}")

# %% [markdown]
# **H0:** la variable sigue una distribución normal. En Wine Quality p ≤ 0,05 → se rechaza H0 (priorizar estadísticos
# robustos / tests no paramétricos). En Penguins, dentro de cada especie la distribución es mucho más simétrica que
# en el dataset agregado.

# %% [markdown]
# ## 03 · Contraste de independencia para variables categóricas (Chi-cuadrado)
# ### Ejercicio 3.1: Chi-cuadrado de independencia y tamaño del efecto (V de Cramér)

# %%
from scipy.stats import chi2_contingency
from scipy.stats.contingency import association

# (a) Caso NYC Flights (planes): manufacturer vs engine
ct_nyc = pd.crosstab(planes['manufacturer'], planes['engine'])
chi2_nyc, p_nyc, dof_nyc, exp_nyc = chi2_contingency(ct_nyc)
v_nyc = association(ct_nyc, method='cramer')
pct_bajo_5_nyc = (exp_nyc < 5).mean() * 100
print(f'=== NYC Flights (planes): manufacturer vs engine (n={len(planes)}) ===')
print(f'Chi2 = {chi2_nyc:.2f} | dof = {dof_nyc} | p-val = {p_nyc:.2e} | V Cramér = {v_nyc:.4f}')
print(f'Celdas con frecuencia esperada < 5: {pct_bajo_5_nyc:.1f}%')

# (b) Palmer Penguins: species vs island y species vs sex
df_p = load_penguins()
for col_b in ['island', 'sex']:
    ct = pd.crosstab(df_p['species'], df_p[col_b])
    chi2, p_val, dof, expected = chi2_contingency(ct)
    v_cramer = association(ct, method='cramer')
    pct_bajo_5 = (expected < 5).mean() * 100
    print(f'\n=== Palmer Penguins: species vs {col_b} ===')
    print(f'Chi2 = {chi2:.2f} | dof = {dof} | p-val = {p_val:.2e} | V Cramér = {v_cramer:.4f}')
    print(f'Frecuencias esperadas (celdas < 5: {pct_bajo_5:.1f}%):')
    print(pd.DataFrame(expected, index=ct.index, columns=ct.columns).round(2))

# %% [markdown]
# **Doble diagnóstico (significación + magnitud):** species vs island → p < 0,05 y V ≈ 0,66 (dependencia fuerte).
# species vs sex → p > 0,05 y V ≈ 0,02 (independencia). En NYC Flights más del 20 % de celdas esperadas son < 5 (por los
# fabricantes minoritarios), por lo que convendría agruparlos en "Otros" o usar el test exacto de Fisher.

# %% [markdown]
# ## 04 · Comparación de grupos: t-test, ANOVA y alternativas no paramétricas
# ### Ejercicio 4.1: 2 grupos (t-test vs. Mann-Whitney U) y ≥ 3 grupos (ANOVA vs. Kruskal-Wallis)

# %%
df_clean = load_penguins().dropna()

# (a) 2 grupos: dimorfismo sexual en Adelie (machos vs hembras)
adelie_m = df_clean[(df_clean['species'] == 'Adelie') & (df_clean['sex'] == 'male')]['body_mass_g']
adelie_f = df_clean[(df_clean['species'] == 'Adelie') & (df_clean['sex'] == 'female')]['body_mass_g']

t_stat, p_ttest = stats.ttest_ind(adelie_m, adelie_f, equal_var=False)  # Welch
u_stat, p_mwu = stats.mannwhitneyu(adelie_m, adelie_f)
print(f"2 Grupos (Adelie M vs F) -> Welch t = {t_stat:.2f} (p={p_ttest:.2e}) | Mann-Whitney U = {u_stat:.1f} (p={p_mwu:.2e})")

# (b) 3 grupos: comparación global entre especies
g_adelie = df_clean[df_clean['species'] == 'Adelie']['body_mass_g']
g_chinstrap = df_clean[df_clean['species'] == 'Chinstrap']['body_mass_g']
g_gentoo = df_clean[df_clean['species'] == 'Gentoo']['body_mass_g']

f_stat, p_anova = stats.f_oneway(g_adelie, g_chinstrap, g_gentoo)
kw_stat, p_kw = stats.kruskal(g_adelie, g_chinstrap, g_gentoo)
print(f"3 Grupos (Especies)      -> ANOVA F = {f_stat:.2f} (p={p_anova:.2e}) | Kruskal-Wallis H = {kw_stat:.2f} (p={p_kw:.2e})")

# %% [markdown]
# `equal_var=False` (t de Welch) no asume homocedasticidad. El Mann-Whitney U confirma la diferencia entre machos y
# hembras sin asumir normalidad, y ANOVA / Kruskal-Wallis rechazan H0: al menos una especie difiere del resto
# (η² ≈ 0,67 en la Sesión 06).

# %% [markdown]
# ### Ejercicio 4.2: Escala Big Data (NYC Flights: `air_time`)

# %%
# Limpieza de valores nulos en air_time (vuelos cancelados no tienen tiempo en aire)
df_flights = flights.dropna(subset=['air_time'])

# (a) 2 grupos: United (UA) vs American Airlines (AA)
air_ua = df_flights[df_flights['carrier'] == 'UA']['air_time']
air_aa = df_flights[df_flights['carrier'] == 'AA']['air_time']
t_nyc, p_t_nyc = stats.ttest_ind(air_ua, air_aa, equal_var=False)
u_nyc, p_u_nyc = stats.mannwhitneyu(air_ua, air_aa)
print(f'2 Grupos (UA n={len(air_ua)} vs AA n={len(air_aa)}) -> Medias: {air_ua.mean():.1f} vs {air_aa.mean():.1f} min')
print(f'   Welch t = {t_nyc:.2f} (p = {p_t_nyc:.2e}) | Mann-Whitney U = {u_nyc:.1f} (p = {p_u_nyc:.2e})')

# (b) 3 grupos: tiempo en aire según aeropuerto de origen (JFK, LGA, EWR)
grupos_origen = [df_flights[df_flights['origin'] == orig]['air_time'] for orig in ['JFK', 'LGA', 'EWR']]
f_nyc, p_f_nyc = stats.f_oneway(*grupos_origen)
kw_nyc, p_kw_nyc = stats.kruskal(*grupos_origen)

# Cálculo de Eta cuadrado (eta^2 = SS_entre / SS_total)
media_global = df_flights['air_time'].mean()
ss_total = ((df_flights['air_time'] - media_global) ** 2).sum()
ss_entre = sum(len(g) * ((g.mean() - media_global) ** 2) for g in grupos_origen)
eta_sq = ss_entre / ss_total
print(f'3 Grupos (JFK, LGA, EWR) -> ANOVA F = {f_nyc:.2f} (p = {p_f_nyc:.2e}) | Kruskal H = {kw_nyc:.2f} (p = {p_kw_nyc:.2e})')
print(f'   Tamaño del efecto: Eta cuadrado (eta2) = {eta_sq:.4f} ({eta_sq*100:.2f}% de varianza explicada)')

# %% [markdown]
# ## 05 · Correlación inferencial (Pearson y Spearman) y trampa del n grande
# ### Ejercicio 5.1: Significación estadística vs. relevancia práctica

# %%
from scipy.stats import pearsonr, spearmanr

r_p, p_p = pearsonr(df_clean['flipper_length_mm'], df_clean['body_mass_g'])
r_s, p_s = spearmanr(df_clean['flipper_length_mm'], df_clean['body_mass_g'])
print(f"Aleta vs Masa -> Pearson r = {r_p:.4f} (p = {p_p:.2e}) | Spearman rho = {r_s:.4f} (p = {p_s:.2e})")

r_yr, p_yr = spearmanr(df_clean['year'], df_clean['body_mass_g'])
print(f"Año vs Masa   -> Spearman rho = {r_yr:.4f} (p = {p_yr:.4f})")

# %% [markdown]
# Hay una correlación positiva y fuerte entre aleta y masa; entre el año de muestreo y la masa no hay relación real
# (la pequeña correlación se debe al azar muestral). Un p-valor ≈ 0,0 se reporta como p < 0,001.

# %% [markdown]
# ### Ejercicio 5.2: La trampa del "n grande" (NYC Flights: retrasos)

# %%
df_delays = flights.dropna(subset=['dep_delay', 'arr_delay', 'distance'])
print(f'Registros analizados en NYC Flights: n = {len(df_delays):,}')

# (a) Relación fuerte y directa: dep_delay vs arr_delay
r_del, p_r_del = pearsonr(df_delays['dep_delay'], df_delays['arr_delay'])
rho_del, p_s_del = spearmanr(df_delays['dep_delay'], df_delays['arr_delay'])
print(f'dep_delay vs arr_delay -> Pearson r = {r_del:.4f} (R² = {r_del**2:.4f}, p = {p_r_del:.2e}) | Spearman rho = {rho_del:.4f}')

# (b) La trampa del n grande: distance vs dep_delay
r_dist, p_r_dist = pearsonr(df_delays['distance'], df_delays['dep_delay'])
rho_dist, p_s_dist = spearmanr(df_delays['distance'], df_delays['dep_delay'])
print(f'distance vs dep_delay  -> Pearson r = {r_dist:.4f} (R² = {r_dist**2:.4f}, p = {p_r_dist:.2e}) | Spearman rho = {rho_dist:.4f} (p = {p_s_dist:.2e})')

# %% [markdown]
# Con n ≈ 327 000 una correlación casi nula (r ≈ −0,02) da p < 0,05, pero R² ≈ 0,0005: estadísticamente significativa
# y operativamente irrelevante. Nunca decidas solo por el p-valor: evalúa siempre R², V de Cramér o η².

# %% [markdown]
# ## 06 · Preprocesamiento para modelado (Train/Test Split, StandardScaler, OneHotEncoder, Pipeline)
# Objetivo: predecir la masa corporal (`body_mass_g`) de los pingüinos.

# %%
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

X = df_clean.drop(columns=['body_mass_g'])
y = df_clean['body_mass_g']

# Train/Test Split 70/30
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.30, random_state=42)
print("Train:", X_train.shape, "| Test:", X_test.shape)

# %%
cols_num = ['bill_length_mm', 'bill_depth_mm', 'flipper_length_mm']
cols_cat = ['species', 'island', 'sex']

preprocesador = ColumnTransformer([
    ('num', StandardScaler(), cols_num),
    ('cat', OneHotEncoder(drop='first', handle_unknown='ignore'), cols_cat),
])

modelo = Pipeline([
    ('prep', preprocesador),
    ('reg', LinearRegression()),
])
# Ajuste SOLO con train (evita fuga de datos / data leakage)
modelo.fit(X_train, y_train)
pred = modelo.predict(X_test)
print(f"R² test = {r2_score(y_test, pred):.4f} | RMSE test = {np.sqrt(mean_squared_error(y_test, pred)):.2f} g")

# %% [markdown]
# El escalado es obligatorio en k-NN/SVM/regresión regularizada; los árboles son robustos a la escala. El `Pipeline`
# garantiza que el escalador y el codificador se ajusten únicamente con los datos de entrenamiento.
