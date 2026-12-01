import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

# ------------------------------------------------------------------
# 1. CONFIGURACION DE LA PAGINA
# ------------------------------------------------------------------
st.set_page_config(
    page_title="Dashboard Capital Humano y Competitividad",
    page_icon="🌍",
    layout="wide",
)

st.title("🌍 Dashboard: Capital Humano y Competitividad (Datos Sintéticos)")
st.markdown(
    "EDA interactivo sobre **capital humano** (calidad, cobertura, nivel educativo) "
    "y **competitividad** (complejidad económica, productividad, innovación) "
    "para **150 países o territorios**. Los datos se generan de forma aleatoria pero reproducible."
)

# ------------------------------------------------------------------
# 2. GENERADOR DE DATOS (150 países / territorios, 10 columnas)
# ------------------------------------------------------------------
def asignar_region(pais):
    """Asigna una región aproximada según el nombre (solo para fines de visualización)."""
    prefijos = {
        "África": ("Nigeria", "Kenia", "Etiopía", "Ghana", "Egipto", "Sudáfrica",
                   "Argelia", "Tanzania", "Uganda", "Senegal", "Camerún", "Marruecos",
                   "Mozambique", "Madagascar", "Costa de Marfil", "Ruanda", "Angola",
                   "Burkina Faso", "Malí", "Malaui"),
        "América": ("México", "Brasil", "Argentina", "Colombia", "Perú", "Chile",
                    "Venezuela", "Ecuador", "Bolivia", "Paraguay", "Uruguay", "Costa Rica",
                    "Panamá", "Cuba", "República Dominicana", "Guatemala", "Honduras",
                    "Canadá", "Estados Unidos", "El Salvador", "Nicaragua", "Jamaica",
                    "Trinidad y Tobago", "Haití", "Puerto Rico"),
        "Asia": ("China", "India", "Japón", "Corea del Sur", "Indonesia", "Tailandia",
                 "Vietnam", "Filipinas", "Pakistán", "Bangladés", "Turquía", "Irán",
                 "Arabia Saudita", "Emiratos Árabes", "Israel", "Malasia", "Singapur",
                 "Kazajistán", "Uzbekistán", "Nepal", "Sri Lanka", "Camboya", "Laos",
                 "Myanmar", "Kuwait", "Qatar", "Jordania", "Líbano", "Mongolia",
                 "Afganistán", "Irak", "Siria", "Yemen"),
        "Europa": ("Alemania", "Francia", "España", "Italia", "Reino Unido",
                   "Países Bajos", "Bélgica", "Suiza", "Austria", "Suecia", "Noruega",
                   "Dinamarca", "Finlandia", "Polonia", "Portugal", "Grecia", "Chequia",
                   "Rumania", "Hungría", "Ucrania", "Irlanda", "Eslovaquia", "Bulgaria",
                   "Serbia", "Croacia", "Lituania", "Eslovenia", "Luxemburgo", "Islandia",
                   "Albania", "Moldavia", "Georgia"),
        "Oceanía": ("Australia", "Nueva Zelanda", "Fiyi", "Papúa Nueva Guinea",
                    "Samoa", "Islas Salomón"),
    }
    for region, nombres in prefijos.items():
        if pais in nombres:
            return region
    return "América" if any(p in pais for p in ("San ", "San Vicente", "Belice")) else "Asia"


@st.cache_data
def generar_datos(semilla: int, n_paises: int = 150) -> pd.DataFrame:
    """
    Genera un dataset sintético con 10 columnas y n_paises filas.

    Columnas:
      1. Pais                       -> identificador (texto)
      2. Region                     -> región geográfica (texto)
      3. Calidad_Capital_Humano     -> índice 0-100
      4. Cobertura_Educativa        -> % de población con acceso educativo
      5. Anios_Escolaridad_Promedio -> años promedio de escolaridad
      6. Habilidades_Digitales      -> índice 0-100
      7. Complejidad_Economica      -> índice (tipo ECI, reescalado 0-10)
      8. Productividad_USD          -> PIB per cápita USD
      9. Indice_Innovacion          -> índice 0-100
     10. Desempleo_Jovenes           -> % desempleo juvenil
    """
    rng = np.random.default_rng(semilla)

    paises = [
        "México", "Brasil", "Argentina", "Colombia", "Perú", "Chile", "Venezuela",
        "Ecuador", "Bolivia", "Paraguay", "Uruguay", "Costa Rica", "Panamá", "Cuba",
        "República Dominicana", "Guatemala", "Honduras", "El Salvador", "Nicaragua",
        "Canadá", "Estados Unidos", "Jamaica", "Trinidad y Tobago", "Haití", "Puerto Rico",
        "China", "India", "Japón", "Corea del Sur", "Indonesia", "Tailandia", "Vietnam",
        "Filipinas", "Pakistán", "Bangladés", "Turquía", "Irán", "Arabia Saudita",
        "Emiratos Árabes", "Israel", "Malasia", "Singapur", "Kazajistán", "Uzbekistán",
        "Nepal", "Sri Lanka", "Camboya", "Laos", "Myanmar", "Kuwait", "Qatar", "Jordania",
        "Líbano", "Mongolia", "Afganistán", "Irak", "Siria", "Yemen",
        "Alemania", "Francia", "España", "Italia", "Reino Unido", "Países Bajos",
        "Bélgica", "Suiza", "Austria", "Suecia", "Noruega", "Dinamarca", "Finlandia",
        "Polonia", "Portugal", "Grecia", "Chequia", "Rumania", "Hungría", "Ucrania",
        "Irlanda", "Eslovaquia", "Bulgaria", "Serbia", "Croacia", "Lituania",
        "Eslovenia", "Luxemburgo", "Islandia", "Albania", "Moldavia", "Georgia",
        "Nigeria", "Kenia", "Etiopía", "Ghana", "Egipto", "Sudáfrica", "Argelia",
        "Tanzania", "Uganda", "Senegal", "Camerún", "Marruecos", "Mozambique",
        "Madagascar", "Costa de Marfil", "Ruanda", "Angola", "Burkina Faso", "Malí",
        "Malaui", "Australia", "Nueva Zelanda", "Fiyi", "Papúa Nueva Guinea", "Samoa",
        "Islas Salomón",
    ][:n_paises]

    n = len(paises)

    # Factores latentes para crear correlaciones realistas entre indicadores
    desarrollo = rng.normal(0, 1, n)          # nivel de desarrollo general
    educacion = 0.7 * desarrollo + rng.normal(0, 0.7, n)
    economia = 0.6 * desarrollo + rng.normal(0, 0.8, n)

    def escalar(x, lo, hi):
        return lo + (hi - lo) * (x - x.min()) / (x.max() - x.min())

    calidad_ch = np.clip(escalar(educacion, 20, 95) + rng.normal(0, 4, n), 0, 100)
    cobertura = np.clip(escalar(educacion, 40, 100) + rng.normal(0, 3, n), 0, 100)
    anios_esc = np.clip(escalar(educacion, 3, 14) + rng.normal(0, 0.6, n), 0, 15)
    hab_dig = np.clip(0.5 * calidad_ch + 0.5 * escalar(economia, 10, 95) + rng.normal(0, 5, n), 0, 100)
    complejidad = np.clip(0.6 * escalar(economia, 0, 10) + 0.4 * escalar(educacion, 0, 10) + rng.normal(0, 0.5, n), 0, 10)
    productividad = np.exp(escalar(economia, 7.5, 11.2) + rng.normal(0, 0.35, n)).round(0)
    innovacion = np.clip(0.45 * calidad_ch + 0.55 * escalar(economia, 5, 98) + rng.normal(0, 5, n), 0, 100)
    desempleo_joven = np.clip(escalar(-desarrollo, 6, 38) + rng.normal(0, 3, n), 2, 50)

    df = pd.DataFrame({
        "Pais": paises,
        "Region": [asignar_region(p) for p in paises],
        "Calidad_Capital_Humano": calidad_ch.round(1),
        "Cobertura_Educativa": cobertura.round(1),
        "Anios_Escolaridad_Promedio": anios_esc.round(1),
        "Habilidades_Digitales": hab_dig.round(1),
        "Complejidad_Economica": complejidad.round(2),
        "Productividad_USD": productividad.astype(int),
        "Indice_Innovacion": innovacion.round(1),
        "Desempleo_Jovenes": desempleo_joven.round(1),
    })
    return df


# ------------------------------------------------------------------
# 3. BARRA LATERAL (controles)
# ------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Controles")
    semilla = st.number_input("Semilla aleatoria (reproducibilidad)",
                              min_value=0, max_value=9999, value=42, step=1)
    df = generar_datos(int(semilla))

    st.divider()
    region_sel = st.multiselect("Filtrar por región", sorted(df["Region"].unique()),
                                default=sorted(df["Region"].unique()))
    df = df[df["Region"].isin(region_sel)]

    st.divider()
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    var_x = st.selectbox("Variable eje X (dispersión)", num_cols, index=num_cols.index("Calidad_Capital_Humano"))
    var_y = st.selectbox("Variable eje Y (dispersión)", num_cols, index=num_cols.index("Productividad_USD"))

st.info(f"Mostrando **{len(df)}** países/territorios con semilla **{semilla}**. "
        f"Recuerda: los datos son **100% sintéticos**, generados solo con fines de demostración.")

# ------------------------------------------------------------------
# 4. RESUMEN Y ESTADÍSTICAS
# ------------------------------------------------------------------
st.header("📊 1. Vista general de los datos")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Países", len(df))
c2.metric("PIB per cápita promedio", f"US$ {int(df['Productividad_USD'].mean()):,}")
c3.metric("Escolaridad promedio", f"{df['Anios_Escolaridad_Promedio'].mean():.1f} años")
c4.metric("Desempleo juvenil promedio", f"{df['Desempleo_Jovenes'].mean():.1f} %")

with st.expander("🔍 Ver tabla completa"):
    st.dataframe(df, use_container_width=True)

st.subheader("Estadísticas descriptivas")
st.dataframe(df.describe().T, use_container_width=True)

# ------------------------------------------------------------------
# 5. ANÁLISIS UNIVARIANTE
# ------------------------------------------------------------------
st.header("📈 2. Análisis univariante (distribuciones)")
cols_hist = st.multiselect("Variables a graficar", num_cols,
                           default=["Calidad_Capital_Humano", "Complejidad_Economica", "Productividad_USD"])
if cols_hist:
    fig, axes = plt.subplots(1, len(cols_hist), figsize=(5 * len(cols_hist), 4))
    if len(cols_hist) == 1:
        axes = [axes]
    for ax, col in zip(axes, cols_hist):
        sns.histplot(df[col], kde=True, ax=ax, color="#4C9AFF")
        ax.set_title(col)
    st.pyplot(fig)

# ------------------------------------------------------------------
# 6. ANÁLISIS BIVARIANTE
# ------------------------------------------------------------------
st.header("🧭 3. Análisis bivariante")

st.subheader(f"Dispersión: {var_x} vs {var_y}")
fig, ax = plt.subplots(figsize=(8, 5))
for region, grupo in df.groupby("Region"):
    ax.scatter(grupo[var_x], grupo[var_y], label=region, alpha=0.75)
ax.set_xlabel(var_x)
ax.set_ylabel(var_y)
ax.legend(title="Región")
st.pyplot(fig)

st.subheader("Matriz de correlación")
fig, ax = plt.subplots(figsize=(9, 7))
sns.heatmap(df[num_cols].corr(), annot=True, fmt=".2f", cmap="RdBu_r",
            center=0, square=True, ax=ax)
st.pyplot(fig)

st.subheader("Comparación por región")
var_box = st.selectbox("Variable para boxplot", num_cols,
                       index=num_cols.index("Calidad_Capital_Humano"))
fig, ax = plt.subplots(figsize=(9, 5))
sns.boxplot(data=df, x="Region", y=var_box, ax=ax, palette="Set2")
ax.tick_params(axis="x", rotation=20)
st.pyplot(fig)

# ------------------------------------------------------------------
# 7. RANKINGS Y CONCLUSIONES
# ------------------------------------------------------------------
st.header("🏆 4. Rankings")
col_rank = st.selectbox("Indicador para rankear", num_cols,
                        index=num_cols.index("Calidad_Capital_Humano"))
c1, c2 = st.columns(2)
top = df.nlargest(10, col_rank)[["Pais", "Region", col_rank]].reset_index(drop=True)
bottom = df.nsmallest(10, col_rank)[["Pais", "Region", col_rank]].reset_index(drop=True)
c1.subheader(f"Top 10 · {col_rank}")
c1.dataframe(top, use_container_width=True)
c2.subheader(f"Bottom 10 · {col_rank}")
c2.dataframe(bottom, use_container_width=True)

st.subheader("📥 Descargar dataset generado")
st.download_button("Descargar CSV", df.to_csv(index=False).encode("utf-8"),
                   file_name="capital_humano_competitividad.csv", mime="text/csv")
