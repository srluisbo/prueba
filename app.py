"""
App de preprocesamiento y EDA interactivo
==========================================
Carga un archivo (CSV o Excel) con la estructura de encuestas/calificaciones
de estudiantes (columnas tipo: id_estudiante, facultad, horario_estudio,
participacion_clase, asistencia_pct, horas_biblioteca_virtual,
clics_material_extra, uso_tutorias, nota_corte1, nota_corte2, nota_final,
comentario_retro) y permite, todo desde la interfaz, con menús desplegables:

- Cargar el archivo arrastrándolo o con un botón.
- Revisar calidad de datos (tipos, nulos, valores no numéricos en columnas
  numéricas, texto en palabras como "Cuatro punto cinco").
- Imputar valores faltantes (media, mediana, moda, constante, interpolación,
  eliminar filas).
- Detectar y ajustar valores atípicos (IQR o Z-score; capar, eliminar o
  marcar).
- Renombrar columnas, cambiar su tipo o eliminarlas.
- Explorar los datos con EDA: resumen estadístico, nulos, distribuciones,
  correlaciones, tendencias y comparaciones entre categorías.
- Descargar el archivo limpio y el registro de cambios aplicados.

Ejecutar con:  streamlit run app.py
"""

import io
import os
import re
import unicodedata
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ----------------------------------------------------------------------------
# Configuración general de la página
# ----------------------------------------------------------------------------
st.set_page_config(
    page_title="Preprocesamiento y EDA",
    page_icon="🧪",
    layout="wide",
)

MAX_HISTORY = 15  # pasos que se guardan para poder deshacer

# ----------------------------------------------------------------------------
# Utilidades de limpieza
# ----------------------------------------------------------------------------
UNIDADES_ES = {
    "cero": 0, "uno": 1, "una": 1, "dos": 2, "tres": 3, "cuatro": 4,
    "cinco": 5, "seis": 6, "siete": 7, "ocho": 8, "nueve": 9, "diez": 10,
    "once": 11, "doce": 12, "trece": 13, "catorce": 14, "quince": 15,
}


def _quitar_tildes(texto: str) -> str:
    nfkd = unicodedata.normalize("NFKD", texto)
    return "".join(c for c in nfkd if not unicodedata.combining(c))


def texto_a_numero_es(valor: str):
    """Convierte textos como 'Cuatro punto cinco' o 'Tres' a 4.5 / 3.0.
    Devuelve None si no logra interpretar el texto."""
    if valor is None:
        return None
    texto = _quitar_tildes(str(valor).strip().lower())
    texto = texto.replace("punto", ".").replace(",", ".")
    texto = re.sub(r"\s+", " ", texto).strip()
    if texto == "":
        return None
    partes = texto.split(" ")
    piezas = []
    for parte in partes:
        if parte == ".":
            piezas.append(".")
        elif parte in UNIDADES_ES:
            piezas.append(str(UNIDADES_ES[parte]))
        else:
            return None
    try:
        return float("".join(piezas))
    except ValueError:
        return None


def convertir_columna_a_numerica(serie: pd.Series):
    """Intenta convertir una columna a numérica, incluyendo números escritos
    en palabras en español. Devuelve (serie_convertida, detalle_fallas)."""
    original = serie.copy()
    numerica = pd.to_numeric(serie, errors="coerce")
    fallidos = numerica.isna() & original.notna() & (original.astype(str).str.strip() != "")
    detalle = pd.DataFrame(columns=["valor_original", "valor_interpretado"])
    if fallidos.any():
        valores_originales = original[fallidos].astype(str)
        interpretados = valores_originales.apply(texto_a_numero_es)
        numerica.loc[fallidos] = interpretados
        detalle = pd.DataFrame({
            "valor_original": valores_originales,
            "valor_interpretado": interpretados,
        })
    return numerica, detalle


def clasificar_columnas(df: pd.DataFrame) -> dict:
    numericas, categoricas, texto_libre, otras = [], [], [], []
    for col in df.columns:
        serie = df[col]
        if pd.api.types.is_numeric_dtype(serie):
            numericas.append(col)
        elif pd.api.types.is_datetime64_any_dtype(serie):
            otras.append(col)
        else:
            n_unicos = serie.nunique(dropna=True)
            n_total = max(len(serie), 1)
            texto_largo = serie.dropna().astype(str).str.len().mean() if serie.notna().any() else 0
            if n_unicos <= max(20, int(0.2 * n_total)) and (texto_largo or 0) < 30:
                categoricas.append(col)
            else:
                texto_libre.append(col)
    return {
        "numericas": numericas,
        "categoricas": categoricas,
        "texto_libre": texto_libre,
        "otras": otras,
    }


def detectar_atipicos_iqr(serie: pd.Series, k: float = 1.5):
    q1, q3 = serie.quantile(0.25), serie.quantile(0.75)
    iqr = q3 - q1
    limite_inf, limite_sup = q1 - k * iqr, q3 + k * iqr
    mascara = (serie < limite_inf) | (serie > limite_sup)
    return mascara, limite_inf, limite_sup


def detectar_atipicos_zscore(serie: pd.Series, umbral: float = 3.0):
    media, desv = serie.mean(), serie.std(ddof=0)
    if desv == 0 or pd.isna(desv):
        return pd.Series(False, index=serie.index), media, media
    z = (serie - media) / desv
    mascara = z.abs() > umbral
    limite_inf, limite_sup = media - umbral * desv, media + umbral * desv
    return mascara, limite_inf, limite_sup


# ----------------------------------------------------------------------------
# Manejo de estado (carga de archivo, historial, registro de cambios)
# ----------------------------------------------------------------------------
def inicializar_estado():
    for clave, valor in {
        "df": None,
        "df_original": None,
        "historial": [],
        "log": [],
        "archivo_id": None,
    }.items():
        if clave not in st.session_state:
            st.session_state[clave] = valor


def registrar_cambio(mensaje: str):
    st.session_state["log"].append(
        f"{datetime.now().strftime('%H:%M:%S')} — {mensaje}"
    )


def guardar_historial():
    historial = st.session_state["historial"]
    historial.append(st.session_state["df"].copy())
    if len(historial) > MAX_HISTORY:
        historial.pop(0)


def aplicar_cambio(nuevo_df: pd.DataFrame, mensaje: str):
    guardar_historial()
    st.session_state["df"] = nuevo_df
    registrar_cambio(mensaje)


def deshacer():
    if st.session_state["historial"]:
        st.session_state["df"] = st.session_state["historial"].pop()
        registrar_cambio("Se deshizo el último cambio.")
    else:
        st.warning("No hay cambios para deshacer.")


@st.cache_data(show_spinner=False)
def leer_archivo(archivo_bytes: bytes, nombre: str) -> pd.DataFrame:
    buffer = io.BytesIO(archivo_bytes)
    if nombre.lower().endswith((".xlsx", ".xls")):
        return pd.read_excel(buffer)
    # CSV: probar separador y codificación más comunes
    for sep in [",", ";", "\t"]:
        for enc in ["utf-8", "latin-1"]:
            try:
                buffer.seek(0)
                df = pd.read_csv(buffer, sep=sep, encoding=enc)
                if df.shape[1] > 1:
                    return df
            except Exception:
                continue
    buffer.seek(0)
    return pd.read_csv(buffer)


def exportar_csv_a_disco(df: pd.DataFrame, carpeta: str, nombre_archivo: str) -> str:
    """Guarda el DataFrame como CSV en una carpeta del servidor y devuelve la ruta."""
    os.makedirs(carpeta, exist_ok=True)
    if not nombre_archivo.lower().endswith(".csv"):
        nombre_archivo += ".csv"
    ruta = os.path.join(carpeta, nombre_archivo)
    df.to_csv(ruta, index=False, encoding="utf-8-sig")
    return ruta


# ----------------------------------------------------------------------------
# Interfaz principal
# ----------------------------------------------------------------------------
inicializar_estado()

st.title("🧪 Preprocesamiento, limpieza y EDA de datos")
st.caption(
    "Carga un archivo, limpia y prepara las columnas, trata valores "
    "faltantes y atípicos, y explora los datos con gráficas interactivas."
)

with st.sidebar:
    st.header("📁 Cargar archivo")
    archivo = st.file_uploader(
        "Arrastra el archivo aquí o haz clic para seleccionarlo",
        type=["csv", "xlsx", "xls"],
        help="Admite CSV y Excel con la estructura de la encuesta de estudiantes.",
    )

    if archivo is not None:
        archivo_id = f"{archivo.name}-{archivo.size}"
        if st.session_state["archivo_id"] != archivo_id:
            with st.spinner("Leyendo archivo..."):
                df_cargado = leer_archivo(archivo.getvalue(), archivo.name)
            st.session_state["df_original"] = df_cargado.copy()
            st.session_state["df"] = df_cargado.copy()
            st.session_state["historial"] = []
            st.session_state["log"] = []
            st.session_state["archivo_id"] = archivo_id
            registrar_cambio(f"Archivo cargado: {archivo.name} ({df_cargado.shape[0]} filas, {df_cargado.shape[1]} columnas).")
            st.success(f"Archivo cargado: {df_cargado.shape[0]} filas × {df_cargado.shape[1]} columnas.")

    if st.session_state["df"] is not None:
        st.divider()
        col_a, col_b = st.columns(2)
        with col_a:
            if st.button("↩️ Deshacer", use_container_width=True):
                deshacer()
        with col_b:
            if st.button("🔄 Reiniciar", use_container_width=True):
                st.session_state["df"] = st.session_state["df_original"].copy()
                st.session_state["historial"] = []
                registrar_cambio("Se reinició a los datos originales.")
        st.caption(f"Filas actuales: {st.session_state['df'].shape[0]} · Columnas: {st.session_state['df'].shape[1]}")

if st.session_state["df"] is None:
    st.info("⬅️ Carga un archivo CSV o Excel desde el panel lateral para comenzar.")
    st.stop()

df = st.session_state["df"]
tipos = clasificar_columnas(df)

tab_resumen, tab_limpieza, tab_imputacion, tab_atipicos, tab_viz, tab_descarga = st.tabs(
    [
        "📊 Resumen y EDA",
        "🧹 Limpieza y tipos",
        "🔧 Imputación",
        "📐 Atípicos",
        "🎛️ Visualización interactiva",
        "💾 Descargar",
    ]
)

# ----------------------------------------------------------------------------
# TAB 1: Resumen y EDA
# ----------------------------------------------------------------------------
with tab_resumen:
    st.subheader("Vista previa de los datos")
    n_filas_vista = st.slider("Filas a mostrar", 5, min(100, len(df)) if len(df) >= 5 else len(df), min(10, len(df)))
    st.dataframe(df.head(n_filas_vista), use_container_width=True)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Filas", df.shape[0])
    c2.metric("Columnas", df.shape[1])
    c3.metric("Valores faltantes", int(df.isna().sum().sum()))
    c4.metric("Filas duplicadas", int(df.duplicated().sum()))

    st.subheader("Resumen estadístico")
    st.dataframe(df.describe(include="all").transpose(), use_container_width=True)

    st.subheader("Valores faltantes por columna")
    faltantes = df.isna().sum()
    faltantes = faltantes[faltantes > 0].sort_values(ascending=False)
    if faltantes.empty:
        st.success("No hay valores faltantes en el archivo actual.")
    else:
        pct = (faltantes / len(df) * 100).round(1)
        fig = px.bar(
            x=faltantes.index, y=faltantes.values,
            labels={"x": "Columna", "y": "Valores faltantes"},
            text=[f"{p}%" for p in pct],
            title="Cantidad de valores faltantes por columna",
        )
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Distribución de una columna")
    col_dist = st.selectbox("Selecciona una columna", df.columns, key="dist_col")
    if col_dist in tipos["numericas"]:
        fig = px.histogram(df, x=col_dist, marginal="box", nbins=30, title=f"Distribución de {col_dist}")
    else:
        conteo = df[col_dist].astype(str).value_counts().head(30)
        fig = px.bar(x=conteo.index, y=conteo.values, labels={"x": col_dist, "y": "Frecuencia"}, title=f"Frecuencias de {col_dist}")
    st.plotly_chart(fig, use_container_width=True)

    if len(tipos["numericas"]) >= 2:
        st.subheader("Correlación entre columnas numéricas")
        corr = df[tipos["numericas"]].corr(numeric_only=True)
        fig = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1, title="Matriz de correlación")
        st.plotly_chart(fig, use_container_width=True)

    if tipos["categoricas"] and tipos["numericas"]:
        st.subheader("Comparación entre una categoría y una variable numérica")
        cc1, cc2, cc3 = st.columns(3)
        with cc1:
            col_cat = st.selectbox("Columna categórica", tipos["categoricas"], key="cat_trend")
        with cc2:
            col_num = st.selectbox("Columna numérica", tipos["numericas"], key="num_trend")
        with cc3:
            agregacion = st.selectbox("Agregación", ["promedio", "mediana", "suma", "conteo"], key="agg_trend")
        funcs = {"promedio": "mean", "mediana": "median", "suma": "sum", "conteo": "count"}
        resumen = df.groupby(col_cat, dropna=False)[col_num].agg(funcs[agregacion]).sort_values(ascending=False)
        fig = px.bar(x=resumen.index.astype(str), y=resumen.values, labels={"x": col_cat, "y": f"{agregacion} de {col_num}"}, title=f"{agregacion.capitalize()} de {col_num} por {col_cat}")
        st.plotly_chart(fig, use_container_width=True)

    if tipos["texto_libre"]:
        st.subheader("Comentarios más frecuentes (texto libre)")
        col_txt = st.selectbox("Columna de texto libre", tipos["texto_libre"], key="texto_libre_col")
        top_comentarios = df[col_txt].astype(str).value_counts().head(15)
        fig = px.bar(y=top_comentarios.index, x=top_comentarios.values, orientation="h", labels={"x": "Frecuencia", "y": ""}, title=f"Comentarios más repetidos en {col_txt}")
        fig.update_layout(yaxis=dict(autorange="reversed"))
        st.plotly_chart(fig, use_container_width=True)

# ----------------------------------------------------------------------------
# TAB 2: Limpieza y tipos de columna
# ----------------------------------------------------------------------------
with tab_limpieza:
    st.subheader("Tipos de dato actuales")
    info_tipos = pd.DataFrame({
        "columna": df.columns,
        "tipo_actual": [str(df[c].dtype) for c in df.columns],
        "valores_unicos": [df[c].nunique(dropna=True) for c in df.columns],
        "faltantes": [int(df[c].isna().sum()) for c in df.columns],
    })
    st.dataframe(info_tipos, use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("Convertir columna a numérica")
    st.caption("Útil para columnas con números escritos en palabras (ej. 'Cuatro punto cinco') u otros textos mezclados con números.")
    col_conv = st.selectbox("Columna a convertir", df.columns, key="col_convertir")
    if st.button("Analizar y convertir a numérica", key="btn_convertir"):
        nueva_serie, detalle = convertir_columna_a_numerica(df[col_conv])
        n_no_interpretados = detalle["valor_interpretado"].isna().sum() if not detalle.empty else 0
        df_nuevo = df.copy()
        df_nuevo[col_conv] = nueva_serie
        aplicar_cambio(df_nuevo, f"Columna '{col_conv}' convertida a numérica ({len(detalle)} valores de texto interpretados, {n_no_interpretados} sin interpretar).")
        if not detalle.empty:
            st.write("Valores de texto encontrados y su interpretación:")
            st.dataframe(detalle, use_container_width=True)
        st.success("Conversión aplicada. Revisa el resultado en la pestaña Resumen y EDA.")
        st.rerun()

    st.divider()
    st.subheader("Cambiar el tipo de una columna")
    cc1, cc2, cc3 = st.columns([2, 2, 1])
    with cc1:
        col_tipo = st.selectbox("Columna", df.columns, key="col_tipo")
    with cc2:
        tipo_destino = st.selectbox("Tipo destino", ["texto", "numérico", "categoría", "fecha", "entero"], key="tipo_destino")
    with cc3:
        st.write("")
        st.write("")
        aplicar_tipo = st.button("Aplicar", key="btn_tipo")
    if aplicar_tipo:
        df_nuevo = df.copy()
        try:
            if tipo_destino == "texto":
                df_nuevo[col_tipo] = df_nuevo[col_tipo].astype(str)
            elif tipo_destino == "numérico":
                df_nuevo[col_tipo] = pd.to_numeric(df_nuevo[col_tipo], errors="coerce")
            elif tipo_destino == "entero":
                df_nuevo[col_tipo] = pd.to_numeric(df_nuevo[col_tipo], errors="coerce").round().astype("Int64")
            elif tipo_destino == "categoría":
                df_nuevo[col_tipo] = df_nuevo[col_tipo].astype("category")
            elif tipo_destino == "fecha":
                df_nuevo[col_tipo] = pd.to_datetime(df_nuevo[col_tipo], errors="coerce")
            aplicar_cambio(df_nuevo, f"Columna '{col_tipo}' convertida a tipo {tipo_destino}.")
            st.success(f"Columna '{col_tipo}' convertida a {tipo_destino}.")
            st.rerun()
        except Exception as e:
            st.error(f"No fue posible convertir la columna: {e}")

    st.divider()
    st.subheader("Renombrar columnas")
    col_renombrar = st.selectbox("Columna a renombrar", df.columns, key="col_renombrar")
    nuevo_nombre = st.text_input("Nuevo nombre", value=col_renombrar, key="nuevo_nombre")
    if st.button("Renombrar", key="btn_renombrar") and nuevo_nombre and nuevo_nombre != col_renombrar:
        df_nuevo = df.rename(columns={col_renombrar: nuevo_nombre})
        aplicar_cambio(df_nuevo, f"Columna '{col_renombrar}' renombrada a '{nuevo_nombre}'.")
        st.success(f"Columna renombrada a '{nuevo_nombre}'.")
        st.rerun()

    st.divider()
    st.subheader("Eliminar columnas")
    columnas_eliminar = st.multiselect("Columnas a eliminar", df.columns, key="cols_eliminar")
    if st.button("Eliminar columnas seleccionadas", key="btn_eliminar_cols") and columnas_eliminar:
        df_nuevo = df.drop(columns=columnas_eliminar)
        aplicar_cambio(df_nuevo, f"Columnas eliminadas: {', '.join(columnas_eliminar)}.")
        st.success("Columnas eliminadas.")
        st.rerun()

    st.divider()
    st.subheader("Eliminar filas duplicadas")
    n_dup = int(df.duplicated().sum())
    st.write(f"Filas duplicadas detectadas: **{n_dup}**")
    if n_dup > 0 and st.button("Eliminar duplicados", key="btn_duplicados"):
        df_nuevo = df.drop_duplicates()
        aplicar_cambio(df_nuevo, f"Se eliminaron {n_dup} filas duplicadas.")
        st.success(f"{n_dup} filas duplicadas eliminadas.")
        st.rerun()

# ----------------------------------------------------------------------------
# TAB 3: Imputación
# ----------------------------------------------------------------------------
with tab_imputacion:
    faltantes = df.isna().sum()
    columnas_con_nulos = faltantes[faltantes > 0].index.tolist()

    if not columnas_con_nulos:
        st.success("No hay valores faltantes que imputar en los datos actuales.")
    else:
        st.subheader("Imputar una columna")
        col_imp = st.selectbox("Columna con valores faltantes", columnas_con_nulos, key="col_imputar")
        es_numerica = pd.api.types.is_numeric_dtype(df[col_imp])
        st.caption(f"Valores faltantes en '{col_imp}': {int(df[col_imp].isna().sum())} de {len(df)} filas.")

        if es_numerica:
            opciones = ["Media", "Mediana", "Moda", "Valor constante", "Interpolación lineal", "Eliminar filas con nulo"]
        else:
            opciones = ["Moda", "Valor constante", "Eliminar filas con nulo"]

        metodo = st.selectbox("Método de imputación", opciones, key="metodo_imputacion")
        valor_constante = None
        if metodo == "Valor constante":
            if es_numerica:
                valor_constante = st.number_input("Valor con el que imputar", value=0.0, key="valor_constante_num")
            else:
                valor_constante = st.text_input("Valor con el que imputar", value="Sin dato", key="valor_constante_texto")

        if st.button("Aplicar imputación", key="btn_imputar"):
            df_nuevo = df.copy()
            serie = df_nuevo[col_imp]
            if metodo == "Media":
                df_nuevo[col_imp] = serie.fillna(serie.mean())
            elif metodo == "Mediana":
                df_nuevo[col_imp] = serie.fillna(serie.median())
            elif metodo == "Moda":
                moda = serie.mode(dropna=True)
                if not moda.empty:
                    df_nuevo[col_imp] = serie.fillna(moda.iloc[0])
            elif metodo == "Valor constante":
                df_nuevo[col_imp] = serie.fillna(valor_constante)
            elif metodo == "Interpolación lineal":
                df_nuevo[col_imp] = serie.interpolate(limit_direction="both")
            elif metodo == "Eliminar filas con nulo":
                df_nuevo = df_nuevo.dropna(subset=[col_imp])
            aplicar_cambio(df_nuevo, f"Columna '{col_imp}' imputada con método: {metodo}.")
            st.success(f"Imputación aplicada a '{col_imp}' con el método '{metodo}'.")
            st.rerun()

        st.divider()
        st.subheader("Imputación masiva (todas las columnas numéricas con nulos)")
        metodo_masivo = st.selectbox("Método para todas las columnas numéricas", ["Media", "Mediana", "Moda"], key="metodo_masivo")
        if st.button("Aplicar a todas las columnas numéricas", key="btn_imputar_masivo"):
            df_nuevo = df.copy()
            afectadas = []
            for c in tipos["numericas"]:
                if df_nuevo[c].isna().any():
                    if metodo_masivo == "Media":
                        df_nuevo[c] = df_nuevo[c].fillna(df_nuevo[c].mean())
                    elif metodo_masivo == "Mediana":
                        df_nuevo[c] = df_nuevo[c].fillna(df_nuevo[c].median())
                    elif metodo_masivo == "Moda":
                        moda = df_nuevo[c].mode(dropna=True)
                        if not moda.empty:
                            df_nuevo[c] = df_nuevo[c].fillna(moda.iloc[0])
                    afectadas.append(c)
            if afectadas:
                aplicar_cambio(df_nuevo, f"Imputación masiva ({metodo_masivo}) aplicada a: {', '.join(afectadas)}.")
                st.success(f"Imputación aplicada a: {', '.join(afectadas)}.")
                st.rerun()
            else:
                st.info("No se encontraron columnas numéricas con valores faltantes.")

# ----------------------------------------------------------------------------
# TAB 4: Atípicos
# ----------------------------------------------------------------------------
with tab_atipicos:
    if not tipos["numericas"]:
        st.info("No hay columnas numéricas para analizar atípicos.")
    else:
        st.subheader("Detectar valores atípicos")
        c1, c2, c3 = st.columns(3)
        with c1:
            col_atip = st.selectbox("Columna numérica", tipos["numericas"], key="col_atipicos")
        with c2:
            metodo_atip = st.selectbox("Método de detección", ["Rango intercuartílico (IQR)", "Puntaje Z (desviaciones estándar)"], key="metodo_atipicos")
        with c3:
            if metodo_atip.startswith("Rango"):
                parametro = st.slider("Multiplicador de IQR (k)", 1.0, 3.0, 1.5, 0.1, key="k_iqr")
            else:
                parametro = st.slider("Umbral de Z", 2.0, 5.0, 3.0, 0.1, key="umbral_z")

        serie = df[col_atip].dropna()
        if metodo_atip.startswith("Rango"):
            mascara, lim_inf, lim_sup = detectar_atipicos_iqr(df[col_atip], k=parametro)
        else:
            mascara, lim_inf, lim_sup = detectar_atipicos_zscore(df[col_atip], umbral=parametro)

        n_atipicos = int(mascara.sum())
        st.write(f"Límite inferior: **{lim_inf:.2f}** · Límite superior: **{lim_sup:.2f}** · Atípicos detectados: **{n_atipicos}**")

        fig = px.box(df, y=col_atip, points="all", title=f"Distribución de {col_atip} (antes del ajuste)")
        st.plotly_chart(fig, use_container_width=True)

        if n_atipicos > 0:
            st.dataframe(df.loc[mascara], use_container_width=True)

            accion = st.selectbox(
                "Acción a aplicar sobre los atípicos",
                ["Capar (llevar al límite)", "Eliminar filas", "Marcar en nueva columna (sin modificar el valor)"],
                key="accion_atipicos",
            )
            if st.button("Aplicar ajuste de atípicos", key="btn_atipicos"):
                df_nuevo = df.copy()
                if accion.startswith("Capar"):
                    df_nuevo[col_atip] = df_nuevo[col_atip].clip(lower=lim_inf, upper=lim_sup)
                    aplicar_cambio(df_nuevo, f"{n_atipicos} atípicos de '{col_atip}' capados entre {lim_inf:.2f} y {lim_sup:.2f}.")
                elif accion.startswith("Eliminar"):
                    df_nuevo = df_nuevo.loc[~mascara]
                    aplicar_cambio(df_nuevo, f"{n_atipicos} filas con atípicos en '{col_atip}' eliminadas.")
                else:
                    nombre_bandera = f"{col_atip}_atipico"
                    df_nuevo[nombre_bandera] = mascara
                    aplicar_cambio(df_nuevo, f"{n_atipicos} atípicos de '{col_atip}' marcados en la columna '{nombre_bandera}'.")
                st.success("Ajuste de atípicos aplicado.")
                st.rerun()
        else:
            st.success("No se detectaron valores atípicos con los parámetros seleccionados.")

# ----------------------------------------------------------------------------
# TAB 5: Visualización interactiva
# ----------------------------------------------------------------------------
with tab_viz:
    st.subheader("Constructor de gráficas")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        tipo_grafico = st.selectbox("Tipo de gráfica", ["Dispersión", "Línea", "Barra", "Caja (boxplot)", "Violín", "Histograma"], key="tipo_grafico")
    with c2:
        eje_x = st.selectbox("Eje X", df.columns, key="eje_x")
    with c3:
        opciones_y = ["(ninguno)"] + list(df.columns)
        eje_y = st.selectbox("Eje Y", opciones_y, index=0, key="eje_y")
    with c4:
        opciones_color = ["(ninguno)"] + list(df.columns)
        color_por = st.selectbox("Colorear por", opciones_color, key="color_por")

    eje_y_final = None if eje_y == "(ninguno)" else eje_y
    color_final = None if color_por == "(ninguno)" else color_por

    try:
        if tipo_grafico == "Dispersión":
            fig = px.scatter(df, x=eje_x, y=eje_y_final, color=color_final, title="Gráfica de dispersión")
        elif tipo_grafico == "Línea":
            df_ordenado = df.sort_values(by=eje_x)
            fig = px.line(df_ordenado, x=eje_x, y=eje_y_final, color=color_final, title="Gráfica de línea")
        elif tipo_grafico == "Barra":
            fig = px.bar(df, x=eje_x, y=eje_y_final, color=color_final, title="Gráfica de barras")
        elif tipo_grafico == "Caja (boxplot)":
            fig = px.box(df, x=eje_x, y=eje_y_final, color=color_final, title="Diagrama de caja")
        elif tipo_grafico == "Violín":
            fig = px.violin(df, x=eje_x, y=eje_y_final, color=color_final, box=True, title="Diagrama de violín")
        else:
            fig = px.histogram(df, x=eje_x, color=color_final, title="Histograma")
        st.plotly_chart(fig, use_container_width=True)
    except Exception as e:
        st.error(f"No fue posible construir la gráfica con esta combinación de columnas: {e}")

    st.divider()
    st.subheader("Filtrar datos antes de graficar (opcional)")
    col_filtro = st.selectbox("Columna para filtrar", ["(ninguna)"] + tipos["categoricas"], key="col_filtro")
    if col_filtro != "(ninguna)":
        valores_disponibles = sorted(df[col_filtro].dropna().astype(str).unique().tolist())
        valores_filtro = st.multiselect("Valores a incluir", valores_disponibles, default=valores_disponibles, key="valores_filtro")
        df_filtrado = df[df[col_filtro].astype(str).isin(valores_filtro)]
        st.caption(f"Filas tras el filtro: {len(df_filtrado)} de {len(df)}")
        st.dataframe(df_filtrado, use_container_width=True)

# ----------------------------------------------------------------------------
# TAB 6: Descargar
# ----------------------------------------------------------------------------
with tab_descarga:
    st.subheader("Registro de cambios aplicados")
    if st.session_state["log"]:
        st.text("\n".join(st.session_state["log"]))
    else:
        st.info("Aún no se ha aplicado ningún cambio.")

    st.divider()
    st.subheader("Descargar datos procesados")
    csv_bytes = df.to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        "⬇️ Descargar CSV limpio",
        data=csv_bytes,
        file_name="datos_procesados.csv",
        mime="text/csv",
        use_container_width=True,
    )

    buffer_excel = io.BytesIO()
    with pd.ExcelWriter(buffer_excel, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="datos")
    st.download_button(
        "⬇️ Descargar Excel limpio",
        data=buffer_excel.getvalue(),
        file_name="datos_procesados.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        use_container_width=True,
    )

    st.divider()
    st.subheader("Generar archivo CSV de salida en el servidor")
    st.caption(
        "Además de la descarga en el navegador, esto guarda un archivo .csv "
        "real en la carpeta indicada, en el servidor donde corre la app."
    )
    cg1, cg2 = st.columns(2)
    with cg1:
        carpeta_salida = st.text_input("Carpeta de salida", value="salidas_csv", key="carpeta_salida")
    with cg2:
        marca_tiempo = datetime.now().strftime("%Y%m%d_%H%M%S")
        nombre_salida = st.text_input("Nombre del archivo", value=f"datos_procesados_{marca_tiempo}.csv", key="nombre_salida")

    if st.button("📤 Generar archivo CSV de salida", key="btn_generar_csv", use_container_width=True):
        ruta_guardada = exportar_csv_a_disco(df, carpeta_salida, nombre_salida)
        registrar_cambio(f"Archivo de salida generado: {ruta_guardada}")
        st.success(f"Archivo CSV de salida generado en: `{ruta_guardada}`")

    # Mostrar los archivos de salida ya generados, si existen
    if os.path.isdir(carpeta_salida):
        archivos_previos = sorted(
            [f for f in os.listdir(carpeta_salida) if f.lower().endswith(".csv")],
            reverse=True,
        )
        if archivos_previos:
            st.caption("Archivos de salida generados en esta sesión:")
            for nombre_f in archivos_previos:
                ruta_f = os.path.join(carpeta_salida, nombre_f)
                with open(ruta_f, "rb") as fh:
                    st.download_button(
                        f"⬇️ {nombre_f}",
                        data=fh.read(),
                        file_name=nombre_f,
                        mime="text/csv",
                        key=f"descarga_previa_{nombre_f}",
                    )
