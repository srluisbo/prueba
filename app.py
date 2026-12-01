"""
Dashboard de análisis exploratorio (EDA) para datos económicos
--------------------------------------------------------------
- Carga archivos CSV, TXT, TSV, Excel (xlsx, xlsm, xls), JSON, Parquet,
  Stata (.dta) y SPSS (.sav).
- Detecta encabezados, números con coma o punto decimal, años en columnas,
  formato largo, hojas de notas y diccionarios de variables.
- Identifica las columnas clave (entidad, tiempo, agrupaciones, indicadores),
  editables desde la barra lateral.
- Sin archivo cargado, muestra datos simulados de capital humano y
  competitividad (150 territorios, 10 columnas).

Ejecutar localmente:
    pip install -r requirements.txt
    streamlit run app.py
"""

import csv
import io
import os
import re
import tempfile
import unicodedata

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="EDA de datos económicos", page_icon="📊", layout="wide")

EXTENSIONES = ["csv", "txt", "tsv", "xlsx", "xlsm", "xls", "json", "parquet", "dta", "sav"]
PALETA = px.colors.qualitative.Safe + px.colors.qualitative.Pastel + px.colors.qualitative.Set3
SIN_DATO = "Sin dato"

# Palabras clave (sin tildes, en minúscula) para reconocer columnas por su nombre
KW_TIEMPO = {
    "anio", "ano", "anos", "year", "years", "yr", "fecha", "date", "periodo", "period",
    "trimestre", "quarter", "semestre", "mes", "month", "time", "vigencia",
}
KW_ENTIDAD = {
    "pais", "paises", "country", "countries", "departamento", "departamentos", "dpto", "depto",
    "municipio", "ciudad", "city", "entidad", "territorio", "provincia", "estado", "state",
    "region", "nombre", "name", "economia", "economy", "empresa", "firma", "firm", "sector",
}
KW_CODIGO = {"cod", "codigo", "code", "id", "divipola", "iso", "iso2", "iso3", "ciiu", "dane", "nit"}
KW_DICC_VAR = {"variable", "variables", "var", "campo", "columna", "indicador", "indicator", "codigo", "code", "series"}
KW_DICC_DESC = ("descrip", "label", "etiqueta", "defin", "signific", "nombre", "name", "concepto")
TOKENS_FALTANTE = {"", "nan", "na", "n/a", "nd", "n.d.", "-", "--", "..", "...", "null", "none", "sin dato", "s.d.", "#n/a", "#¡valor!", "#value!"}


# ---------------------------------------------------------------------------
# Utilidades de texto
# ---------------------------------------------------------------------------
def normalizar(texto) -> str:
    t = unicodedata.normalize("NFKD", str(texto)).encode("ascii", "ignore").decode()
    return t.lower().strip()


def tokens(nombre) -> set:
    return set(re.split(r"[^a-z0-9]+", normalizar(nombre))) - {""}


def nombres_unicos(columnas) -> list:
    vistos, salida = {}, []
    for i, c in enumerate(columnas):
        if isinstance(c, float) and c.is_integer():
            c = int(c)
        nombre = "" if c is None or (isinstance(c, float) and np.isnan(c)) else str(c).strip()
        if nombre == "" or nombre.lower() == "nan":
            nombre = f"col_{i + 1}"
        if nombre in vistos:
            vistos[nombre] += 1
            nombre = f"{nombre}_{vistos[nombre]}"
        else:
            vistos[nombre] = 1
        salida.append(nombre)
    return salida


def parece_numero(valor) -> bool:
    if isinstance(valor, (int, float, np.number)) and not isinstance(valor, bool):
        return True
    s = re.sub(r"[\s $€%]", "", str(valor)).replace(",", ".")
    try:
        float(s)
        return True
    except ValueError:
        return False


# ---------------------------------------------------------------------------
# Limpieza de columnas
# ---------------------------------------------------------------------------
def convertir_columna(serie: pd.Series) -> pd.Series:
    """Convierte una columna a número o fecha cuando el contenido lo permite.

    Conserva como texto los códigos con ceros a la izquierda (p. ej., DIVIPOLA "05").
    """
    no_nulos = serie.dropna()
    if no_nulos.empty:
        return serie
    valores = no_nulos.tolist()

    if all(isinstance(v, (int, float, np.number)) and not isinstance(v, bool) for v in valores):
        return pd.to_numeric(serie, errors="coerce")
    if all(isinstance(v, (pd.Timestamp, np.datetime64)) or hasattr(v, "year") and hasattr(v, "month") for v in valores):
        return pd.to_datetime(serie, errors="coerce")

    texto = no_nulos.astype(str).str.strip()
    faltante = texto.map(lambda x: normalizar(x) in TOKENS_FALTANTE)
    texto_util = texto[~faltante]
    if texto_util.empty:
        return pd.Series(np.nan, index=serie.index)

    # Códigos con cero inicial: se quedan como texto
    cero_inicial = texto_util.str.match(r"^0\d+$")
    if cero_inicial.mean() > 0.2 or (cero_inicial.any() and texto_util.str.len().nunique() == 1):
        return serie.where(serie.notna(), None).map(lambda v: None if v is None else str(v).strip())

    # Fechas escritas como texto (2020-01-31, 31/01/2020, 2020-01)
    if texto_util.str.match(r"^\d{4}[-/]\d{1,2}([-/]\d{1,2})?$|^\d{1,2}[-/]\d{1,2}[-/]\d{2,4}$").mean() > 0.9:
        dayfirst = texto_util.str.match(r"^\d{1,2}[-/]").mean() > 0.5
        fechas = pd.to_datetime(serie.where(~serie.index.isin(faltante[faltante].index)), errors="coerce",
                                dayfirst=dayfirst, format="mixed")
        if fechas.notna().sum() >= 0.9 * len(texto_util):
            return fechas

    # Números como texto: decide el separador decimal para toda la columna
    limpio = (texto_util.str.replace(r"[\s $€%]", "", regex=True)
              .str.replace(r"(?i)cop|usd|eur", "", regex=True))
    negativo = limpio.str.match(r"^\(.*\)$")
    limpio = limpio.str.replace(r"^\((.*)\)$", r"\1", regex=True)
    coma_decimal = limpio.str.match(r"^-?\d+(\.\d{3})*,\d+$").mean()
    punto_decimal = (limpio.str.match(r"^-?\d+(,\d{3})*\.\d+$") | limpio.str.match(r"^-?\d{1,3}(,\d{3})+$")).mean()
    if coma_decimal > punto_decimal:
        limpio = limpio.str.replace(".", "", regex=False).str.replace(",", ".", regex=False)
    else:
        limpio = limpio.str.replace(",", "", regex=False)
    numeros = pd.to_numeric(limpio, errors="coerce")
    numeros[negativo] = -numeros[negativo]
    if numeros.notna().mean() >= 0.9:
        salida = pd.Series(np.nan, index=serie.index, dtype=float)
        salida.loc[numeros.index] = numeros
        return salida

    return serie.where(serie.notna(), None).map(lambda v: None if v is None else str(v).strip())


def detectar_encabezado(crudo: pd.DataFrame):
    """Posición de la fila de encabezado entre las primeras 20 filas, o None si no hay."""
    muestra = crudo.head(20)
    no_nulos = muestra.notna().sum(axis=1)
    if no_nulos.max() == 0:
        return None
    for pos in range(len(muestra)):
        vals = muestra.iloc[pos].dropna()
        if len(vals) < max(1, 0.6 * no_nulos.max()):
            continue
        textos = sum(isinstance(v, str) and not parece_numero(v) for v in vals)
        anios = sum(bool(re.match(r"^(19|20)\d{2}(\.0)?$", str(v).strip())) for v in vals)
        if (textos + anios) / len(vals) >= 0.7 and textos >= 1:
            return pos
    return None


def anio_de_columna(nombre):
    s = str(nombre).strip()
    for patron in (r"^((?:19|20)\d{2})(?:\.0)?$", r"^((?:19|20)\d{2})\s*\[YR\d{4}\]$", r"^YR((?:19|20)\d{2})$"):
        m = re.match(patron, s)
        if m:
            return int(m.group(1))
    return None


def preparar_tabla(df: pd.DataFrame, avisos: list, etiqueta: str) -> pd.DataFrame:
    """Nombres únicos, años en columnas a formato largo y conversión de tipos."""
    df = df.copy()
    df.columns = nombres_unicos(df.columns)
    df = df.dropna(how="all").dropna(axis=1, how="all").reset_index(drop=True)

    anios = {c: anio_de_columna(c) for c in df.columns}
    cols_anio = [c for c, a in anios.items() if a is not None]
    if len(cols_anio) >= 5 and len(cols_anio) >= 0.3 * len(df.columns):
        id_vars = [c for c in df.columns if c not in cols_anio]
        df = df.melt(id_vars=id_vars, value_vars=cols_anio, var_name="anio", value_name="valor")
        df["anio"] = df["anio"].map(anios)
        avisos.append(f"{etiqueta}: {len(cols_anio)} columnas de años pasaron a formato largo (columnas `anio` y `valor`).")

    for c in df.columns:
        df[c] = convertir_columna(df[c])
    return df.dropna(how="all").reset_index(drop=True)


def armar_desde_crudo(crudo: pd.DataFrame, avisos: list, etiqueta: str) -> pd.DataFrame:
    crudo = crudo.dropna(how="all").dropna(axis=1, how="all").reset_index(drop=True)
    if crudo.empty:
        return crudo
    h = detectar_encabezado(crudo)
    if h is None:
        datos = crudo.copy()
        datos.columns = [f"col_{i + 1}" for i in range(crudo.shape[1])]
    else:
        datos = crudo.iloc[h + 1:].copy()
        datos.columns = crudo.iloc[h].tolist()
        if h > 0:
            avisos.append(f"{etiqueta}: se omitieron {h} filas iniciales antes del encabezado.")
    return preparar_tabla(datos, avisos, etiqueta)


# ---------------------------------------------------------------------------
# Lectura de archivos
# ---------------------------------------------------------------------------
def decodificar(contenido: bytes) -> str:
    for cod in ("utf-8-sig", "latin-1"):
        try:
            return contenido.decode(cod)
        except UnicodeDecodeError:
            continue
    return contenido.decode("utf-8", errors="replace")


def leer_texto_delimitado(contenido: bytes, ext: str) -> pd.DataFrame:
    texto = decodificar(contenido)
    if ext == "tsv":
        sep = "\t"
    else:
        try:
            sep = csv.Sniffer().sniff(texto[:20000], delimiters=",;\t|").delimiter
        except csv.Error:
            primeras = "\n".join(texto.splitlines()[:30])
            sep = max([",", ";", "\t", "|"], key=primeras.count)
    filas = [f for f in csv.reader(io.StringIO(texto), delimiter=sep) if any(x.strip() for x in f)]
    ancho = max((len(f) for f in filas), default=0)
    crudo = pd.DataFrame([f + [None] * (ancho - len(f)) for f in filas], dtype=object)
    return crudo.replace(r"^\s*$", np.nan, regex=True)


def clasificar_tabla(df: pd.DataFrame) -> str:
    if df.shape[1] == 1:
        return "notas"
    if df.shape[1] <= 4 and df.shape[0] >= 2:
        primera = tokens(df.columns[0])
        otras = [normalizar(c) for c in df.columns[1:]]
        if primera & KW_DICC_VAR and any(any(k in o for k in KW_DICC_DESC) for o in otras):
            return "diccionario"
    return "datos"


@st.cache_data(show_spinner="Leyendo el archivo…")
def leer_archivo(contenido: bytes, nombre: str) -> dict:
    ext = nombre.rsplit(".", 1)[-1].lower()
    buf = io.BytesIO(contenido)
    avisos, etiquetas_var = [], {}
    tablas = {}

    if ext in ("xlsx", "xlsm", "xls"):
        for hoja, crudo in pd.read_excel(buf, sheet_name=None, header=None).items():
            tablas[str(hoja)] = armar_desde_crudo(crudo, avisos, f"Hoja «{hoja}»")
    elif ext in ("csv", "txt", "tsv"):
        tablas["datos"] = armar_desde_crudo(leer_texto_delimitado(contenido, ext), avisos, "Archivo")
    elif ext == "json":
        try:
            df = pd.read_json(buf)
        except ValueError:
            df = pd.read_json(io.BytesIO(contenido), lines=True)
        tablas["datos"] = preparar_tabla(df, avisos, "Archivo")
    elif ext == "parquet":
        tablas["datos"] = preparar_tabla(pd.read_parquet(buf), avisos, "Archivo")
    elif ext == "dta":
        with pd.read_stata(buf, iterator=True) as lector:
            etiquetas_var = {k: v for k, v in lector.variable_labels().items() if v}
            df = lector.read()
        tablas["datos"] = preparar_tabla(df, avisos, "Archivo")
    elif ext == "sav":
        try:
            import pyreadstat
        except ImportError as e:
            raise ValueError("Para archivos .sav instala el paquete pyreadstat.") from e
        with tempfile.NamedTemporaryFile(suffix=".sav", delete=False) as tmp:
            tmp.write(contenido)
            ruta = tmp.name
        try:
            df, meta = pyreadstat.read_sav(ruta)
        finally:
            os.remove(ruta)
        etiquetas_var = {k: v for k, v in meta.column_names_to_labels.items() if v}
        tablas["datos"] = preparar_tabla(df, avisos, "Archivo")
    else:
        raise ValueError(f"Formato .{ext} sin soporte.")

    datos, notas, diccionario = {}, [], dict(etiquetas_var)
    for nombre_tabla, df in tablas.items():
        if df.empty:
            continue
        tipo = clasificar_tabla(df)
        if tipo == "notas":
            notas += [str(c) for c in df.columns if not str(c).startswith("col_")]
            notas += df.iloc[:, 0].dropna().astype(str).tolist()
        elif tipo == "diccionario":
            col_desc = next(c for c in df.columns[1:] if any(k in normalizar(c) for k in KW_DICC_DESC))
            for var, d in zip(df.iloc[:, 0], df[col_desc]):
                if pd.notna(var) and pd.notna(d):
                    diccionario[str(var).strip()] = str(d).strip()
        else:
            datos[nombre_tabla] = df

    if not datos:
        raise ValueError("El archivo no contiene ninguna tabla con datos analizables.")
    return {"datos": datos, "notas": notas, "diccionario": diccionario, "avisos": avisos}


def hoja_principal(datos: dict) -> str:
    def puntaje(df):
        n_num = sum(pd.api.types.is_numeric_dtype(df[c]) for c in df.columns)
        return len(df) * n_num ** 1.5
    return max(datos, key=lambda h: puntaje(datos[h]))


# ---------------------------------------------------------------------------
# Detección de columnas clave
# ---------------------------------------------------------------------------
def es_numerica(s: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)


def es_codigo_texto(s: pd.Series) -> bool:
    t = s.dropna().astype(str).str.strip()
    if t.empty:
        return False
    return bool(
        t.str.match(r"^0\d+$").mean() > 0.2
        or t.str.match(r"^[\d\-\.]+$").mean() > 0.8
        or (t.str.match(r"^[A-Z]{2,3}$").mean() > 0.9 and t.nunique() > 5)
    )


def es_columna_anios(s: pd.Series) -> bool:
    v = s.dropna()
    return (len(v) > 0 and es_numerica(s) and bool((v % 1 == 0).all())
            and bool(v.between(1800, 2200).all()) and 2 <= v.nunique() <= 150)


def detectar_roles(df: pd.DataFrame) -> dict:
    cols = list(df.columns)
    numericas = [c for c in cols if es_numerica(df[c])]
    fechas = [c for c in cols if pd.api.types.is_datetime64_any_dtype(df[c])]
    booleanas = [c for c in cols if pd.api.types.is_bool_dtype(df[c])]
    texto = [c for c in cols if c not in numericas + fechas + booleanas]

    # Tiempo
    tiempo = None
    for c in [c for c in cols if tokens(c) & KW_TIEMPO]:
        if c in fechas or es_columna_anios(df[c]) or (c in texto and df[c].nunique() <= 400):
            tiempo = c
            break
    if tiempo is None and fechas:
        tiempo = fechas[0]
    if tiempo is None:
        for c in numericas:
            if es_columna_anios(df[c]) and not tokens(c) & KW_CODIGO and df[c].max() - df[c].min() <= 150:
                tiempo = c
                break

    # Entidad
    n_periodos = df[tiempo].nunique() if tiempo else 1
    candidatas = [c for c in texto if c != tiempo and df[c].nunique() >= 3]

    def puntaje(c):
        kw = bool(tokens(c) & KW_ENTIDAD)
        cod = es_codigo_texto(df[c])
        return (kw and not cod, not cod, df[c].nunique())

    candidatas.sort(key=puntaje, reverse=True)
    entidad = None
    if candidatas:
        c = candidatas[0]
        kw_ok, _, nu = puntaje(c)
        if kw_ok or nu >= max(5, 0.5 * len(df) / max(n_periodos, 1)):
            entidad = c

    # Códigos, agrupaciones, indicadores
    codigos, grupos, ignoradas = [], [], []
    for c in texto:
        if c in (entidad, tiempo):
            continue
        nu = df[c].nunique()
        alias_entidad = bool(entidad and nu == df[entidad].nunique()
                             and df.groupby(c)[entidad].nunique().max() == 1)
        if es_codigo_texto(df[c]) or alias_entidad or (nu == len(df) and nu > 50):
            codigos.append(c)
        elif 2 <= nu <= 50:
            grupos.append(c)
        else:
            ignoradas.append(c)
    grupos += [c for c in booleanas if c not in (entidad, tiempo)]

    indicadores = []
    for c in numericas:
        if c == tiempo:
            continue
        nu = df[c].nunique()
        if tokens(c) & KW_CODIGO:
            codigos.append(c)
        elif nu <= 1:
            ignoradas.append(c)
        elif nu == 2:
            grupos.append(c)
        else:
            indicadores.append(c)

    # Estructura
    largo = None
    claves = [k for k in (entidad, tiempo) if k]
    if entidad and claves and df.duplicated(claves).any() and len(indicadores) <= 3:
        for g in sorted(grupos, key=lambda g: df[g].nunique(), reverse=True):
            if df[g].nunique() >= 2 and not df.duplicated(claves + [g]).any():
                largo = g
                break
    if largo:
        estructura = "Formato largo"
    elif entidad and tiempo:
        estructura = "Panel" if df[entidad].duplicated().any() else "Corte transversal con fecha"
    elif tiempo:
        estructura = "Serie de tiempo"
    elif entidad:
        estructura = "Corte transversal"
    else:
        estructura = "Tabla genérica"

    return {"entidad": entidad, "tiempo": tiempo, "grupos": grupos, "numericas": indicadores,
            "codigos": codigos, "ignoradas": ignoradas, "largo": largo, "estructura": estructura}


def pivotar_ancho(df: pd.DataFrame, roles: dict) -> pd.DataFrame:
    claves = [k for k in (roles["entidad"], roles["tiempo"]) if k]
    valores = roles["numericas"]
    ancho = df.pivot_table(index=claves, columns=roles["largo"], values=valores, aggfunc="mean")
    if len(valores) == 1:
        ancho.columns = [str(c) for c in ancho.columns.get_level_values(-1)]
    else:
        ancho.columns = [f"{v} · {c}" for v, c in ancho.columns]
    return ancho.reset_index()


def a_categoria(s: pd.Series) -> pd.Series:
    if es_numerica(s) and (s.dropna() % 1 == 0).all():
        s = s.astype("Int64")
    return s.astype(object).where(s.notna(), SIN_DATO).astype(str)


# ---------------------------------------------------------------------------
# Datos simulados (se usan cuando no hay archivo cargado)
# ---------------------------------------------------------------------------
REGIONES_SIM = {
    "América Latina y el Caribe": (0.0, 0.18), "Europa y Asia Central": (0.9, 0.24),
    "Asia Oriental y Pacífico": (0.5, 0.15), "Medio Oriente y Norte de África": (0.1, 0.12),
    "África Subsahariana": (-1.0, 0.20), "Asia del Sur": (-0.6, 0.07), "Norteamérica": (1.3, 0.04),
}
DICC_SIM = {
    "Pais": "Nombre del territorio (ficticio).",
    "Region": "Región geográfica.",
    "Escolaridad_promedio": "Años promedio de escolaridad de la población adulta.",
    "Cobertura_terciaria": "Tasa bruta de matrícula en educación terciaria (%).",
    "Calidad_educativa": "Puntaje en pruebas estandarizadas (escala 300–600).",
    "Indice_capital_humano": "Índice compuesto de capital humano (0–1).",
    "Complejidad_economica": "Índice de complejidad económica, ECI (−2.5 a 2.5).",
    "Productividad_laboral": "Producto por trabajador (USD PPA).",
    "Gasto_ID": "Gasto en investigación y desarrollo (% del PIB).",
    "Indice_competitividad": "Índice compuesto de competitividad (0–100).",
}


@st.cache_data(show_spinner=False)
def generar_datos(semilla: int, pct_faltantes: float, incluir_atipicos: bool) -> pd.DataFrame:
    rng = np.random.default_rng(semilla)
    n = 150
    nombres = list(REGIONES_SIM)
    probs = np.array([p for _, p in REGIONES_SIM.values()])
    region = rng.choice(nombres, size=n, p=probs / probs.sum())
    hc = np.array([REGIONES_SIM[r][0] for r in region]) + rng.normal(0, 0.8, n)
    comp = 0.75 * hc + rng.normal(0, 0.6, n)

    def ruido(sd):
        return rng.normal(0, sd, n)

    df = pd.DataFrame({
        "Pais": [f"Territorio {i:03d}" for i in range(1, n + 1)],
        "Region": region,
        "Escolaridad_promedio": np.clip(8.5 + 2.2 * hc + ruido(0.9), 2, 14).round(1),
        "Cobertura_terciaria": np.clip(40 + 17 * hc + ruido(9), 2, 100).round(1),
        "Calidad_educativa": np.clip(430 + 45 * hc + ruido(22), 300, 600).round(0),
        "Indice_capital_humano": np.clip(1 / (1 + np.exp(-(0.3 + 0.9 * hc + ruido(0.25)))), 0.25, 0.95).round(3),
        "Complejidad_economica": np.clip(0.8 * comp + ruido(0.45), -2.5, 2.5).round(2),
        "Productividad_laboral": np.exp(10.3 + 0.75 * comp + ruido(0.35)).round(0),
        "Gasto_ID": np.clip(np.exp(-0.3 + 0.65 * comp + ruido(0.4)), 0.05, 5).round(2),
        "Indice_competitividad": np.clip(58 + 9 * comp + ruido(4.5), 25, 90).round(1),
    })
    if incluir_atipicos:
        idx = rng.choice(n, size=4, replace=False)
        df.loc[idx[:2], "Productividad_laboral"] *= 3.5
        df.loc[idx[2], "Cobertura_terciaria"] = 100.0
        df.loc[idx[3], "Gasto_ID"] = 4.9
    if pct_faltantes > 0:
        for col in df.columns[2:]:
            df.loc[rng.random(n) < pct_faltantes / 100, col] = np.nan
    return df


# ---------------------------------------------------------------------------
# Funciones de análisis
# ---------------------------------------------------------------------------
def resumen_descriptivo(df: pd.DataFrame, variables: list) -> pd.DataFrame:
    d = df[variables].describe().T
    d["CV (%)"] = 100 * d["std"] / d["mean"].abs()
    d["Asimetría"] = df[variables].skew()
    d["Curtosis"] = df[variables].kurt()
    d["Faltantes"] = df[variables].isna().sum()
    d = d.rename(columns={"count": "n", "mean": "Media", "std": "Desv. est.", "min": "Mín",
                          "25%": "P25", "50%": "Mediana", "75%": "P75", "max": "Máx"})
    return d.round(3)


def atipicos_iqr(serie: pd.Series, k: float = 1.5) -> pd.Series:
    q1, q3 = serie.quantile([0.25, 0.75])
    iqr = q3 - q1
    return (serie < q1 - k * iqr) | (serie > q3 + k * iqr)


def par_mas_correlacionado(df: pd.DataFrame, variables: list):
    if len(variables) < 2:
        return variables[0], variables[0]
    c = df[variables].corr().abs()
    c = c.where(~np.eye(len(c), dtype=bool))
    pila = c.stack()
    if pila.empty:
        return variables[0], variables[1]
    a, b = pila.idxmax()
    return a, b


def fig_base(fig, alto=420):
    fig.update_layout(height=alto, margin=dict(l=0, r=0, t=30, b=0))
    return fig


# ---------------------------------------------------------------------------
# Barra lateral: fuente de datos
# ---------------------------------------------------------------------------
if "semilla" not in st.session_state:
    st.session_state["semilla"] = 42

with st.sidebar:
    st.header("📂 Datos")
    archivo = st.file_uploader(
        "Cargar archivo de datos",
        type=EXTENSIONES,
        help="CSV, TXT, TSV, Excel, JSON, Parquet, Stata (.dta) o SPSS (.sav). "
             "Admite varias hojas, filas de título sobre el encabezado, coma decimal "
             "y años en columnas.",
    )

if archivo is not None:
    try:
        lectura = leer_archivo(archivo.getvalue(), archivo.name)
    except Exception as e:  # noqa: BLE001
        st.error(f"No fue posible leer «{archivo.name}»: {e}")
        st.stop()
    hojas = list(lectura["datos"])
    with st.sidebar:
        if len(hojas) > 1:
            principal = hoja_principal(lectura["datos"])
            hoja = st.selectbox("Hoja o tabla a analizar", hojas, index=hojas.index(principal),
                                help="Por defecto se elige la tabla con más datos numéricos.")
        else:
            hoja = hojas[0]
    df_original = lectura["datos"][hoja]
    fuente = f"{archivo.name}" + (f" · hoja «{hoja}»" if len(hojas) > 1 else "")
    id_datos = f"{archivo.name}|{hoja}"
else:
    with st.sidebar:
        st.caption("Sin archivo cargado: se muestran datos simulados.")
        with st.expander("⚙️ Parámetros de simulación"):
            st.number_input("Semilla aleatoria", 0, 100_000, step=1, key="semilla")
            st.button("🎲 Generar nuevos datos", width="stretch",
                      on_click=lambda: st.session_state.update(semilla=int(np.random.randint(0, 100_000))))
            pct_faltantes = st.slider("Valores faltantes (%)", 0, 20, 5)
            incluir_atipicos = st.checkbox("Incluir valores atípicos", value=True)
    df_original = generar_datos(st.session_state["semilla"], pct_faltantes, incluir_atipicos)
    lectura = {"notas": [], "diccionario": DICC_SIM, "avisos": []}
    fuente = "Datos simulados de capital humano y competitividad"
    hoja = None
    id_datos = f"sim|{st.session_state['semilla']}"

diccionario = lectura["diccionario"]


def desc(variable) -> str:
    return diccionario.get(str(variable), "")


def k(nombre: str) -> str:
    """Clave de widget ligada al conjunto de datos activo."""
    return f"{nombre}__{id_datos}"


# ---------------------------------------------------------------------------
# Detección y ajuste de columnas clave
# ---------------------------------------------------------------------------
roles = detectar_roles(df_original)
df_trabajo = df_original
avisos = list(lectura["avisos"])

with st.sidebar:
    if roles["largo"]:
        pivotar = st.checkbox(
            f"Pasar a formato ancho (una columna por «{roles['largo']}»)", value=True, key=k("pivot"),
            help="La tabla tiene una fila por entidad, periodo y categoría. "
                 "En formato ancho cada categoría queda como una variable.",
        )
        if pivotar:
            df_trabajo = pivotar_ancho(df_original, roles)
            avisos.append(f"Formato largo convertido a ancho: cada categoría de «{roles['largo']}» es ahora una columna.")
            roles = detectar_roles(df_trabajo)

    with st.expander("🧭 Columnas clave", expanded=True):
        st.caption(f"Estructura detectada: **{roles['estructura']}**. Ajusta si hace falta.")
        cols = list(df_trabajo.columns)
        op_ent = ["(ninguna)"] + [c for c in cols if not es_numerica(df_trabajo[c])]
        entidad = st.selectbox(
            "Entidad (país, departamento, firma…)", op_ent,
            index=op_ent.index(roles["entidad"]) if roles["entidad"] in op_ent else 0, key=k("ent"))
        op_t = ["(ninguna)"] + cols
        tiempo = st.selectbox(
            "Tiempo (año, fecha, periodo)", op_t,
            index=op_t.index(roles["tiempo"]) if roles["tiempo"] in op_t else 0, key=k("t"))
        entidad = None if entidad == "(ninguna)" else entidad
        tiempo = None if tiempo == "(ninguna)" else tiempo

        op_g = [c for c in cols if c not in (entidad, tiempo)]
        grupos = st.multiselect("Agrupaciones (región, sector, indicador binario…)", op_g,
                                default=[g for g in roles["grupos"] if g in op_g], key=k("g"))
        op_n = [c for c in cols if es_numerica(df_trabajo[c]) and c not in (entidad, tiempo, *grupos)]
        numericas = st.multiselect("Indicadores numéricos", op_n,
                                   default=[n for n in roles["numericas"] if n in op_n], key=k("n"))

if not numericas:
    st.error("No hay indicadores numéricos seleccionados. Elige al menos uno en «Columnas clave».")
    st.stop()

df = df_trabajo.copy()
for g in grupos:
    df[g] = a_categoria(df[g])
if entidad:
    df[entidad] = df[entidad].astype(object).where(df[entidad].notna(), SIN_DATO).astype(str)
if tiempo and es_numerica(df[tiempo]) and df[tiempo].notna().all() and (df[tiempo] % 1 == 0).all():
    df[tiempo] = df[tiempo].astype(int)

# Filtros
with st.sidebar:
    st.header("🔎 Filtros")
    if grupos:
        g_filtro = st.selectbox("Filtrar por", ["(sin filtro)"] + grupos, key=k("gf"))
        if g_filtro != "(sin filtro)":
            valores = sorted(df[g_filtro].unique())
            sel = st.multiselect("Valores", valores, default=valores, key=k("gfv"))
            df = df[df[g_filtro].isin(sel)]

    periodo = "Todas las observaciones"
    if tiempo:
        periodos = sorted(df[tiempo].dropna().unique())
        opciones_p = ["Todas las observaciones"]
        if entidad:
            opciones_p.append("Promedio por entidad")
        opciones_p += [str(p) for p in reversed(periodos)]
        periodo = st.selectbox(
            "Periodo para el análisis transversal", opciones_p,
            index=1 if entidad and df[entidad].duplicated().any() else 0, key=k("per"),
            help="Aplica a descriptiva, distribuciones, correlaciones, relaciones, grupos, "
                 "atípicos y ranking. La pestaña de evolución temporal usa todos los periodos.")
    st.divider()
    st.caption(f"Fuente: {fuente}")

if df.empty:
    st.warning("Los filtros dejaron la tabla vacía.")
    st.stop()

# Base de análisis transversal
if periodo == "Promedio por entidad":
    agregacion = {c: "mean" for c in numericas}
    for g in grupos:
        agregacion[g] = lambda s: s.mode().iat[0] if not s.mode().empty else SIN_DATO
    base = df.groupby(entidad, as_index=False).agg(agregacion)
elif tiempo and periodo != "Todas las observaciones":
    base = df[df[tiempo].astype(str) == periodo]
else:
    base = df

agrupado = periodo == "Todas las observaciones" and entidad is not None and base[entidad].duplicated().any()
hover_name = entidad
hover_data = [tiempo] if (tiempo and tiempo in base.columns and periodo == "Todas las observaciones") else None

# ---------------------------------------------------------------------------
# Encabezado
# ---------------------------------------------------------------------------
st.title("📊 Análisis exploratorio de datos económicos")
st.markdown(f"**Fuente:** {fuente}  \n**Base transversal:** {periodo.lower() if periodo[0].isalpha() else 'año ' + periodo}")
if archivo is None:
    st.info("Carga un archivo en la barra lateral para analizar tus propios datos. "
            "Mientras tanto se muestran 150 territorios simulados.", icon="📂")

kp = st.columns(6)
kp[0].metric("Filas", f"{len(df):,}")
kp[1].metric("Indicadores", f"{len(numericas)}")
kp[2].metric("Entidades", f"{df[entidad].nunique():,}" if entidad else "—")
if tiempo:
    p_ok = df[tiempo].dropna()
    kp[3].metric("Periodos", f"{p_ok.nunique()}", help=f"{p_ok.min()} – {p_ok.max()}")
else:
    kp[3].metric("Periodos", "—")
kp[4].metric("Celdas faltantes", f"{100 * df[numericas].isna().mean().mean():.1f} %")
kp[5].metric("Estructura", roles["estructura"] if not (entidad != roles["entidad"] or tiempo != roles["tiempo"]) else "Ajustada")

nombres_tabs = ["🗂️ Datos", "🧹 Calidad", "📋 Descriptiva", "📈 Distribuciones", "🔗 Correlaciones",
                "🎯 Relaciones", "🌍 Grupos", "⚠️ Atípicos", "🏆 Ranking"]
if tiempo:
    nombres_tabs.insert(5, "⏳ Evolución temporal")
tabs = dict(zip(nombres_tabs, st.tabs(nombres_tabs)))

# ---------------------------------------------------------------------------
# Datos
# ---------------------------------------------------------------------------
with tabs["🗂️ Datos"]:
    if avisos:
        for a in avisos:
            st.caption(f"ℹ️ {a}")
    if lectura["notas"]:
        with st.expander("📝 Notas incluidas en el archivo"):
            for n in lectura["notas"]:
                st.markdown(f"- {n}")

    st.subheader("Columnas y rol asignado")
    rol_de = {}
    for c in df_trabajo.columns:
        if c == entidad:
            rol_de[c] = "Entidad"
        elif c == tiempo:
            rol_de[c] = "Tiempo"
        elif c in grupos:
            rol_de[c] = "Agrupación"
        elif c in numericas:
            rol_de[c] = "Indicador"
        elif c in roles["codigos"]:
            rol_de[c] = "Código (excluido)"
        else:
            rol_de[c] = "Sin uso"
    tabla_roles = pd.DataFrame({
        "Columna": list(df_trabajo.columns),
        "Rol": [rol_de[c] for c in df_trabajo.columns],
        "Tipo": [str(df_trabajo[c].dtype) for c in df_trabajo.columns],
        "Valores únicos": [df_trabajo[c].nunique() for c in df_trabajo.columns],
        "% faltante": [round(100 * df_trabajo[c].isna().mean(), 1) for c in df_trabajo.columns],
        "Descripción": [desc(c) for c in df_trabajo.columns],
    })
    st.dataframe(tabla_roles, width="stretch", hide_index=True, height=min(420, 38 + 35 * len(tabla_roles)))

    st.subheader("Vista de la tabla")
    st.dataframe(df, width="stretch", height=360, hide_index=True)
    st.download_button("⬇️ Descargar tabla limpia (CSV)", df.to_csv(index=False).encode("utf-8"),
                       file_name="datos_limpios.csv", mime="text/csv")

# ---------------------------------------------------------------------------
# Calidad de datos
# ---------------------------------------------------------------------------
with tabs["🧹 Calidad"]:
    c1, c2 = st.columns([2, 1])
    with c1:
        st.subheader("Valores faltantes por indicador")
        falt = df[numericas].isna().mean().mul(100).sort_values().reset_index()
        falt.columns = ["Indicador", "% faltante"]
        fig = px.bar(falt, x="% faltante", y="Indicador", orientation="h", text_auto=".0f",
                     color="% faltante", color_continuous_scale="Reds", range_color=[0, 100])
        fig.update_layout(yaxis_title=None, coloraxis_showscale=False)
        st.plotly_chart(fig_base(fig, max(320, 22 * len(numericas))), width="stretch")
    with c2:
        st.subheader("Chequeos")
        st.metric("Filas duplicadas completas", int(df.duplicated().sum()))
        if entidad and tiempo:
            dup = int(df.duplicated([entidad, tiempo]).sum())
            st.metric("Duplicados entidad–periodo", dup,
                      help="Más de una fila para la misma entidad y periodo.")
        if entidad:
            st.metric("Entidades", df[entidad].nunique())
        st.metric("Indicadores con más de 50 % faltante", int((df[numericas].isna().mean() > 0.5).sum()))

    if tiempo:
        st.subheader("Cobertura por periodo (% de observaciones con dato)")
        cobertura = df.groupby(tiempo)[numericas].apply(lambda g: g.notna().mean() * 100).T
        fig = px.imshow(cobertura, text_auto=".0f" if cobertura.size <= 700 else False,
                        color_continuous_scale="Blues", zmin=0, zmax=100, aspect="auto",
                        labels=dict(color="% con dato"))
        fig.update_xaxes(type="category")
        st.plotly_chart(fig_base(fig, max(360, 24 * len(numericas))), width="stretch")
        st.caption("Los huecos verticales señalan años sin publicación; los horizontales, indicadores con cobertura parcial.")

    if entidad:
        st.subheader("Entidades con menos datos")
        compl = (df.groupby(entidad)[numericas].apply(lambda g: g.notna().mean().mean() * 100)
                 .sort_values().reset_index())
        compl.columns = [entidad, "% de celdas con dato"]
        st.dataframe(compl.head(15).round(1), width="stretch", hide_index=True)

# ---------------------------------------------------------------------------
# Descriptiva
# ---------------------------------------------------------------------------
with tabs["📋 Descriptiva"]:
    st.subheader("Estadística descriptiva")
    st.dataframe(resumen_descriptivo(base, numericas), width="stretch")
    st.caption("Asimetría mayor a 1 en valor absoluto indica sesgo marcado; curtosis (exceso) mayor a 3, "
               "colas pesadas. CV = coeficiente de variación.")
    if grupos:
        st.subheader("Medias por grupo")
        g_desc = st.selectbox("Agrupar por", grupos, key=k("gdesc"))
        st.dataframe(base.groupby(g_desc)[numericas].mean().round(3), width="stretch")

# ---------------------------------------------------------------------------
# Distribuciones
# ---------------------------------------------------------------------------
with tabs["📈 Distribuciones"]:
    st.subheader("Distribución de un indicador")
    c1, c2, c3 = st.columns([2, 1, 1])
    var = c1.selectbox("Indicador", numericas, key=k("dvar"))
    serie = base[var].dropna()
    positivo = bool(len(serie) and (serie > 0).all())
    bins = c2.slider("Intervalos", 5, 60, 20, key=k("dbins"))
    log_x = c3.checkbox("Escala log10", value=positivo and abs(serie.skew()) > 2, disabled=not positivo, key=k("dlog"))
    if desc(var):
        st.caption(desc(var))
    if serie.empty:
        st.info("Este indicador no tiene datos en la base seleccionada.")
    else:
        datos_h = pd.DataFrame({var: np.log10(serie) if log_x else serie})
        fig = px.histogram(datos_h, x=var, nbins=bins, marginal="box", color_discrete_sequence=["#2E6F9E"],
                           labels={var: f"log10({var})" if log_x else var})
        fig.update_layout(bargap=0.05)
        st.plotly_chart(fig_base(fig), width="stretch")
        m = st.columns(6)
        m[0].metric("n", f"{len(serie)}")
        m[1].metric("Media", f"{serie.mean():,.3g}")
        m[2].metric("Mediana", f"{serie.median():,.3g}")
        m[3].metric("Desv. est.", f"{serie.std():,.3g}")
        m[4].metric("Asimetría", f"{serie.skew():.2f}")
        m[5].metric("Curtosis", f"{serie.kurt():.2f}")

    st.subheader("Vista conjunta")
    sel_grid = st.multiselect("Indicadores", numericas, default=numericas[:8], key=k("dgrid"))
    if sel_grid:
        largo = base[sel_grid].melt(var_name="Indicador", value_name="Valor").dropna()
        fig = px.histogram(largo, x="Valor", facet_col="Indicador", facet_col_wrap=4, nbins=20,
                           color_discrete_sequence=["#2E6F9E"], facet_row_spacing=0.08)
        fig.update_xaxes(matches=None, showticklabels=True)
        fig.update_yaxes(matches=None)
        fig.for_each_annotation(lambda a: a.update(text=a.text.split("=", 1)[-1]))
        st.plotly_chart(fig_base(fig, 230 * int(np.ceil(len(sel_grid) / 4)) + 40), width="stretch")

# ---------------------------------------------------------------------------
# Correlaciones
# ---------------------------------------------------------------------------
with tabs["🔗 Correlaciones"]:
    st.subheader("Matriz de correlaciones")
    c1, c2 = st.columns([1, 3])
    metodo = c1.radio("Método", ["pearson", "spearman"], key=k("cmet"),
                      help="Spearman usa rangos y resiste mejor la asimetría y los atípicos.")
    por_defecto = (base[numericas].notna().mean().sort_values(ascending=False).index[:15].tolist())
    sel_corr = c2.multiselect("Indicadores", numericas, default=por_defecto, key=k("cvars"))
    if len(sel_corr) >= 2:
        corr = base[sel_corr].corr(method=metodo, min_periods=5)
        fig = px.imshow(corr, text_auto=".2f" if len(sel_corr) <= 15 else False,
                        color_continuous_scale="RdBu", zmin=-1, zmax=1, aspect="auto")
        st.plotly_chart(fig_base(fig, max(460, 30 * len(sel_corr))), width="stretch")
        if agrupado:
            st.caption("⚠️ Correlación con todas las observaciones del panel: mezcla variación entre entidades "
                       "y dentro de cada entidad en el tiempo. Elige un año o el promedio por entidad para un corte transversal.")

        st.subheader("Pares con mayor asociación")
        pares = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1)).stack().reset_index()
        pares.columns = ["Indicador A", "Indicador B", "Correlación"]
        n_pares = base[sel_corr].notna()
        pares["n"] = [int((n_pares[a] & n_pares[b]).sum()) for a, b in zip(pares["Indicador A"], pares["Indicador B"])]
        pares = pares.reindex(pares["Correlación"].abs().sort_values(ascending=False).index)
        st.dataframe(pares.head(15).round(3), width="stretch", hide_index=True)
    else:
        st.info("Selecciona al menos dos indicadores.")

# ---------------------------------------------------------------------------
# Evolución temporal
# ---------------------------------------------------------------------------
if tiempo:
    with tabs["⏳ Evolución temporal"]:
        st.subheader("Trayectoria de un indicador")
        cobertura_t = df.groupby(tiempo)[numericas].count().gt(0).sum().sort_values(ascending=False)
        var_t = st.selectbox("Indicador", numericas, index=numericas.index(cobertura_t.index[0]), key=k("tvar"))
        if desc(var_t):
            st.caption(desc(var_t))
        d_t = df[[c for c in (entidad, tiempo, var_t) if c]].dropna(subset=[var_t])

        resumen_t = d_t.groupby(tiempo)[var_t].agg(
            Media="mean", Mediana="median", P25=lambda s: s.quantile(0.25),
            P75=lambda s: s.quantile(0.75), n="count").reset_index()
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=resumen_t[tiempo], y=resumen_t["P75"], line=dict(width=0), showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=resumen_t[tiempo], y=resumen_t["P25"], fill="tonexty", line=dict(width=0),
                                 fillcolor="rgba(46,111,158,0.18)", name="Rango P25–P75"))
        fig.add_trace(go.Scatter(x=resumen_t[tiempo], y=resumen_t["Media"], mode="lines+markers", name="Media",
                                 line=dict(color="#2E6F9E")))
        fig.add_trace(go.Scatter(x=resumen_t[tiempo], y=resumen_t["Mediana"], mode="lines+markers", name="Mediana",
                                 line=dict(color="#C0504D", dash="dash")))
        fig.update_layout(yaxis_title=var_t, xaxis_title=tiempo)
        st.plotly_chart(fig_base(fig, 380), width="stretch")

        if entidad:
            st.subheader("Comparación entre entidades")
            orden = d_t.groupby(entidad)[var_t].mean().sort_values(ascending=False)
            ents = st.multiselect("Entidades", orden.index.tolist(), default=orden.index[:5].tolist(), key=k("tents"))
            if ents:
                fig = px.line(d_t[d_t[entidad].isin(ents)].sort_values(tiempo), x=tiempo, y=var_t,
                              color=entidad, markers=True, color_discrete_sequence=PALETA)
                st.plotly_chart(fig_base(fig, 420), width="stretch")

            st.subheader("Cambio entre dos periodos")
            per_var = sorted(d_t[tiempo].unique())
            if len(per_var) >= 2:
                c1, c2 = st.columns(2)
                p0 = c1.selectbox("Periodo inicial", per_var, index=0, key=k("tp0"))
                p1 = c2.selectbox("Periodo final", per_var, index=len(per_var) - 1, key=k("tp1"))
                ancho = d_t.pivot_table(index=entidad, columns=tiempo, values=var_t, aggfunc="mean")
                if p0 != p1 and p0 in ancho and p1 in ancho:
                    cambio = pd.DataFrame({"Inicial": ancho[p0], "Final": ancho[p1]}).dropna()
                    cambio["Cambio %"] = 100 * (cambio["Final"] / cambio["Inicial"] - 1)
                    try:
                        anios_dif = float(p1) - float(p0)
                        if anios_dif > 0 and (cambio[["Inicial", "Final"]] > 0).all().all():
                            cambio["Crec. anual compuesto %"] = 100 * ((cambio["Final"] / cambio["Inicial"]) ** (1 / anios_dif) - 1)
                    except (TypeError, ValueError):
                        pass
                    cambio = cambio.replace([np.inf, -np.inf], np.nan).dropna(subset=["Cambio %"])
                    cambio = cambio.sort_values("Cambio %", ascending=False).reset_index()
                    fig = px.bar(cambio, x="Cambio %", y=entidad, orientation="h",
                                 color="Cambio %", color_continuous_scale="RdBu", color_continuous_midpoint=0)
                    fig.update_layout(yaxis=dict(categoryorder="total ascending"), yaxis_title=None,
                                      coloraxis_showscale=False)
                    st.plotly_chart(fig_base(fig, max(360, 20 * len(cambio))), width="stretch")
                    with st.expander("Tabla de cambios"):
                        st.dataframe(cambio.round(3), width="stretch", hide_index=True)
                else:
                    st.info("Elige dos periodos distintos con datos.")

# ---------------------------------------------------------------------------
# Relaciones bivariadas
# ---------------------------------------------------------------------------
with tabs["🎯 Relaciones"]:
    st.subheader("Dispersión con recta de ajuste (MCO)")
    x0, y0 = par_mas_correlacionado(base, numericas)
    c1, c2, c3, c4 = st.columns(4)
    x_var = c1.selectbox("Eje X", numericas, index=numericas.index(x0), key=k("rx"))
    y_var = c2.selectbox("Eje Y", numericas, index=numericas.index(y0), key=k("ry"))
    op_color = ["(ninguno)"] + grupos + ([tiempo] if hover_data else [])
    color = c3.selectbox("Color", op_color, key=k("rc"))
    sub = base.dropna(subset=list({x_var, y_var}))
    pos_x, pos_y = bool(len(sub) and (sub[x_var] > 0).all()), bool(len(sub) and (sub[y_var] > 0).all())
    with c4:
        log_x = st.checkbox("X en log", disabled=not pos_x, key=k("rlx"))
        log_y = st.checkbox("Y en log", disabled=not pos_y, key=k("rly"))
    st.caption(" · ".join(f"**{v}**: {desc(v)}" for v in dict.fromkeys([x_var, y_var]) if desc(v)))

    if len(sub) > 2 and sub[x_var].nunique() > 1:
        fig = px.scatter(sub, x=x_var, y=y_var, color=None if color == "(ninguno)" else color,
                         hover_name=hover_name, hover_data=hover_data, log_x=log_x, log_y=log_y,
                         color_discrete_sequence=PALETA)
        xs_fit = np.log10(sub[x_var]) if log_x else sub[x_var]
        ys_fit = np.log10(sub[y_var]) if log_y else sub[y_var]
        pendiente, intercepto = np.polyfit(xs_fit, ys_fit, 1)
        malla = np.linspace(xs_fit.min(), xs_fit.max(), 100)
        recta = intercepto + pendiente * malla
        fig.add_scatter(x=10 ** malla if log_x else malla, y=10 ** recta if log_y else recta,
                        mode="lines", name="Ajuste MCO", line=dict(color="black", dash="dash"))
        st.plotly_chart(fig_base(fig, 500), width="stretch")
        r = np.corrcoef(xs_fit, ys_fit)[0, 1]
        m = st.columns(4)
        m[0].metric("Correlación (r)", f"{r:.3f}")
        m[1].metric("R²", f"{r ** 2:.3f}")
        m[2].metric("Pendiente", f"{pendiente:.4g}", help="En unidades de los ejes (log10 si aplica).")
        m[3].metric("Observaciones", f"{len(sub)}")
        if agrupado:
            st.caption("⚠️ Observaciones de varios periodos por entidad: no son independientes entre sí.")
    else:
        st.info("No hay suficientes observaciones con dato en ambos indicadores.")

    st.subheader("Matriz de dispersión")
    sel_m = st.multiselect("Indicadores (hasta 6 recomendado)", numericas,
                           default=list(dict.fromkeys([x_var, y_var] + numericas))[:4], key=k("rmat"))
    if len(sel_m) >= 2:
        fig = px.scatter_matrix(base, dimensions=sel_m, color=None if color == "(ninguno)" else color,
                                hover_name=hover_name, color_discrete_sequence=PALETA)
        fig.update_traces(diagonal_visible=False, marker=dict(size=4))
        st.plotly_chart(fig_base(fig, 650), width="stretch")

# ---------------------------------------------------------------------------
# Comparación por grupos
# ---------------------------------------------------------------------------
with tabs["🌍 Grupos"]:
    op_grupo = grupos + ([entidad] if agrupado else [])
    if not op_grupo:
        st.info("No hay columnas de agrupación. Asigna una en «Columnas clave» (barra lateral).")
    else:
        c1, c2 = st.columns(2)
        g_sel = c1.selectbox("Agrupar por", op_grupo, key=k("gg"))
        var_g = c2.selectbox("Indicador", numericas, key=k("gv"))
        orden = base.groupby(g_sel)[var_g].median().sort_values(ascending=False).index.tolist()
        fig = px.box(base, x=g_sel, y=var_g, color=g_sel, points="all", hover_name=hover_name,
                     category_orders={g_sel: orden}, color_discrete_sequence=PALETA)
        fig.update_layout(showlegend=False, xaxis_title=None)
        st.plotly_chart(fig_base(fig, 480), width="stretch")
        st.dataframe(base.groupby(g_sel)[var_g]
                     .agg(n="count", Media="mean", Mediana="median", Desv="std", Mín="min", Máx="max")
                     .loc[orden].round(3), width="stretch")

        st.subheader("Perfil estandarizado por grupo (puntajes z)")
        z = (base[numericas] - base[numericas].mean()) / base[numericas].std()
        perfil = z.assign(**{g_sel: base[g_sel]}).groupby(g_sel)[numericas].mean()
        fig = px.imshow(perfil, text_auto=".2f" if perfil.size <= 200 else False,
                        color_continuous_scale="RdBu", zmin=-1.5, zmax=1.5, aspect="auto")
        st.plotly_chart(fig_base(fig, max(360, 26 * len(perfil))), width="stretch")
        st.caption("Valores positivos: el grupo supera el promedio de la base en ese indicador.")

# ---------------------------------------------------------------------------
# Atípicos
# ---------------------------------------------------------------------------
with tabs["⚠️ Atípicos"]:
    st.subheader("Detección de valores atípicos")
    c1, c2 = st.columns(2)
    metodo_at = c1.radio("Método", ["Rango intercuartílico (IQR)", "Puntaje z"], horizontal=True, key=k("am"))
    if metodo_at.startswith("Rango"):
        kk = c2.slider("Multiplicador k del IQR", 1.0, 3.0, 1.5, 0.1, key=k("ak"))
        banderas = base[numericas].apply(lambda s: atipicos_iqr(s, kk))
    else:
        umbral = c2.slider("Umbral |z|", 2.0, 4.0, 3.0, 0.1, key=k("az"))
        banderas = ((base[numericas] - base[numericas].mean()) / base[numericas].std()).abs() > umbral
    resumen_at = banderas.sum().sort_values(ascending=False).reset_index()
    resumen_at.columns = ["Indicador", "Atípicos"]
    fig = px.bar(resumen_at, x="Indicador", y="Atípicos", text_auto=True, color_discrete_sequence=["#C0504D"])
    st.plotly_chart(fig_base(fig, 360), width="stretch")
    var_at = st.selectbox("Ver observaciones atípicas en", resumen_at["Indicador"].tolist(), key=k("av"))
    cols_at = [c for c in (entidad, tiempo) if c and c in base.columns] + grupos[:2] + [var_at]
    st.dataframe(base.loc[banderas[var_at], list(dict.fromkeys(cols_at))].sort_values(var_at, ascending=False),
                 width="stretch", hide_index=True)

# ---------------------------------------------------------------------------
# Ranking
# ---------------------------------------------------------------------------
with tabs["🏆 Ranking"]:
    st.subheader("Ranking")
    c1, c2, c3 = st.columns(3)
    var_r = c1.selectbox("Indicador", numericas, key=k("kv"))
    n_top = c2.slider("Número de posiciones", 5, 40, 15, key=k("kn"))
    sentido = c3.radio("Mostrar", ["Más altos", "Más bajos"], horizontal=True, key=k("ks"))
    etiqueta = entidad if entidad else "Fila"
    if entidad and base[entidad].duplicated().any():
        datos_r = base.groupby(entidad, as_index=False)[var_r].mean()
        st.caption("Varias observaciones por entidad: el ranking usa el promedio de cada una.")
    elif entidad:
        datos_r = base[[entidad, var_r] + ([grupos[0]] if grupos else [])]
    else:
        datos_r = base[[var_r]].reset_index().rename(columns={"index": "Fila"})
        datos_r["Fila"] = datos_r["Fila"].astype(str)
    datos_r = datos_r.dropna(subset=[var_r]).sort_values(var_r, ascending=(sentido == "Más bajos")).head(n_top)
    color_r = grupos[0] if (grupos and grupos[0] in datos_r.columns) else None
    fig = px.bar(datos_r, x=var_r, y=etiqueta, color=color_r, orientation="h", color_discrete_sequence=PALETA)
    fig.update_layout(yaxis=dict(categoryorder="total ascending" if sentido == "Más altos" else "total descending"),
                      yaxis_title=None)
    st.plotly_chart(fig_base(fig, max(380, 26 * len(datos_r))), width="stretch")
