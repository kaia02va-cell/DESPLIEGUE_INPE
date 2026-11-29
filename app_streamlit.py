# -*- coding: utf-8 -*-
"""
Created on Sat Nov 28 12:25:20 2026

@author: User
"""

"""
Sistema de Clasificación Delictiva INPE - Aplicación Web con Streamlit
"""

import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st

# ============================================================================
# 01. CONFIGURACIÓN GENERAL
# ============================================================================

st.set_page_config(
    page_title="Sistema de Clasificación Delictiva INPE",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent
MODELO_PATH = BASE_DIR / "modelo_inpe_mejor.joblib"
ESQUEMA_PATH = BASE_DIR / "esquema_inpe.json"
IMG_CM_PATH = BASE_DIR / "matriz_confusion_inpe.png"
IMG_IMP_PATH = BASE_DIR / "importancia_variables_inpe.png"

# ============================================================================
# 02. ESTILOS VISUALES (ALTO CONTRASTE Y DISEÑO EJECUTIVO)
# ============================================================================

st.markdown("""
<style>
    .stApp {
        background-color: #F3F6F4;
        color: #162621;
    }

    .main .block-container {
        padding-top: 1.8rem;
        padding-bottom: 2.5rem;
        max-width: 1280px;
    }

    /* Encabezado principal */
    .hero-banner {
        background: linear-gradient(125deg, #13332C 0%, #1E4E42 58%, #2B6656 100%);
        padding: 28px 34px;
        border-radius: 16px;
        margin-bottom: 22px;
        color: #FFFFFF;
        box-shadow: 0 10px 25px rgba(19, 51, 44, 0.14);
        border-bottom: 4px solid #C5A059;
    }

    .hero-badge {
        display: inline-block;
        background-color: rgba(197, 160, 89, 0.22);
        color: #F6E2B3;
        border: 1px solid rgba(197, 160, 89, 0.55);
        padding: 4px 12px;
        border-radius: 999px;
        font-size: 12px;
        font-weight: 600;
        letter-spacing: 0.4px;
        margin-bottom: 10px;
    }

    .hero-title {
        color: #FFFFFF !important;
        font-size: 30px;
        font-weight: 700;
        margin: 0 0 8px 0;
        line-height: 1.2;
    }

    .hero-subtitle {
        color: #E3EFEA !important;
        font-size: 15px;
        margin: 0;
        line-height: 1.5;
        max-width: 920px;
    }

    /* Títulos de sección */
    .section-header {
        color: #13332C;
        font-size: 18px;
        font-weight: 700;
        border-left: 4px solid #C5A059;
        padding: 4px 0 4px 12px;
        margin: 18px 0 14px 0;
        background-color: #FFFFFF;
        border-radius: 0 8px 8px 0;
        box-shadow: 0 2px 6px rgba(0, 0, 0, 0.03);
    }

    /* Garantizar contraste de etiquetas y textos de widgets */
    label[data-testid="stWidgetLabel"],
    label[data-testid="stWidgetLabel"] p,
    .stMarkdown p,
    .stMarkdown li {
        color: #162621 !important;
    }

    label[data-testid="stWidgetLabel"] {
        font-weight: 600 !important;
        font-size: 14px !important;
    }

    /* Tarjetas de resultado */
    .prediction-box {
        background-color: #FFFFFF;
        border-radius: 14px;
        padding: 24px;
        border: 1px solid #D8E2DD;
        box-shadow: 0 6px 18px rgba(19, 51, 44, 0.06);
        text-align: center;
    }

    .prediction-label {
        font-size: 12px;
        font-weight: 700;
        letter-spacing: 1px;
        text-transform: uppercase;
        color: #5A6B64;
        margin-bottom: 10px;
    }

    .badge-robo {
        display: inline-block;
        background-color: #E6F4EC;
        color: #1B5E3A;
        border: 1px solid #9AD0B2;
        padding: 10px 20px;
        border-radius: 10px;
        font-size: 23px;
        font-weight: 800;
        margin: 6px 0 10px 0;
    }

    .badge-sexual {
        display: inline-block;
        background-color: #FDECEC;
        color: #9B2C2C;
        border: 1px solid #F5B5B5;
        padding: 10px 20px;
        border-radius: 10px;
        font-size: 23px;
        font-weight: 800;
        margin: 6px 0 10px 0;
    }

    .badge-otra {
        display: inline-block;
        background-color: #EEF2F6;
        color: #1E3A5F;
        border: 1px solid #BCCCDC;
        padding: 10px 20px;
        border-radius: 10px;
        font-size: 22px;
        font-weight: 800;
        margin: 6px 0 10px 0;
    }

    .prediction-sub {
        font-size: 13px;
        color: #5A6B64;
        margin: 6px 0 0 0;
    }

    /* Botones */
    div.stButton > button,
    div[data-testid="stFormSubmitButton"] > button {
        background-color: #1A4A3E;
        color: #FFFFFF !important;
        border-radius: 9px;
        border: none;
        height: 46px;
        font-weight: 600;
        transition: all 0.2s ease;
    }

    div.stButton > button:hover,
    div[data-testid="stFormSubmitButton"] > button:hover {
        background-color: #B69148;
        color: #FFFFFF !important;
    }

    .app-footer {
        text-align: center;
        color: #5E6E67;
        font-size: 12px;
        padding: 24px 10px 8px 10px;
    }
</style>
""", unsafe_allow_html=True)


# ============================================================================
# 03. CARGA DE ARTEFACTOS
# ============================================================================

@st.cache_resource
def cargar_modelo_y_esquema():
    modelo = joblib.load(MODELO_PATH)
    with open(ESQUEMA_PATH, "r", encoding="utf-8") as f:
        esquema = json.load(f)
    return modelo, esquema


if not MODELO_PATH.exists() or not ESQUEMA_PATH.exists():
    st.error(
        "No se encontraron 'modelo_inpe_mejor.joblib' o 'esquema_inpe.json' "
        f"en la carpeta: {BASE_DIR}"
    )
    st.stop()

try:
    modelo, esquema = cargar_modelo_y_esquema()
except Exception as exc:
    st.error(f"Error al cargar el modelo o el esquema: {exc}")
    st.stop()

FEATURES = esquema["features"]
NUM_FEATURES = esquema["num_features"]
CAT_FEATURES = esquema["cat_features"]
CATEGORIAS = esquema["categorias_validas"]
RANGOS = esquema["rangos_numericos"]
CLASES_ESQUEMA = esquema["clases"]
CLASES_MODELO = list(getattr(modelo, "classes_", CLASES_ESQUEMA))

feature_names_modelo = getattr(modelo, "feature_names_in_", None)
if feature_names_modelo is not None and list(feature_names_modelo) != FEATURES:
    st.error("El orden o nombre de variables del modelo no coincide con 'esquema_inpe.json'.")
    st.stop()

# ============================================================================
# 04. ESTADO DE SESIÓN Y RESETEO SEGURO
# ============================================================================

def obtener_valores_iniciales() -> dict:
    return {
        "INGRESOS": int(round(float(RANGOS["INGRESOS"]["mediana"]))),
        "EDAD": int(round(float(RANGOS["EDAD"]["mediana"]))),
        "SITUACION_JURIDICA": CATEGORIAS["SITUACION_JURIDICA"][0],
        "GENERO": CATEGORIAS["GENERO"][0],
        "NACIONALIDAD": CATEGORIAS["NACIONALIDAD"][0],
        "ESTADO_CIVIL": CATEGORIAS["ESTADO_CIVIL"][0],
        "GRADO_DE_INSTRUCCION": CATEGORIAS["GRADO_DE_INSTRUCCION"][0],
        "OCUPACION_GENERICO": CATEGORIAS["OCUPACION_GENERICO"][0],
        "OCUPACION_ESPECIFICO": CATEGORIAS["OCUPACION_ESPECIFICO"][0],
    }


VALORES_INICIALES = obtener_valores_iniciales()

if "form_nonce" not in st.session_state:
    st.session_state["form_nonce"] = 0

if "ultima_prediccion" not in st.session_state:
    st.session_state["ultima_prediccion"] = None


def k(campo: str) -> str:
    """Genera una clave única por versión del formulario para evitar colisiones de estado."""
    return f"{campo}_{st.session_state['form_nonce']}"


def inicializar_campos_version_actual() -> None:
    for campo, valor in VALORES_INICIALES.items():
        clave = k(campo)
        if clave not in st.session_state:
            st.session_state[clave] = valor


def limpiar_formulario_callback() -> None:
    """Se ejecuta antes de instanciar los widgets en el siguiente ciclo."""
    st.session_state["form_nonce"] += 1
    st.session_state["ultima_prediccion"] = None
    for campo, valor in VALORES_INICIALES.items():
        st.session_state[k(campo)] = valor


inicializar_campos_version_actual()

# ============================================================================
# 05. BARRA LATERAL Y ENCABEZADO
# ============================================================================

with st.sidebar:
    st.markdown("### 📌 Ficha Técnica del Modelo")
    st.write(f"**Algoritmo ganador:** {esquema.get('modelo_ganador', 'N/D')}")
    st.write(f"**Clase positiva:** {esquema.get('clase_positiva', 'N/D')}")
    st.write(f"**Total variables:** {len(FEATURES)}")
    st.write(f"**Numéricas:** {len(NUM_FEATURES)} | **Categóricas:** {len(CAT_FEATURES)}")
    st.divider()
    st.caption(
        "Herramienta de apoyo estadístico para clasificación de registros. "
        "No reemplaza criterios legales ni periciales."
    )

st.markdown(f"""
<div class="hero-banner">
    <div class="hero-badge">ANALÍTICA PENITENCIARIA · MACHINE LEARNING</div>
    <h1 class="hero-title">⚖️ Sistema de Clasificación Delictiva INPE</h1>
    <p class="hero-subtitle">
        Clasificación estadística de registros delictivos (<strong>ROBO Y HURTO</strong> vs.
        <strong>DELITOS SEXUALES</strong>) a partir de variables penitenciarias,
        sociodemográficas, educativas y laborales.
    </p>
</div>
""", unsafe_allow_html=True)

# ============================================================================
# 06. PESTAÑAS PRINCIPALES
# ============================================================================

tab_pred, tab_diag = st.tabs([
    "🎯 Clasificación de Caso",
    "📊 Diagnóstico Estadístico del Modelo"
])

with tab_pred:
    st.markdown('<div class="section-header">01. INFORMACIÓN PENITENCIARIA</div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)

    with c1:
        ingresos = st.number_input(
            "Número de ingresos",
            min_value=int(float(RANGOS["INGRESOS"]["min"])),
            max_value=int(float(RANGOS["INGRESOS"]["max"])),
            step=1,
            key=k("INGRESOS"),
            help="Cantidad de ingresos registrados en el sistema."
        )
        situacion = st.selectbox(
            "Situación jurídica",
            options=CATEGORIAS["SITUACION_JURIDICA"],
            key=k("SITUACION_JURIDICA")
        )

    with c2:
        edad = st.number_input(
            "Edad",
            min_value=int(float(RANGOS["EDAD"]["min"])),
            max_value=int(float(RANGOS["EDAD"]["max"])),
            step=1,
            key=k("EDAD"),
            help="Edad registrada en años."
        )
        genero = st.selectbox(
            "Género",
            options=CATEGORIAS["GENERO"],
            key=k("GENERO")
        )

    st.markdown('<div class="section-header">02. INFORMACIÓN SOCIODEMOGRÁFICA</div>', unsafe_allow_html=True)
    c3, c4 = st.columns(2)

    with c3:
        nacionalidad = st.selectbox(
            "Nacionalidad",
            options=CATEGORIAS["NACIONALIDAD"],
            key=k("NACIONALIDAD")
        )
        estado_civil = st.selectbox(
            "Estado civil",
            options=CATEGORIAS["ESTADO_CIVIL"],
            key=k("ESTADO_CIVIL")
        )

    with c4:
        instruccion = st.selectbox(
            "Grado de instrucción",
            options=CATEGORIAS["GRADO_DE_INSTRUCCION"],
            key=k("GRADO_DE_INSTRUCCION")
        )

    st.markdown('<div class="section-header">03. INFORMACIÓN LABORAL</div>', unsafe_allow_html=True)
    c5, c6 = st.columns(2)

    with c5:
        ocupacion_generico = st.selectbox(
            "Ocupación genérica",
            options=CATEGORIAS["OCUPACION_GENERICO"],
            key=k("OCUPACION_GENERICO")
        )

    with c6:
        ocupacion_especifico = st.selectbox(
            "Ocupación específica",
            options=CATEGORIAS["OCUPACION_ESPECIFICO"],
            key=k("OCUPACION_ESPECIFICO")
        )

    st.markdown("<br>", unsafe_allow_html=True)
    b1, b2 = st.columns(2)

    with b1:
        predecir_click = st.button("⚡ Generar Predicción", use_container_width=True)

    with b2:
        st.button(
            "↻ Limpiar y Nueva Predicción",
            use_container_width=True,
            on_click=limpiar_formulario_callback
        )

    if predecir_click:
        registro = pd.DataFrame([{
            "INGRESOS": ingresos,
            "EDAD": edad,
            "SITUACION_JURIDICA": situacion,
            "GENERO": genero,
            "NACIONALIDAD": nacionalidad,
            "ESTADO_CIVIL": estado_civil,
            "GRADO_DE_INSTRUCCION": instruccion,
            "OCUPACION_GENERICO": ocupacion_generico,
            "OCUPACION_ESPECIFICO": ocupacion_especifico,
        }])[FEATURES]

        try:
            pred = modelo.predict(registro)[0]
            probas = modelo.predict_proba(registro)[0]

            df_probas = pd.DataFrame({
                "DELITO": CLASES_MODELO,
                "PROBABILIDAD_PCT": np.round(probas * 100, 2)
            }).sort_values("PROBABILIDAD_PCT", ascending=False).reset_index(drop=True)

            st.session_state["ultima_prediccion"] = {
                "pred": pred,
                "df_probas": df_probas,
                "registro": registro
            }
        except Exception as exc:
            st.error(f"Ocurrió un error al calcular la predicción: {exc}")

    # Mostrar resultado persistente hasta que el usuario limpie o genere otra predicción
    if st.session_state["ultima_prediccion"] is not None:
        res = st.session_state["ultima_prediccion"]
        pred = res["pred"]
        df_probas = res["df_probas"]

        st.markdown('<div class="section-header">04. RESULTADO DE LA PREDICCIÓN</div>', unsafe_allow_html=True)

        if pred == "ROBO Y HURTO":
            badge_html = '<div class="badge-robo">ROBO Y HURTO</div>'
        elif pred == "DELITOS SEXUALES":
            badge_html = '<div class="badge-sexual">DELITOS SEXUALES</div>'
        else:
            badge_html = f'<div class="badge-otra">{pred}</div>'

        prob_ganadora = float(df_probas.loc[0, "PROBABILIDAD_PCT"])

        r_col1, r_col2 = st.columns([1, 1.2])

        with r_col1:
            st.markdown(f"""
            <div class="prediction-box">
                <div class="prediction-label">Clasificación Estimada</div>
                {badge_html}
                <p class="prediction-sub">
                    Confianza estimada del modelo: <strong>{prob_ganadora:.2f}%</strong>
                </p>
            </div>
            """, unsafe_allow_html=True)

        with r_col2:
            st.markdown('<div class="prediction-box" style="text-align:left;">', unsafe_allow_html=True)
            st.markdown('<div class="prediction-label">Distribución de Probabilidades</div>', unsafe_allow_html=True)
            for _, fila in df_probas.iterrows():
                etiqueta = fila["DELITO"]
                pct = float(fila["PROBABILIDAD_PCT"])
                st.markdown(f"**{etiqueta}** — `{pct:.2f}%`")
                st.progress(min(max(pct / 100.0, 0.0), 1.0))
            st.markdown('</div>', unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        tabla_fmt = df_probas.copy()
        tabla_fmt["PROBABILIDAD"] = tabla_fmt["PROBABILIDAD_PCT"].map(lambda v: f"{v:.2f}%")
        st.dataframe(
            tabla_fmt[["DELITO", "PROBABILIDAD"]],
            use_container_width=True,
            hide_index=True
        )

        st.info(
            "Nota metodológica: Las probabilidades reflejan patrones históricos observados en los "
            "datos de entrenamiento y no constituyen una determinación judicial ni predicción de "
            "conducta futura."
        )

with tab_diag:
    st.markdown('<div class="section-header">EVALUACIÓN VISUAL DEL MODELO</div>', unsafe_allow_html=True)
    g1, g2 = st.columns(2)

    with g1:
        if IMG_CM_PATH.exists():
            st.image(
                str(IMG_CM_PATH),
                caption="Matriz de Confusión en conjunto de prueba",
                use_container_width=True
            )
        else:
            st.warning("No se encontró 'matriz_confusion_inpe.png' en la carpeta del proyecto.")

    with g2:
        if IMG_IMP_PATH.exists():
            st.image(
                str(IMG_IMP_PATH),
                caption="Importancia de variables (permutación sobre F1 Macro)",
                use_container_width=True
            )
        else:
            st.warning("No se encontró 'importancia_variables_inpe.png' en la carpeta del proyecto.")

# ============================================================================
# 07. PIE DE PÁGINA
# ============================================================================

st.markdown("""
<div class="app-footer">
    Sistema de Clasificación Delictiva INPE · Despliegue con Streamlit y Scikit-Learn
</div>
""", unsafe_allow_html=True)