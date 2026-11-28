
import streamlit as st
import pandas as pd
import joblib
from groq import Groq
from datetime import datetime
from uuid import uuid4

# 1. Configuración de la página
st.set_page_config(
    page_title="Mantenimiento Predictivo Industrial",
    page_icon="⚙️",
    layout="wide"
)

# 2. Cargar modelo de Machine Learning
@st.cache_resource
def cargar_modelo():
    return joblib.load("modelo_mantenimiento.pkl")

modelo = cargar_modelo()

# 3. Configuración segura de Groq API
try:
    api_key = st.secrets["GROQ_API_KEY"]
    client = Groq(api_key=api_key)
except Exception:
    client = None

# 4. Encabezado del dashboard
st.title("⚙️ Sistema de Mantenimiento Predictivo Industrial")

st.write(
    "Sistema inteligente de monitoreo mediante "
    "**Machine Learning y Groq API**."
)

st.caption(
    "Prototipo educativo con datos simulados. "
    "No sustituye los sistemas de seguridad industrial "
    "ni la evaluación de personal autorizado."
)

st.divider()

# 5. Controles laterales de sensores
st.sidebar.header("🔧 Parámetros de Maquinaria")

temperatura = st.sidebar.slider(
    "Temperatura (°C)",
    0.0, 150.0, 60.0, step=0.5
)

vibracion = st.sidebar.slider(
    "Vibración (mm/s)",
    0.0, 20.0, 1.5, step=0.1
)

horas = st.sidebar.slider(
    "Horas de operación",
    0, 10000, 300, step=10
)

presion = st.sidebar.slider(
    "Presión (PSI)",
    0.0, 200.0, 92.0, step=0.5
)

# 6. Tarjetas visuales de indicadores
st.subheader("📊 Lecturas actuales de los sensores")

col1, col2, col3, col4 = st.columns(4)

col1.metric("🌡️ Temperatura", f"{temperatura:.1f} °C")
col2.metric("📈 Vibración", f"{vibracion:.1f} mm/s")
col3.metric("⏱️ Operación", f"{horas:,} hrs")
col4.metric("⚡ Presión", f"{presion:.1f} PSI")

st.divider()

# 7. Evaluación predictiva
if st.button("🔍 Evaluar maquinaria", type="primary"):

    datos = pd.DataFrame([{
        "temperatura_c": temperatura,
        "vibracion_mms": vibracion,
        "horas_operacion": horas,
        "presion_psi": presion
    }])

    prediccion = int(modelo.predict(datos)[0])
    probabilidades = modelo.predict_proba(datos)[0]

    indice = list(modelo.classes_).index(prediccion)
    confianza = probabilidades[indice] * 100

    st.subheader("📋 Diagnóstico predictivo")

    # 8. Clasificación de los tres estados
    if prediccion == 0:

        estado = "OPERACIÓN NORMAL"

        st.success(
            f"✅ {estado} — Probabilidad: {confianza:.2f}%"
        )

    elif prediccion == 1:

        estado = "MANTENIMIENTO PREVENTIVO"

        st.warning(
            f"⚠️ {estado} — Probabilidad: {confianza:.2f}%"
        )

    else:

        estado = "FALLO CRÍTICO"

        st.error(
            f"🚨 {estado} — Probabilidad: {confianza:.2f}%"
        )

        st.warning(
            "En una instalación real, el personal autorizado "
            "debe evaluar la situación y aplicar el protocolo "
            "de seguridad correspondiente."
        )

    # 9. Probabilidades de clasificación
    st.subheader("Probabilidades por estado")

    nombres = {
        0: "Operación normal",
        1: "Mantenimiento preventivo",
        2: "Fallo crítico"
    }

    for clase, probabilidad in zip(
        modelo.classes_, probabilidades
    ):
        st.write(
            f"{nombres[int(clase)]}: "
            f"{probabilidad * 100:.2f}%"
        )

        st.progress(float(probabilidad))

    st.divider()

    # 10. Generación de órdenes de trabajo
    st.subheader("🤖 Asistencia técnica con Groq API")

    if client is None:

        st.warning(
            "Groq API no está disponible. "
            "El diagnóstico predictivo continúa funcionando."
        )

    else:

        folio = (
            datetime.now().strftime("OT-%Y%m%d-")
            + uuid4().hex[:8].upper()
        )

        prompt_sistema = """
        Eres un Jefe de Mantenimiento Industrial experto.
        Responde en español y utiliza Markdown.
        Genera recomendaciones claras y estructuradas.
        Las recomendaciones son propuestas educativas
        sujetas a revisión de personal autorizado.
        No inventes límites de seguridad ni procedimientos
        específicos de maquinaria desconocida.
        """

        if prediccion == 0:

            instruccion = """
            Genera un dictamen breve de operación normal
            y recomendaciones de monitoreo rutinario.
            """

        else:

            instruccion = f"""
            Genera una Orden de Trabajo Técnico que incluya:

            1. Folio: {folio}
            2. Diagnóstico.
            3. Nivel de prioridad.
            4. Tres acciones técnicas propuestas.
            5. Equipo de protección personal (EPP).

            Si existe fallo crítico, recomienda aplicar
            el protocolo de paro seguro autorizado.
            No indiques intervenir equipos energizados.
            """

        prompt_usuario = f"""
        Lecturas de maquinaria:

        Temperatura: {temperatura} °C
        Vibración: {vibracion} mm/s
        Horas de operación: {horas}
        Presión: {presion} PSI

        Diagnóstico del modelo: {estado}
        Probabilidad estimada: {confianza:.2f}%

        {instruccion}
        """

        with st.spinner("Generando asistencia técnica..."):

            try:

                # Detectar modelos activos de Groq
                modelos_activos = [
                    m.id
                    for m in client.models.list().data
                    if getattr(m, "active", True)
                    and not any(
                        x in m.id.lower()
                        for x in [
                            "whisper", "guard", "tts",
                            "playai", "embed", "orpheus"
                        ]
                    )
                ]

                if not modelos_activos:
                    raise ValueError(
                        "No hay modelos disponibles."
                    )

                modelo_groq = next(
                    (
                        m for m in modelos_activos
                        if "llama" in m.lower()
                    ),
                    modelos_activos[0]
                )

                respuesta = client.chat.completions.create(
                    model=modelo_groq,
                    messages=[
                        {
                            "role": "system",
                            "content": prompt_sistema
                        },
                        {
                            "role": "user",
                            "content": prompt_usuario
                        }
                    ],
                    temperature=0.3,
                    max_tokens=1500
                )

                st.caption(
                    f"Modelo de IA utilizado: {modelo_groq}"
                )

                st.markdown(
                    respuesta.choices[0].message.content
                )

            except Exception:

                st.warning(
                    "No fue posible consultar Groq API. "
                    "El diagnóstico de Machine Learning "
                    "permanece disponible."
                )

# 11. Pie de página
st.divider()

st.caption(
    "Challenge Lab | Cómputo en la Nube | ISOF"
)
