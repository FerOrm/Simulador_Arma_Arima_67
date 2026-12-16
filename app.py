import warnings
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller

warnings.filterwarnings("ignore")

# Configuración general de la página
st.set_page_config(
    page_title="Simulador ARMA vs. ARIMA | CON314",
    page_icon="📈",
    layout="wide",
)


def simular_serie(tipo: str, n: int, semilla: int = 42) -> pd.DataFrame:
    """Genera una serie empresarial simulada de longitud n."""
    rng = np.random.default_rng(semilla)
    fechas = pd.date_range(start="2021-01-01", periods=n, freq="MS")
    errores = rng.normal(0, 4.5, size=n)
    valores = np.zeros(n)

    if tipo == "No estacionaria (tendencia estocástica - ideal ARIMA)":
        valores[0] = 120.0
        for t in range(1, n):
            valores[t] = valores[t - 1] + 1.45 + 0.35 * errores[t - 1] + errores[t]
    else:
        # Proceso ARMA(1,1) estacionario alrededor de 100
        media = 100.0
        valores[0] = media + errores[0]
        for t in range(1, n):
            valores[t] = (
                media * (1 - 0.55)
                + 0.55 * valores[t - 1]
                + 0.30 * errores[t - 1]
                + errores[t]
            )

    return pd.DataFrame({"fecha": fechas, "valor": np.round(valores, 2)})


def cargar_datos_por_defecto() -> pd.DataFrame:
    """Carga datos.csv si existe en el directorio; si no, simula una serie."""
    try:
        df = pd.read_csv("datos.csv")
        return df
    except FileNotFoundError:
        return simular_serie(
            "No estacionaria (tendencia estocástica - ideal ARIMA)", n=60, semilla=2026
        )


def validar_serie(df: pd.DataFrame):
    """Valida columnas requeridas, formato numérico y mínimo de 50 observaciones."""
    columnas = [c.strip().lower() for c in df.columns]
    df.columns = columnas

    if "fecha" not in df.columns or "valor" not in df.columns:
        return None, "El archivo CSV debe contener exactamente las columnas 'fecha' y 'valor'."

    df = df[["fecha", "valor"]].copy()
    df["fecha"] = pd.to_datetime(df["fecha"], errors="coerce")
    df["valor"] = pd.to_numeric(df["valor"], errors="coerce")
    df = df.dropna().sort_values("fecha").reset_index(drop=True)

    if len(df) < 50:
        return (
            None,
            f"La serie contiene solo {len(df)} observaciones válidas. "
            "Se requieren como mínimo 50 observaciones para estimar ARMA y ARIMA de forma confiable.",
        )
    return df, None


def ejecutar_adf(serie: pd.Series) -> dict:
    """Ejecuta la prueba de Dickey-Fuller aumentada (ADF)."""
    res = adfuller(serie.dropna(), autolag="AIC")
    return {
        "estadistico": res[0],
        "p_valor": res[1],
        "vc_5": res[4]["5%"],
        "estacionaria": res[1] < 0.05,
    }


def ajustar_modelo(serie: pd.Series, p: int, d: int, q: int, incluir_deriva: bool):
    """Ajusta un modelo ARIMA(p, d, q) con tratamiento adecuado de constante/deriva."""
    if d == 0:
        trend = "c"
    elif d == 1:
        trend = "t" if incluir_deriva else "n"
    else:
        trend = "n"

    modelo = ARIMA(serie, order=(p, d, q), trend=trend)
    return modelo.fit()


def calcular_rmse(y_real: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_real - y_pred) ** 2)))


def prueba_ljung_box(residuos: pd.Series) -> float:
    rezago = max(1, min(10, len(residuos) // 5))
    lb = acorr_ljungbox(residuos.dropna(), lags=[rezago], return_df=True)
    return float(lb["lb_pvalue"].iloc[0])


# ==============================================================================
# INTERFAZ PRINCIPAL
# ==============================================================================
st.title("📈 Simulador Web: Modelos ARMA vs. ARIMA")
st.caption(
    "Métodos Cuantitativos para los Negocios (CON314) · EP Ciencias Contables · UNAP"
)

# Barra lateral de configuración
st.sidebar.header("1. Origen de datos")
modo_datos = st.sidebar.radio(
    "Seleccione fuente de la serie:",
    ["Usar datos.csv (Distribuidora Sur Andina)", "Subir archivo CSV", "Simular serie"],
)

df_raw = None
if modo_datos == "Usar datos.csv (Distribuidora Sur Andina)":
    df_raw = cargar_datos_por_defecto()
    nombre_variable = "Ventas mensuales (miles de S/)"
elif modo_datos == "Subir archivo CSV":
    archivo = st.sidebar.file_uploader("Cargue su archivo CSV (columnas: fecha, valor)", type=["csv"])
    nombre_variable = st.sidebar.text_input("Nombre y unidad de la variable:", "Ventas (miles de S/)")
    if archivo is not None:
        df_raw = pd.read_csv(archivo)
    else:
        st.info("Suba un archivo CSV con columnas `fecha` y `valor` (mínimo 50 filas) para iniciar.")
        st.stop()
else:
    tipo_sim = st.sidebar.selectbox(
        "Tipo de serie a simular:",
        [
            "No estacionaria (tendencia estocástica - ideal ARIMA)",
            "Estacionaria (reversión a la media - ideal ARMA)",
        ],
    )
    n_sim = st.sidebar.slider("Número de observaciones (n):", min_value=50, max_value=120, value=60)
    semilla = st.sidebar.number_input("Semilla aleatoria:", min_value=1, max_value=9999, value=42)
    df_raw = simular_serie(tipo_sim, n_sim, int(semilla))
    nombre_variable = "Variable empresarial simulada"

# Validación de datos (H1)
df, error_validacion = validar_serie(df_raw)
if error_validacion:
    st.error(f"❌ Error de validación: {error_validacion}")
    st.stop()

st.sidebar.header("2. Parámetros del modelo")
p = st.sidebar.number_input("Orden autorregresivo (p):", min_value=0, max_value=5, value=1)
d = st.sidebar.number_input("Orden de diferenciación ARIMA (d ≥ 1):", min_value=1, max_value=2, value=1)
q = st.sidebar.number_input("Orden de promedios móviles (q):", min_value=0, max_value=5, value=1)
h = st.sidebar.slider("Horizonte de validación y pronóstico (h):", min_value=3, max_value=12, value=6)
incluir_deriva = st.sidebar.checkbox(
    "Incluir deriva (drift) en ARIMA (solo aplica cuando d = 1)", value=True
)

if p == 0 and q == 0:
    st.warning("Nota: Con p = 0 y q = 0, el ARMA equivale a una constante y el ARIMA a una caminata aleatoria.")

# Preparar serie indexada
serie = pd.Series(df["valor"].values, index=df["fecha"])
freq_inferida = pd.infer_freq(serie.index) or "MS"

# ==============================================================================
# SECCIÓN 1: RESUMEN DE LA SERIE Y PRUEBA DE ESTACIONARIEDAD (ADF)
# ==============================================================================
st.subheader("1. Diagnóstico de Estacionariedad (Prueba de Dickey-Fuller Aumentada)")

adf_nivel = ejecutar_adf(serie)
adf_diff1 = ejecutar_adf(serie.diff().dropna())

col1, col2, col3, col4 = st.columns(4)
col1.metric("Observaciones (n)", len(serie))
col2.metric("Último valor observado", f"{serie.iloc[-1]:,.2f}")
col3.metric(
    "ADF en niveles (valor p)",
    f"{adf_nivel['p_valor']:.4f}",
    "Estacionaria" if adf_nivel["estacionaria"] else "No estacionaria",
    delta_color="normal" if adf_nivel["estacionaria"] else "inverse",
)
col4.metric(
    "ADF 1.ª diferencia (valor p)",
    f"{adf_diff1['p_valor']:.4f}",
    "Estacionaria" if adf_diff1["estacionaria"] else "No estacionaria",
    delta_color="normal" if adf_diff1["estacionaria"] else "inverse",
)

tabla_adf = pd.DataFrame(
    [
        {
            "Transformación": "En niveles (d = 0)",
            "Estadístico ADF": round(adf_nivel["estadistico"], 4),
            "Valor p": round(adf_nivel["p_valor"], 4),
            "Valor crítico (5 %)": round(adf_nivel["vc_5"], 4),
            "Conclusión (α = 0.05)": (
                "Estacionaria (se rechaza H₀)"
                if adf_nivel["estacionaria"]
                else "No estacionaria (raíz unitaria)"
            ),
        },
        {
            "Transformación": "Primera diferencia (d = 1)",
            "Estadístico ADF": round(adf_diff1["estadistico"], 4),
            "Valor p": round(adf_diff1["p_valor"], 4),
            "Valor crítico (5 %)": round(adf_diff1["vc_5"], 4),
            "Conclusión (α = 0.05)": (
                "Estacionaria (se rechaza H₀)"
                if adf_diff1["estacionaria"]
                else "Aún no estacionaria (evaluar d = 2)"
            ),
        },
    ]
)
st.dataframe(tabla_adf, use_container_width=True, hide_index=True)

# ==============================================================================
# SECCIÓN 2: VALIDACIÓN FUERA DE MUESTRA (ARMA vs. ARIMA)
# ==============================================================================
st.subheader(f"2. Comparación Válida de Modelos (Validación sobre los últimos h = {h} períodos)")

train = serie.iloc[:-h]
test = serie.iloc[-h:]

try:
    fit_arma_val = ajustar_modelo(train, p, 0, q, incluir_deriva=False)
    fit_arima_val = ajustar_modelo(train, p, d, q, incluir_deriva=incluir_deriva)
except Exception as exc:
    st.error(f"Error al ajustar los modelos con parámetros ({p}, {d}, {q}): {exc}")
    st.stop()

pred_arma_val = fit_arma_val.forecast(steps=h).values
pred_arima_val = fit_arima_val.forecast(steps=h).values

rmse_arma = calcular_rmse(test.values, pred_arma_val)
rmse_arima = calcular_rmse(test.values, pred_arima_val)
lb_arma = prueba_ljung_box(fit_arma_val.resid)
lb_arima = prueba_ljung_box(fit_arima_val.resid)

# Advertencia obligatoria sobre AIC y BIC (H3)
st.warning(
    "⚠️ **Advertencia metodológica (AIC y BIC):** Los criterios AIC y BIC **solo son comparables entre modelos "
    "estimados con el mismo orden de diferenciación (d)**. Un ARMA (d = 0) se ajusta sobre los niveles y un ARIMA "
    f"(d = {d}) sobre diferencias; por ello, la selección entre ambos debe basarse en el **RMSE de validación** "
    "sobre la escala original y en el diagnóstico de residuos (Ljung-Box)."
)

tabla_comp = pd.DataFrame(
    [
        {
            "Modelo": f"ARMA({p}, 0, {q})",
            "RMSE Validación (criterio válido)": round(rmse_arma, 3),
            "Ljung-Box (valor p residuos)": round(lb_arma, 4),
            "Residuos ruido blanco": "Sí (p > 0.05)" if lb_arma > 0.05 else "No (autocorrelación)",
            "AIC* (solo mismo d)": round(fit_arma_val.aic, 2),
            "BIC* (solo mismo d)": round(fit_arma_val.bic, 2),
        },
        {
            "Modelo": f"ARIMA({p}, {d}, {q})",
            "RMSE Validación (criterio válido)": round(rmse_arima, 3),
            "Ljung-Box (valor p residuos)": round(lb_arima, 4),
            "Residuos ruido blanco": "Sí (p > 0.05)" if lb_arima > 0.05 else "No (autocorrelación)",
            "AIC* (solo mismo d)": round(fit_arima_val.aic, 2),
            "BIC* (solo mismo d)": round(fit_arima_val.bic, 2),
        },
    ]
)
st.dataframe(tabla_comp, use_container_width=True, hide_index=True)

# ==============================================================================
# SECCIÓN 3: REAJUSTE COMPLETO Y PRONÓSTICO FUTURO CON IC 95 % (H4)
# ==============================================================================
st.subheader(f"3. Pronóstico Futuro a {h} Períodos con Intervalos de Confianza del 95 %")

fit_arma_full = ajustar_modelo(serie, p, 0, q, incluir_deriva=False)
fit_arima_full = ajustar_modelo(serie, p, d, q, incluir_deriva=incluir_deriva)

fc_arma = fit_arma_full.get_forecast(steps=h).summary_frame(alpha=0.05)
fc_arima = fit_arima_full.get_forecast(steps=h).summary_frame(alpha=0.05)

fechas_futuras = pd.date_range(
    start=serie.index[-1], periods=h + 1, freq=freq_inferida
)[1:]

# Gráfico comparativo interactivo con Plotly
fig = go.Figure()

# Serie histórica real
fig.add_trace(
    go.Scatter(
        x=serie.index,
        y=serie.values,
        mode="lines+markers",
        name="Serie histórica real",
        line=dict(color="#1f4e79", width=2.5),
        marker=dict(size=4),
    )
)

# Ajuste en validación (para ver cómo se comportó cada modelo en los últimos h meses)
fig.add_trace(
    go.Scatter(
        x=test.index,
        y=pred_arma_val,
        mode="lines",
        name=f"Validación ARMA({p},0,{q})",
        line=dict(color="#e67e22", width=2, dash="dot"),
    )
)
fig.add_trace(
    go.Scatter(
        x=test.index,
        y=pred_arima_val,
        mode="lines",
        name=f"Validación ARIMA({p},{d},{q})",
        line=dict(color="#16a085", width=2, dash="dot"),
    )
)

# Banda IC 95 % ARMA
fig.add_trace(
    go.Scatter(
        x=list(fechas_futuras) + list(fechas_futuras[::-1]),
        y=list(fc_arma["mean_ci_upper"]) + list(fc_arma["mean_ci_lower"][::-1]),
        fill="toself",
        fillcolor="rgba(230, 126, 34, 0.15)",
        line=dict(color="rgba(255,255,255,0)"),
        name="IC 95 % ARMA",
        showlegend=True,
    )
)

# Pronóstico futuro ARMA
fig.add_trace(
    go.Scatter(
        x=fechas_futuras,
        y=fc_arma["mean"],
        mode="lines+markers",
        name=f"Pronóstico ARMA({p},0,{q})",
        line=dict(color="#e67e22", width=2.5),
    )
)

# Banda IC 95 % ARIMA
fig.add_trace(
    go.Scatter(
        x=list(fechas_futuras) + list(fechas_futuras[::-1]),
        y=list(fc_arima["mean_ci_upper"]) + list(fc_arima["mean_ci_lower"][::-1]),
        fill="toself",
        fillcolor="rgba(22, 160, 133, 0.20)",
        line=dict(color="rgba(255,255,255,0)"),
        name="IC 95 % ARIMA",
        showlegend=True,
    )
)

# Pronóstico futuro ARIMA
fig.add_trace(
    go.Scatter(
        x=fechas_futuras,
        y=fc_arima["mean"],
        mode="lines+markers",
        name=f"Pronóstico ARIMA({p},{d},{q})",
        line=dict(color="#16a085", width=3),
    )
)

fig.update_layout(
    title=f"Comparación Histórica, Validación y Pronóstico a {h} Períodos",
    xaxis_title="Fecha",
    yaxis_title=nombre_variable,
    hovermode="x unified",
    template="plotly_white",
    height=500,
    legend=dict(orientation="h", yanchor="bottom", y=-0.30, xanchor="center", x=0.5),
)
st.plotly_chart(fig, use_container_width=True)

# Tabla detallada de pronósticos futuros
tabla_fc = pd.DataFrame(
    {
        "Fecha futura": fechas_futuras.strftime("%Y-%m-%d"),
        f"Pronóstico ARMA({p},0,{q})": np.round(fc_arma["mean"].values, 2),
        "IC 95 % Inf. (ARMA)": np.round(fc_arma["mean_ci_lower"].values, 2),
        "IC 95 % Sup. (ARMA)": np.round(fc_arma["mean_ci_upper"].values, 2),
        f"Pronóstico ARIMA({p},{d},{q})": np.round(fc_arima["mean"].values, 2),
        "IC 95 % Inf. (ARIMA)": np.round(fc_arima["mean_ci_lower"].values, 2),
        "IC 95 % Sup. (ARIMA)": np.round(fc_arima["mean_ci_upper"].values, 2),
    }
)
st.dataframe(tabla_fc, use_container_width=True, hide_index=True)

# ==============================================================================
# SECCIÓN 4: INTERPRETACIÓN GERENCIAL AUTOMÁTICA (H5)
# ==============================================================================
st.subheader("4. Interpretación Gerencial Automática")

ganador_arima = rmse_arima < rmse_arma
mejora_pct = abs(rmse_arma - rmse_arima) / max(rmse_arma, rmse_arima) * 100

if ganador_arima:
    st.success(
        f"**Recomendación para Gerencia:** Conviene utilizar el modelo **ARIMA({p}, {d}, {q})**. "
        f"La prueba ADF en niveles (p = {adf_nivel['p_valor']:.4f}) indica que la serie no es estacionaria "
        f"y requiere diferenciación. En la prueba de validación real (últimos {h} períodos), ARIMA redujo el error "
        f"de pronóstico (RMSE = {rmse_arima:.2f}) en un **{mejora_pct:.1f} %** frente a ARMA (RMSE = {rmse_arma:.2f}), "
        "el cual tiende a caer artificialmente hacia el promedio histórico. Para presupuestos y flujo de caja, "
        f"tome como escenario base el pronóstico ARIMA y use su límite inferior al 95 % como margen de seguridad de liquidez."
    )
else:
    st.info(
        f"**Recomendación para Gerencia:** Conviene utilizar el modelo **ARMA({p}, 0, {q})**. "
        f"En el conjunto de validación (últimos {h} períodos), ARMA obtuvo un menor error de pronóstico "
        f"(RMSE = {rmse_arma:.2f}) que ARIMA (RMSE = {rmse_arima:.2f}), mejorando la precisión en un **{mejora_pct:.1f} %**. "
        "Dado que la serie muestra reversión hacia un nivel promedio estable, diferenciar innecesariamente "
        "introduce varianza adicional en las proyecciones. Se sugiere planificar compras y gastos alrededor de la media proyectada."
    )