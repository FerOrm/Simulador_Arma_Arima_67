import io
from datetime import datetime
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import streamlit as st
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller
from statsmodels.stats.diagnostic import acorr_ljungbox

from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.units import cm
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    Image as RLImage,
)

# ------------------------------------------------------------------------------
# CONFIGURACIÓN DE PÁGINA
# ------------------------------------------------------------------------------
st.set_page_config(
    page_title="Simulador Web: ARMA vs. ARIMA",
    page_icon="📈",
    layout="wide",
)

st.title("📈 Simulador Web: Modelos ARMA vs. ARIMA")
st.caption("Métodos Cuantitativos para los Negocios (CON314) · EP Ciencias Contables · UNAP")


# ------------------------------------------------------------------------------
# FUNCIONES AUXILIARES DE DATOS Y MODELADO
# ------------------------------------------------------------------------------
@st.cache_data
def cargar_datos_locales(ruta: str = "datos.csv") -> pd.DataFrame:
    df = pd.read_csv(ruta)
    df.columns = [c.strip().lower() for c in df.columns]
    if "fecha" not in df.columns or "valor" not in df.columns:
        raise ValueError("El archivo CSV debe contener las columnas 'fecha' y 'valor'.")
    df["fecha"] = pd.to_datetime(df["fecha"])
    df["valor"] = pd.to_numeric(df["valor"], errors="coerce")
    df = df.dropna(subset=["fecha", "valor"]).sort_values("fecha").reset_index(drop=True)
    return df


def simular_serie(n: int = 60, semilla: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(semilla)
    fechas = pd.date_range("2021-01-01", periods=n, freq="MS")
    ruido = rng.normal(0, 2.2, size=n)
    valores = 120.0 + np.cumsum(2.0 + ruido)
    return pd.DataFrame({"fecha": fechas, "valor": np.round(valores, 2)})


def ejecutar_adf(serie: pd.Series):
    res = adfuller(serie.dropna(), autolag="AIC")
    return {
        "stat": float(res[0]),
        "pval": float(res[1]),
        "crit5": float(res[4]["5%"]),
        "estacionaria": bool(res[1] < 0.05),
    }


def ajustar_modelo(serie: pd.Series, order: tuple, trend: str = "c"):
    modelo = ARIMA(
        serie,
        order=order,
        trend=trend,
        enforce_stationarity=False,
        enforce_invertibility=False,
    )
    return modelo.fit()


def crear_grafico_matplotlib(
    df: pd.DataFrame,
    h: int,
    val_arma: np.ndarray,
    val_arima: np.ndarray,
    fechas_futuras: pd.DatetimeIndex,
    fc_arma: pd.DataFrame,
    fc_arima: pd.DataFrame,
    label_arma: str,
    label_arima: str,
) -> io.BytesIO:
    fig, ax = plt.subplots(figsize=(9.0, 4.2), dpi=180)
    ax.plot(df["fecha"], df["valor"], label="Serie histórica real", color="#1B365D", linewidth=1.8)

    fechas_val = df["fecha"].iloc[-h:]
    ax.plot(fechas_val, val_arma, linestyle="--", color="#E67E22", linewidth=1.4, label=f"Validación {label_arma}")
    ax.plot(fechas_val, val_arima, linestyle="--", color="#1ABC9C", linewidth=1.4, label=f"Validación {label_arima}")

    ax.fill_between(
        fechas_futuras,
        fc_arma["mean_ci_lower"],
        fc_arma["mean_ci_upper"],
        color="#E67E22",
        alpha=0.18,
        label="IC 95 % ARMA",
    )
    ax.plot(fechas_futuras, fc_arma["mean"], marker="o", markersize=3.5, color="#E67E22", linewidth=1.8, label=f"Pronóstico {label_arma}")

    ax.fill_between(
        fechas_futuras,
        fc_arima["mean_ci_lower"],
        fc_arima["mean_ci_upper"],
        color="#1ABC9C",
        alpha=0.22,
        label="IC 95 % ARIMA",
    )
    ax.plot(fechas_futuras, fc_arima["mean"], marker="o", markersize=3.5, color="#16A085", linewidth=1.8, label=f"Pronóstico {label_arima}")

    ax.set_title(f"Comparación Histórica, Validación y Pronóstico a {h} Períodos", fontsize=11, fontweight="bold", color="#1B365D")
    ax.set_xlabel("Fecha", fontsize=9)
    ax.set_ylabel("Valor de la serie", fontsize=9)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="upper left", fontsize=7.2, ncol=2, frameon=True)
    fig.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf


def generar_pdf_resultados(
    fuente_nombre: str,
    n_obs: int,
    ultimo_valor: float,
    p: int,
    d: int,
    q: int,
    h: int,
    incluir_drift: bool,
    df_adf: pd.DataFrame,
    df_comp: pd.DataFrame,
    df_pronostico: pd.DataFrame,
    recomendacion_texto: str,
    img_buf: io.BytesIO,
) -> bytes:
    pdf_buf = io.BytesIO()
    doc = SimpleDocTemplate(
        pdf_buf,
        pagesize=A4,
        leftMargin=1.8 * cm,
        rightMargin=1.8 * cm,
        topMargin=1.6 * cm,
        bottomMargin=1.6 * cm,
    )

    styles = getSampleStyleSheet()
    navy = colors.HexColor("#1B365D")
    light_bg = colors.HexColor("#F2F5F9")
    warn_bg = colors.HexColor("#FFF8E7")
    warn_border = colors.HexColor("#D4A017")
    ok_bg = colors.HexColor("#EAF7F1")
    ok_border = colors.HexColor("#1E8449")

    title_style = ParagraphStyle(
        "TitleCustom",
        parent=styles["Title"],
        fontName="Helvetica-Bold",
        fontSize=15,
        leading=18,
        textColor=navy,
        alignment=1,
        spaceAfter=4,
    )
    subtitle_style = ParagraphStyle(
        "SubCustom",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9.5,
        textColor=colors.HexColor("#444444"),
        alignment=1,
        spaceAfter=10,
    )
    h2_style = ParagraphStyle(
        "H2Custom",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=11,
        textColor=navy,
        spaceBefore=10,
        spaceAfter=5,
    )
    body_style = ParagraphStyle(
        "BodyCustom",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9,
        leading=12.5,
        spaceAfter=4,
    )
    cell_style = ParagraphStyle(
        "CellCustom",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=8,
        leading=10,
        alignment=1,
    )
    header_cell_style = ParagraphStyle(
        "HeaderCellCustom",
        parent=styles["Normal"],
        fontName="Helvetica-Bold",
        fontSize=8,
        leading=10,
        textColor=colors.white,
        alignment=1,
    )

    elementos = []

    # Encabezado
    elementos.append(Paragraph("Reporte de Resultados: Simulador Web ARMA vs. ARIMA", title_style))
    elementos.append(
        Paragraph(
            "Métodos Cuantitativos para los Negocios (CON314) · EP Ciencias Contables · UNAP",
            subtitle_style,
        )
    )

    fecha_gen = datetime.now().strftime("%d/%m/%Y %H:%M")
    drift_txt = "Sí (d = 1)" if (incluir_drift and d == 1) else "No"
    meta_data = [
        [
            Paragraph("<b>Fuente de datos:</b> " + fuente_nombre, body_style),
            Paragraph(f"<b>Fecha de reporte:</b> {fecha_gen}", body_style),
        ],
        [
            Paragraph(f"<b>Observaciones (n):</b> {n_obs}  |  <b>Último valor:</b> {ultimo_valor:.2f}", body_style),
            Paragraph(f"<b>Parámetros:</b> p={p}, d={d}, q={q}, h={h}  |  <b>Deriva:</b> {drift_txt}", body_style),
        ],
    ]
    meta_tbl = Table(meta_data, colWidths=[9.5 * cm, 7.9 * cm])
    meta_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), light_bg),
                ("BOX", (0, 0), (-1, -1), 0.6, navy),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    elementos.append(meta_tbl)
    elementos.append(Spacer(1, 8))

    def df_a_tabla_rl(df_in: pd.DataFrame, col_widths):
        data = [[Paragraph(str(c), header_cell_style) for c in df_in.columns]]
        for _, row in df_in.iterrows():
            data.append([Paragraph(str(v), cell_style) for v in row.values])
        tbl = Table(data, colWidths=col_widths, repeatRows=1)
        tbl.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), navy),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, light_bg]),
                    ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CCCCCC")),
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                    ("TOPPADDING", (0, 0), (-1, -1), 4),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                ]
            )
        )
        return tbl

    # 1. ADF
    elementos.append(Paragraph("1. Diagnóstico de Estacionariedad (Prueba de Dickey-Fuller Aumentada)", h2_style))
    elementos.append(df_a_tabla_rl(df_adf, [4.2 * cm, 2.7 * cm, 2.2 * cm, 3.0 * cm, 5.3 * cm]))
    elementos.append(Spacer(1, 6))

    # 2. Comparación de modelos
    elementos.append(Paragraph(f"2. Comparación Válida de Modelos (Validación sobre los últimos h = {h} períodos)", h2_style))
    warn_tbl = Table(
        [
            [
                Paragraph(
                    "<b>Advertencia metodológica (AIC y BIC):</b> Los criterios AIC y BIC solo son comparables "
                    "entre modelos estimados con el mismo orden de diferenciación (d). Un ARMA (d = 0) se ajusta "
                    "sobre niveles y un ARIMA (d >= 1) sobre diferencias; por ello, la selección se basa en el "
                    "RMSE de validación sobre la escala original y la prueba de residuos Ljung-Box.",
                    body_style,
                )
            ]
        ],
        colWidths=[17.4 * cm],
    )
    warn_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), warn_bg),
                ("BOX", (0, 0), (-1, -1), 0.6, warn_border),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    elementos.append(warn_tbl)
    elementos.append(Spacer(1, 5))
    elementos.append(df_a_tabla_rl(df_comp, [3.0 * cm, 3.2 * cm, 3.0 * cm, 3.2 * cm, 2.5 * cm, 2.5 * cm]))
    elementos.append(Spacer(1, 8))

    # 3. Gráfico y Pronóstico
    elementos.append(Paragraph(f"3. Pronóstico Futuro a {h} Períodos con Intervalos de Confianza del 95 %", h2_style))
    img_buf.seek(0)
    elementos.append(RLImage(img_buf, width=17.2 * cm, height=8.0 * cm))
    elementos.append(Spacer(1, 6))
    elementos.append(
        df_a_tabla_rl(
            df_pronostico,
            [2.6 * cm, 2.4 * cm, 2.5 * cm, 2.5 * cm, 2.4 * cm, 2.5 * cm, 2.5 * cm],
        )
    )
    elementos.append(Spacer(1, 8))

    # 4. Interpretación Gerencial
    elementos.append(Paragraph("4. Interpretación Gerencial Automática", h2_style))
    rec_tbl = Table(
        [[Paragraph(recomendacion_texto, body_style)]],
        colWidths=[17.4 * cm],
    )
    rec_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), ok_bg),
                ("BOX", (0, 0), (-1, -1), 0.7, ok_border),
                ("LEFTPADDING", (0, 0), (-1, -1), 7),
                ("RIGHTPADDING", (0, 0), (-1, -1), 7),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    elementos.append(rec_tbl)

    doc.build(elementos)
    pdf_buf.seek(0)
    return pdf_buf.getvalue()


# ------------------------------------------------------------------------------
# BARRA LATERAL (CONTROLES)
# ------------------------------------------------------------------------------
st.sidebar.header("1. Origen de datos")
fuente = st.sidebar.radio(
    "Seleccione fuente de la serie:",
    [
        "Usar datos.csv (Distribuidora Sur Andina)",
        "Subir archivo CSV",
        "Simular serie",
    ],
)

df = None
fuente_label = fuente

if fuente == "Usar datos.csv (Distribuidora Sur Andina)":
    try:
        df = cargar_datos_locales("datos.csv")
        fuente_label = "datos.csv (Distribuidora Sur Andina S.A.C.)"
    except Exception as e:
        st.error(f"No se pudo cargar datos.csv: {e}")
        st.stop()
elif fuente == "Subir archivo CSV":
    archivo = st.sidebar.file_uploader("Suba un CSV con columnas 'fecha' y 'valor'", type=["csv"])
    if archivo is None:
        st.info("Sube un archivo CSV en el panel izquierdo para iniciar el análisis.")
        st.stop()
    try:
        df = pd.read_csv(archivo)
        df.columns = [c.strip().lower() for c in df.columns]
        if "fecha" not in df.columns or "valor" not in df.columns:
            st.error("El CSV debe tener las columnas 'fecha' y 'valor'.")
            st.stop()
        df["fecha"] = pd.to_datetime(df["fecha"])
        df["valor"] = pd.to_numeric(df["valor"], errors="coerce")
        df = df.dropna(subset=["fecha", "valor"]).sort_values("fecha").reset_index(drop=True)
        fuente_label = f"Archivo subido ({archivo.name})"
    except Exception as e:
        st.error(f"Error al leer el archivo CSV: {e}")
        st.stop()
else:
    n_sim = st.sidebar.slider("Cantidad de observaciones simuladas:", 50, 120, 60)
    semilla = st.sidebar.number_input("Semilla aleatoria:", min_value=1, max_value=9999, value=42)
    df = simular_serie(n=n_sim, semilla=int(semilla))
    fuente_label = f"Serie simulada (n={n_sim}, semilla={semilla})"

if len(df) < 50:
    st.error(f"La serie tiene solo {len(df)} observaciones. Se requieren al menos 50 observaciones.")
    st.stop()

st.sidebar.header("2. Parámetros del modelo")
p = int(st.sidebar.number_input("Orden autorregresivo (p):", min_value=0, max_value=5, value=1, step=1))
d = int(st.sidebar.number_input("Orden de diferenciación ARIMA (d ≥ 1):", min_value=1, max_value=2, value=1, step=1))
q = int(st.sidebar.number_input("Orden de promedios móviles (q):", min_value=0, max_value=5, value=1, step=1))
h = int(st.sidebar.slider("Horizonte de validación y pronóstico (h):", min_value=3, max_value=12, value=6))
incluir_drift = st.sidebar.checkbox("Incluir deriva (drift) en ARIMA (solo aplica cuando d = 1)", value=True)

# ------------------------------------------------------------------------------
# CÁLCULOS PRINCIPALES
# ------------------------------------------------------------------------------
serie = df["valor"].astype(float)
n_obs = len(serie)
ultimo_valor = float(serie.iloc[-1])

# 1. Prueba ADF
adf_niv = ejecutar_adf(serie)
adf_dif = ejecutar_adf(serie.diff().dropna())

df_adf = pd.DataFrame(
    [
        {
            "Transformación": "En niveles (d = 0)",
            "Estadístico ADF": round(adf_niv["stat"], 4),
            "Valor p": round(adf_niv["pval"], 4),
            "Valor crítico (5 %)": round(adf_niv["crit5"], 4),
            "Conclusión (α = 0.05)": "Estacionaria (se rechaza H0)" if adf_niv["estacionaria"] else "No estacionaria (raíz unitaria)",
        },
        {
            "Transformación": "Primera diferencia (d = 1)",
            "Estadístico ADF": round(adf_dif["stat"], 4),
            "Valor p": round(adf_dif["pval"], 4),
            "Valor crítico (5 %)": round(adf_dif["crit5"], 4),
            "Conclusión (α = 0.05)": "Estacionaria (se rechaza H0)" if adf_dif["estacionaria"] else "No estacionaria (requiere d = 2)",
        },
    ]
)

# 2. Validación fuera de muestra (últimos h períodos)
train = serie.iloc[:-h]
test = serie.iloc[-h:]

trend_arima = "t" if (d == 1 and incluir_drift) else "n"

try:
    res_arma_val = ajustar_modelo(train, order=(p, 0, q), trend="c")
    pred_arma_val = res_arma_val.forecast(steps=h).values

    res_arima_val = ajustar_modelo(train, order=(p, d, q), trend=trend_arima)
    pred_arima_val = res_arima_val.forecast(steps=h).values
except Exception as e:
    st.error(f"Error al estimar los modelos en validación: {e}")
    st.stop()

rmse_arma = float(np.sqrt(np.mean((test.values - pred_arma_val) ** 2)))
rmse_arima = float(np.sqrt(np.mean((test.values - pred_arima_val) ** 2)))

# Ajuste con el 100 % de la serie para diagnósticos y pronóstico futuro
try:
    res_arma_full = ajustar_modelo(serie, order=(p, 0, q), trend="c")
    res_arima_full = ajustar_modelo(serie, order=(p, d, q), trend=trend_arima)
except Exception as e:
    st.error(f"Error al ajustar los modelos con la serie completa: {e}")
    st.stop()

lags_lb = min(10, max(2, n_obs // 5))
lb_arma = float(acorr_ljungbox(res_arma_full.resid.dropna(), lags=[lags_lb], return_df=True)["lb_pvalue"].iloc[0])
lb_arima = float(acorr_ljungbox(res_arima_full.resid.dropna(), lags=[lags_lb], return_df=True)["lb_pvalue"].iloc[0])

label_arma = f"ARMA({p}, 0, {q})"
label_arima = f"ARIMA({p}, {d}, {q})"

df_comp = pd.DataFrame(
    [
        {
            "Modelo": label_arma,
            "RMSE Validación (criterio válido)": round(rmse_arma, 3),
            "Ljung-Box (valor p residuos)": round(lb_arma, 4),
            "Residuos ruido blanco": "Sí (p > 0.05)" if lb_arma > 0.05 else "No (p ≤ 0.05)",
            "AIC* (solo mismo d)": round(float(res_arma_full.aic), 2),
            "BIC* (solo mismo d)": round(float(res_arma_full.bic), 2),
        },
        {
            "Modelo": label_arima,
            "RMSE Validación (criterio válido)": round(rmse_arima, 3),
            "Ljung-Box (valor p residuos)": round(lb_arima, 4),
            "Residuos ruido blanco": "Sí (p > 0.05)" if lb_arima > 0.05 else "No (p ≤ 0.05)",
            "AIC* (solo mismo d)": round(float(res_arima_full.aic), 2),
            "BIC* (solo mismo d)": round(float(res_arima_full.bic), 2),
        },
    ]
)

# 3. Pronóstico futuro con IC 95 %
fc_arma = res_arma_full.get_forecast(steps=h).summary_frame(alpha=0.05)
fc_arima = res_arima_full.get_forecast(steps=h).summary_frame(alpha=0.05)

ultima_fecha = df["fecha"].iloc[-1]
fechas_futuras = pd.date_range(ultima_fecha + pd.offsets.MonthBegin(1), periods=h, freq="MS")

df_pronostico = pd.DataFrame(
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

# 4. Recomendación Gerencial Automática
if rmse_arima < rmse_arma:
    mejora_pct = (1.0 - rmse_arima / rmse_arma) * 100.0 if rmse_arma > 0 else 0.0
    recomendacion_texto = (
        f"Recomendación para Gerencia: Conviene utilizar el modelo {label_arima}. "
        f"La prueba ADF en niveles (p = {adf_niv['pval']:.4f}) indica que la serie "
        f"{'no es estacionaria y requiere diferenciación' if not adf_niv['estacionaria'] else 'es estacionaria, pero ARIMA logra menor error'}. "
        f"En la prueba de validación real (últimos {h} períodos), ARIMA redujo el error de pronóstico "
        f"(RMSE = {rmse_arima:.2f}) en un {mejora_pct:.1f} % frente a ARMA (RMSE = {rmse_arma:.2f}), "
        f"el cual tiende a caer artificialmente hacia el promedio histórico. Para presupuestos y flujo de caja, "
        f"tome como escenario base el pronóstico ARIMA y use su límite inferior al 95 % como margen de seguridad de liquidez."
    )
else:
    mejora_pct = (1.0 - rmse_arma / rmse_arima) * 100.0 if rmse_arima > 0 else 0.0
    recomendacion_texto = (
        f"Recomendación para Gerencia: En esta configuración conviene utilizar el modelo {label_arma}, "
        f"ya que obtuvo un menor error en validación (RMSE = {rmse_arma:.2f}) frente a {label_arima} "
        f"(RMSE = {rmse_arima:.2f}, reducción del {mejora_pct:.1f} %). Revise si el orden de diferenciación "
        f"d = {d} está generando sobrediferenciación en la serie."
    )

# Generar gráfico Matplotlib y PDF en memoria
img_buf = crear_grafico_matplotlib(
    df=df,
    h=h,
    val_arma=pred_arma_val,
    val_arima=pred_arima_val,
    fechas_futuras=fechas_futuras,
    fc_arma=fc_arma,
    fc_arima=fc_arima,
    label_arma=label_arma,
    label_arima=label_arima,
)

pdf_bytes = generar_pdf_resultados(
    fuente_nombre=fuente_label,
    n_obs=n_obs,
    ultimo_valor=ultimo_valor,
    p=p,
    d=d,
    q=q,
    h=h,
    incluir_drift=incluir_drift,
    df_adf=df_adf,
    df_comp=df_comp,
    df_pronostico=df_pronostico,
    recomendacion_texto=recomendacion_texto,
    img_buf=img_buf,
)

# Botón rápido en barra lateral
st.sidebar.markdown("---")
st.sidebar.header("3. Exportar resultados")
st.sidebar.download_button(
    label="📄 Descargar reporte en PDF",
    data=pdf_bytes,
    file_name=f"Resultados_ARMA_vs_ARIMA_{datetime.now().strftime('%Y%m%d')}.pdf",
    mime="application/pdf",
    use_container_width=True,
    type="primary",
)

# ------------------------------------------------------------------------------
# RENDERIZADO PRINCIPAL
# ------------------------------------------------------------------------------
st.subheader("1. Diagnóstico de Estacionariedad (Prueba de Dickey-Fuller Aumentada)")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Observaciones (n)", f"{n_obs}")
c2.metric("Último valor observado", f"{ultimo_valor:.2f}")
c3.metric(
    "ADF en niveles (valor p)",
    f"{adf_niv['pval']:.4f}",
    "Estacionaria" if adf_niv["estacionaria"] else "No estacionaria",
    delta_color="normal" if adf_niv["estacionaria"] else "inverse",
)
c4.metric(
    "ADF 1.ª diferencia (valor p)",
    f"{adf_dif['pval']:.4f}",
    "Estacionaria" if adf_dif["estacionaria"] else "No estacionaria",
    delta_color="normal" if adf_dif["estacionaria"] else "inverse",
)
st.dataframe(df_adf, use_container_width=True, hide_index=True)

st.subheader(f"2. Comparación Válida de Modelos (Validación sobre los últimos h = {h} períodos)")
st.warning(
    "**Advertencia metodológica (AIC y BIC):** Los criterios AIC y BIC **solo son comparables** entre modelos "
    "estimados con el mismo orden de diferenciación (d). Un ARMA (d = 0) se ajusta sobre los niveles y un ARIMA "
    "(d ≥ 1) sobre diferencias; por ello, la selección entre ambos debe basarse en el **RMSE de validación** sobre "
    "la escala original y en el diagnóstico de residuos (Ljung-Box)."
)
st.dataframe(df_comp, use_container_width=True, hide_index=True)

st.subheader(f"3. Pronóstico Futuro a {h} Períodos con Intervalos de Confianza del 95 %")

fig = go.Figure()
fig.add_trace(go.Scatter(x=df["fecha"], y=df["valor"], mode="lines+markers", name="Serie histórica real", line=dict(color="#4A90E2", width=2), marker=dict(size=4)))
fechas_val = df["fecha"].iloc[-h:]
fig.add_trace(go.Scatter(x=fechas_val, y=pred_arma_val, mode="lines", name=f"Validación {label_arma}", line=dict(color="#E67E22", dash="dot", width=2)))
fig.add_trace(go.Scatter(x=fechas_val, y=pred_arima_val, mode="lines", name=f"Validación {label_arima}", line=dict(color="#1ABC9C", dash="dot", width=2)))

# Banda IC ARMA
fig.add_trace(
    go.Scatter(
        x=list(fechas_futuras) + list(fechas_futuras[::-1]),
        y=list(fc_arma["mean_ci_upper"]) + list(fc_arma["mean_ci_lower"][::-1]),
        fill="toself",
        fillcolor="rgba(230, 126, 34, 0.18)",
        line=dict(color="rgba(255,255,255,0)"),
        name="IC 95 % ARMA",
        hoverinfo="skip",
    )
)
fig.add_trace(go.Scatter(x=fechas_futuras, y=fc_arma["mean"], mode="lines+markers", name=f"Pronóstico {label_arma}", line=dict(color="#E67E22", width=2.5)))

# Banda IC ARIMA
fig.add_trace(
    go.Scatter(
        x=list(fechas_futuras) + list(fechas_futuras[::-1]),
        y=list(fc_arima["mean_ci_upper"]) + list(fc_arima["mean_ci_lower"][::-1]),
        fill="toself",
        fillcolor="rgba(26, 188, 156, 0.22)",
        line=dict(color="rgba(255,255,255,0)"),
        name="IC 95 % ARIMA",
        hoverinfo="skip",
    )
)
fig.add_trace(go.Scatter(x=fechas_futuras, y=fc_arima["mean"], mode="lines+markers", name=f"Pronóstico {label_arima}", line=dict(color="#1ABC9C", width=2.5)))

fig.update_layout(
    title=f"Comparación Histórica, Validación y Pronóstico a {h} Períodos",
    xaxis_title="Fecha",
    yaxis_title="Ventas mensuales (miles de S/)",
    hovermode="x unified",
    legend=dict(orientation="h", yanchor="bottom", y=-0.28, xanchor="center", x=0.5),
    height=460,
)
st.plotly_chart(fig, use_container_width=True)
st.dataframe(df_pronostico, use_container_width=True, hide_index=True)

st.subheader("4. Interpretación Gerencial Automática")
st.success(recomendacion_texto)

st.subheader("5. Exportar Resultados en PDF")
st.download_button(
    label="📄 Descargar Reporte Completo en PDF",
    data=pdf_bytes,
    file_name=f"Resultados_ARMA_vs_ARIMA_{datetime.now().strftime('%Y%m%d')}.pdf",
    mime="application/pdf",
    type="primary",
)
