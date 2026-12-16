# Simulador Web de Modelos ARMA vs. ARIMA (CON314)

Herramienta interactiva desarrollada en **Streamlit** y **Python** para el curso *Métodos Cuantitativos para los Negocios (CON314)* de la Escuela Profesional de Ciencias Contables de la Universidad Nacional del Altiplano (UNAP).

## ¿Qué hace esta herramienta?

1. **Ingreso y validación de datos:** Permite trabajar con la serie empresarial incluida (`datos.csv`, 60 observaciones mensuales de *Distribuidora Sur Andina S.A.C.*), subir un archivo CSV propio (`fecha`, `valor`) o simular series estacionarias y no estacionarias. Rechaza automáticamente series con menos de 50 observaciones.
2. **Diagnóstico de estacionariedad:** Aplica la prueba de **Dickey-Fuller Aumentada (ADF)** tanto a los niveles de la serie ($d = 0$) como a su primera diferencia ($d = 1$).
3. **Ajuste configurable:** Estima en paralelo un modelo **ARMA($p, 0, q$)** y un modelo **ARIMA($p, d, q$)** ($d \ge 1$) mediante `statsmodels`, con opción de incluir deriva (*drift*) cuando $d = 1$.
4. **Comparación metodológicamente válida:** Separa los últimos $h$ períodos como conjunto de validación para comparar el **RMSE** en la escala original, evalúa los residuos con la prueba de **Ljung-Box** y advierte explícitamente que los criterios **AIC y BIC** solo son comparables entre modelos con el mismo orden $d$.
5. **Pronóstico con intervalos de confianza e interpretación gerencial:** Reajusta ambos modelos con el 100 % de la serie, proyecta $h$ períodos futuros con bandas de confianza del 95 % en un gráfico interactivo y genera una recomendación automática en lenguaje no técnico.

## Instalación

Clona este repositorio y ejecuta los siguientes comandos en tu terminal (se recomienda usar Python 3.10 o superior):

```bash
pip install -r requirements.txt
```

## Ejecución

Inicia la aplicación web localmente con:

```bash
streamlit run app.py
```

Luego abre en tu navegador la dirección local que indique la terminal (por defecto `http://localhost:8501`).

## Captura de pantalla

*(Inserta aquí la captura de pantalla de tu aplicación funcionando en Streamlit antes de subir el repositorio a GitHub: `![Captura del simulador](captura.png)`)*