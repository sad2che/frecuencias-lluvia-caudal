import io
import numpy as np
import pandas as pd
import scipy.stats as stats
import matplotlib.pyplot as plt
import streamlit as st

st.set_page_config(page_title="Suite Hidrológica", page_icon="🌧️", layout="wide")

TABLA_SK = {
    5:  {0.2: 0.45,  0.1: 0.51,  0.05: 0.56,  0.01: 0.67},
    8:  {0.2: 0.385, 0.1: 0.44,  0.05: 0.485, 0.01: 0.58},
    10: {0.2: 0.32,  0.1: 0.37,  0.05: 0.41,  0.01: 0.49},
    13: {0.2: 0.295, 0.1: 0.335, 0.05: 0.375, 0.01: 0.445},
    15: {0.2: 0.27,  0.1: 0.30,  0.05: 0.34,  0.01: 0.40},
    18: {0.2: 0.25,  0.1: 0.28,  0.05: 0.315, 0.01: 0.38},
    20: {0.2: 0.23,  0.1: 0.26,  0.05: 0.29,  0.01: 0.36},
    25: {0.2: 0.21,  0.1: 0.24,  0.05: 0.27,  0.01: 0.32},
    30: {0.2: 0.19,  0.1: 0.22,  0.05: 0.24,  0.01: 0.29},
    35: {0.2: 0.18,  0.1: 0.20,  0.05: 0.23,  0.01: 0.27},
    40: {0.2: 0.17,  0.1: 0.19,  0.05: 0.21,  0.01: 0.25},
    45: {0.2: 0.16,  0.1: 0.18,  0.05: 0.20,  0.01: 0.24},
    50: {0.2: 0.15,  0.1: 0.17,  0.05: 0.19,  0.01: 0.23}
}

def calcular_precipitaciones(columnas_datos, periodos_retorno, nivel_alfa):
    res_pdf = pd.DataFrame(index=periodos_retorno)
    res_pdf.index.name = 'TR (años)'
    res_idf = pd.DataFrame(index=periodos_retorno)
    res_idf.index.name = 'TR (años)'
    resumen, lista_detalles, informes = [], [], []

    for dur, valores in columnas_datos.items():
        if len(valores) < 3:
            continue
        serie = pd.Series(valores).sort_values(ascending=False).reset_index(drop=True)
        n = len(serie)
        m = np.arange(1, n + 1)
        tr_emp = (n + 1) / m
        prob_emp = 1 - (1 / tr_emp)
        y_barra = serie.mean()
        sy = serie.std(ddof=1)
        cv = sy / y_barra
        alfa_g = 1.281 / sy
        beta_g = y_barra - 0.4506 * sy
        prob_teo = np.exp(-np.exp(-alfa_g * (serie - beta_g)))
        desv = np.abs(prob_emp - prob_teo)
        var_max = desv.max()

        lista_detalles.append(pd.DataFrame({
            'Duración (h)': f"{dur:g} h", 'm': m, 'Dato_Ordenado (mm)': serie.round(2),
            'TR_Empirico': np.round(tr_emp, 4), 'P_Empirica': np.round(prob_emp, 4),
            'P_Teorica_Gumbel': np.round(prob_teo, 4), 'Desviacion': np.round(desv, 4)
        }))

        ns = sorted(TABLA_SK.keys())
        delta_adm = float(np.interp(n, ns, [TABLA_SK[k][nivel_alfa] for k in ns]))
        aceptado = var_max <= delta_adm

        resumen.append({
            'Duración': f"{dur:g} h", 'n': n, 'Media (mm)': round(y_barra, 2), 'Desv.Std': round(sy, 2),
            'Alfa': round(alfa_g, 4), 'Beta': round(beta_g, 2), 'Var.Máx': round(var_max, 4),
            'Límite SK': round(delta_adm, 4), 'Ajuste': "✅ Aceptado" if aceptado else "❌ No aceptado"
        })

        regimen = "régimen regular" if cv < 0.25 else ("variabilidad moderada" if cv <= 0.45 else "alta torrencialidad")
        veredicto = "ES VÁLIDO" if aceptado else "NO ES VÁLIDO (revisar valores atípicos)"
        informes.append(f"- **{dur:g} horas (n={n}):** Media = {y_barra:.1f} mm (±{sy:.1f}), {regimen} (Cv={cv:.2f}). Moda β = {beta_g:.1f} mm, escala α = {alfa_g:.4f}. Ajuste Gumbel **{veredicto}**.")

        lluvias_p = [beta_g - (1 / alfa_g) * np.log(-np.log(1 - (1 / tr))) for tr in periodos_retorno]
        res_pdf[f"{dur:g} h"] = lluvias_p
        res_idf[f"{dur:g} h"] = [p / dur for p in lluvias_p]

    df_det = pd.concat(lista_detalles, ignore_index=True) if lista_detalles else pd.DataFrame()
    return pd.DataFrame(resumen), res_pdf.round(2), res_idf.round(2), df_det, "\n".join(informes)


def calcular_caudales(estaciones_datos, periodos_retorno, nivel_alfa):
    res_est, resumen, lista_detalles, informes = {}, [], [], []

    for est, valores in estaciones_datos.items():
        vals = [v for v in valores if v > 0]
        if len(vals) < 4:
            continue
        serie = pd.Series(vals).sort_values(ascending=False).reset_index(drop=True)
        n = len(serie)
        m = np.arange(1, n + 1)
        tr_emp = (n + 1) / m
        prob_emp = 1 - (1 / tr_emp)
        media = serie.mean()
        std = serie.std(ddof=1)
        cv = std / media

        ns = sorted(TABLA_SK.keys())
        delta_adm = float(np.interp(n, ns, [TABLA_SK[k][nivel_alfa] for k in ns]))

        alfa_g = 1.281 / std
        beta_g = media - 0.4506 * std
        p_gum = np.exp(-np.exp(-alfa_g * (serie - beta_g)))
        d_gum = np.abs(prob_emp - p_gum).max()
        q_gum = [beta_g - (1 / alfa_g) * np.log(-np.log(1 - (1 / tr))) for tr in periodos_retorno]

        log_q = np.log(serie)
        mu_ln, sig_ln = log_q.mean(), log_q.std(ddof=1)
        p_ln = stats.norm.cdf(log_q, loc=mu_ln, scale=sig_ln)
        d_ln = np.abs(prob_emp - p_ln).max()
        q_ln = [np.exp(stats.norm.ppf(1 - 1 / tr, loc=mu_ln, scale=sig_ln)) for tr in periodos_retorno]

        l10 = np.log10(serie)
        mu3, sig3, sk3 = l10.mean(), l10.std(ddof=1), l10.skew()
        if abs(sk3) < 0.05:
            p_lp3 = stats.norm.cdf(l10, loc=mu3, scale=sig3)
            q_lp3 = [10**(stats.norm.ppf(1 - 1 / tr, loc=mu3, scale=sig3)) for tr in periodos_retorno]
        else:
            p_lp3 = stats.pearson3.cdf(l10, skew=sk3, loc=mu3, scale=sig3)
            q_lp3 = [10**(stats.pearson3.ppf(1 - 1 / tr, skew=sk3, loc=mu3, scale=sig3)) for tr in periodos_retorno]
        d_lp3 = np.abs(prob_emp - p_lp3).max()

        errores = {'Gumbel': d_gum, 'Log-Normal': d_ln, 'Log-Pearson III': d_lp3}
        mejor = min(errores, key=errores.get)

        df_q = pd.DataFrame({'Gumbel (m³/s)': q_gum, 'Log-Normal (m³/s)': q_ln, 'Log-Pearson III (m³/s)': q_lp3}, index=periodos_retorno).round(2)
        df_q.index.name = 'TR (años)'
        res_est[est] = {'tabla_q': df_q, 'tr_emp': tr_emp, 'q_emp': serie.values}

        resumen.append({
            'Estación': est, 'n': n, 'Q Medio (m³/s)': round(media, 2), 'Desv.Std': round(std, 2), 'Cv': round(cv, 2),
            'Desv.Gumbel': round(d_gum, 3), 'Desv.LogNorm': round(d_ln, 3), 'Desv.LP3': round(d_lp3, 3),
            'Límite SK': round(delta_adm, 3), 'Mejor Ajuste': f"🏆 {mejor}" if errores[mejor] <= delta_adm else f"⚠️ {mejor} (>SK)"
        })
        lista_detalles.append(pd.DataFrame({
            'Estación': est, 'm': m, 'Q_Ordenado': serie.round(2), 'TR_Emp': np.round(tr_emp, 3),
            'P_Emp': np.round(prob_emp, 4), 'P_Gumbel': np.round(p_gum, 4), 'P_LogNorm': np.round(p_ln, 4), 'P_LP3': np.round(p_lp3, 4)
        }))

        torr = "régimen regular" if cv < 0.35 else ("variabilidad moderada" if cv <= 0.70 else "alta torrencialidad fluvial")
        informes.append(f"- **{est} (n={n}):** Q medio = {media:.1f} m³/s (±{std:.1f}), {torr} (Cv={cv:.2f}). Mejor ley: **{mejor}** (desv={errores[mejor]:.3f} vs límite {delta_adm:.3f}).")

    df_det = pd.concat(lista_detalles, ignore_index=True) if lista_detalles else pd.DataFrame()
    return pd.DataFrame(resumen), res_est, df_det, "\n".join(informes)

st.title("🌧️🌊 Suite Hidrológica: Lluvias y Caudales Máximos")

with st.expander("ℹ️ Ayuda / ¿Cómo usar esta herramienta?"):
    st.markdown("1. **Elige el módulo** a la izquierda.\n2. **Pega tus columnas desde Excel** (`Ctrl+C` → `Ctrl+V`) en la tabla.\n3. **Pulsa Calcular** y descarga el Excel completo.")

with st.sidebar:
    st.header("⚙️ Configuración")
    modo = st.radio("Selecciona el estudio:", ["🌧️ Precipitaciones (P-D-F / I-D-F)", "🌊 Caudales Máximos (Avenidas)"])
    es_precip = "Precipitaciones" in modo
    ubicacion = st.text_input("📍 Pluviómetro / Zona:" if es_precip else "📍 Cuenca / Río / Zona:", value="Estación Zaragoza (9434)" if es_precip else "Río Ebro - Tramo Medio")
    cols_txt = st.text_input("Duraciones en horas (por comas):" if es_precip else "Estaciones de aforo (por comas):", value="1, 3, 6, 12, 24" if es_precip else "Estación Principal")
    num_filas = st.number_input("Número de filas (años):", min_value=5, max_value=100, value=15)
    trs_txt = st.text_input("Periodos de Retorno TR (años):", value="2, 5, 10, 20, 50, 100" if es_precip else "2, 5, 10, 25, 50, 100, 500")
    alfa = st.selectbox("Significancia Smirnov-Kolmogorov (α):", [0.20, 0.10, 0.05, 0.01], index=2)



nombres_cols = [c.strip() for c in cols_txt.split(",") if c.strip()]
sufijo = " h (mm)" if es_precip else " (m³/s)"
columnas_df = [f"{c}{sufijo}" for c in nombres_cols]
df_vacio = pd.DataFrame("", index=[f"Año {i+1}" for i in range(num_filas)], columns=columnas_df)

st.subheader("1. Introduce o pega tus datos desde Excel (`Ctrl+C` → `Ctrl+V`)")
df_editado = st.data_editor(df_vacio, use_container_width=True, height=350)

if st.button("▶ Calcular y Generar Resultados", type="primary"):
    try:
        trs = [float(x.strip()) for x in trs_txt.split(",") if x.strip()]
        nom_limpio = "".join(c if c.isalnum() or c in (' ', '-', '_') else '' for c in ubicacion).strip().replace(' ', '_') or "Estudio"

        datos_limpios = {}
        for idx, nombre_orig in enumerate(nombres_cols):
            col_actual = columnas_df[idx]
            serie_str = df_editado[col_actual].astype(str).str.replace(",", ".").str.strip()
            vals = pd.to_numeric(serie_str, errors="coerce").dropna().tolist()
            if vals:
                datos_limpios[float(nombre_orig) if es_precip else nombre_orig] = vals

        if not datos_limpios:
            st.warning("⚠️ No se han detectado datos numéricos en la tabla. Pega tus valores antes de calcular.")
            st.stop()

        excel_buf = io.BytesIO()

        if es_precip:
            df_res, df_pdf, df_idf, df_det, inf = calcular_precipitaciones(datos_limpios, trs, alfa)
            df_res.insert(0, "Pluviómetro / Zona", ubicacion)
            st.subheader(f"2. Ajuste de Gumbel — {ubicacion}")
            st.dataframe(df_res, use_container_width=True)
            st.subheader("3. Interpretación Hidrológica Automática")
            st.info(f"📍 **{ubicacion}**\n\n{inf}")

            c1, c2 = st.columns(2)
            with c1:
                st.subheader("4. Profundidad P-D-F (mm)")
                st.dataframe(df_pdf, use_container_width=True)
            with c2:
                st.subheader("5. Intensidad I-D-F (mm/h)")
                st.dataframe(df_idf, use_container_width=True)

            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.5))
            fig.suptitle(f"Estudio Pluviométrico: {ubicacion}", fontweight="bold")
            durs = [float(c.replace("h", "").strip()) for c in df_pdf.columns]
            for tr in df_pdf.index:
                ax1.plot(durs, df_pdf.loc[tr], marker="o", label=f"TR={tr:g} años")
                ax2.plot(durs, df_idf.loc[tr], marker="s", label=f"TR={tr:g} años")
            ax1.set(title="Curvas P-D-F", xlabel="Duración (h)", ylabel="Profundidad (mm)")
            ax1.grid(True, ls="--", alpha=0.6); ax1.legend()
            ax2.set(title="Curvas I-D-F", xlabel="Duración (h)", ylabel="Intensidad (mm/h)")
            ax2.grid(True, ls="--", alpha=0.6); ax2.legend()
            plt.tight_layout()
            st.pyplot(fig)

            with pd.ExcelWriter(excel_buf, engine="openpyxl") as w:
                df_res.to_excel(w, sheet_name="Ajuste", index=False)
                pd.DataFrame({"Informe": [f"Pluviómetro: {ubicacion}"] + inf.split("\n")}).to_excel(w, sheet_name="Interpretacion", index=False)
                df_pdf.to_excel(w, sheet_name="PDF_mm")
                df_idf.to_excel(w, sheet_name="IDF_mm_h")
                df_det.to_excel(w, sheet_name="Detalle_Paso_a_Paso", index=False)
            nombre_archivo = f"Lluvias_PDF_IDF_{nom_limpio}.xlsx"

        else:
            df_res, res_est, df_det, inf = calcular_caudales(datos_limpios, trs, alfa)
            df_res.insert(0, "Cuenca / Río", ubicacion)
            st.subheader(f"2. Comparativa de Leyes — {ubicacion}")
            st.dataframe(df_res, use_container_width=True)
            st.subheader("3. Diagnóstico Hidrológico de Avenidas")
            st.success(f"📍 **{ubicacion}**\n\n{inf}")

            with pd.ExcelWriter(excel_buf, engine="openpyxl") as w:
                df_res.to_excel(w, sheet_name="Comparativa", index=False)
                pd.DataFrame({"Informe": [f"Cuenca: {ubicacion}"] + inf.split("\n")}).to_excel(w, sheet_name="Interpretacion", index=False)
                for est, info in res_est.items():
                    st.subheader(f"Caudales de Diseño (m³/s) — {est}")
                    st.dataframe(info["tabla_q"], use_container_width=True)
                    info["tabla_q"].to_excel(w, sheet_name=f"Q_{est[:25]}")
                df_det.to_excel(w, sheet_name="Detalle_Paso_a_Paso", index=False)

            fig, axes = plt.subplots(1, len(res_est), figsize=(7 * len(res_est), 4.8), squeeze=False)
            fig.suptitle(f"Estudio de Avenidas: {ubicacion}", fontweight="bold")
            for i, (est, info) in enumerate(res_est.items()):
                ax = axes[0, i]; df_q = info["tabla_q"]
                ax.scatter(info["tr_emp"], info["q_emp"], color="black", zorder=5, label="Histórico (Weibull)")
                ax.plot(df_q.index, df_q["Gumbel (m³/s)"], marker="o", ls="--", label="Gumbel")
                ax.plot(df_q.index, df_q["Log-Normal (m³/s)"], marker="s", ls="-.", label="Log-Normal")
                ax.plot(df_q.index, df_q["Log-Pearson III (m³/s)"], marker="^", lw=2, label="Log-Pearson III")
                ax.set_xscale("log")
                ax.set(title=est, xlabel="TR (años - escala log)", ylabel="Caudal Q (m³/s)")
                ax.grid(True, which="both", ls="--", alpha=0.5); ax.legend()
            plt.tight_layout()
            st.pyplot(fig)
            nombre_archivo = f"Caudales_Avenidas_{nom_limpio}.xlsx"

        st.download_button(
            label="📥 Descargar Excel Completo",
            data=excel_buf.getvalue(),
            file_name=nombre_archivo,
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        )

    except Exception as e:
        st.error(f"⚠️ Error al procesar los datos: {e}")


