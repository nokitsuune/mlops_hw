from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

EXAMPLES = Path(__file__).parent / "examples"
COLORS = {"Базовая": "#2266B0", "Новая": "#CB592E"}


def read_predictions(file, label):
    try:
        separator = ","
        if hasattr(file, "getvalue"):
            header = file.getvalue().split(b"\n", 1)[0]
            if header.count(b";") > header.count(b","):
                separator = ";"
        frame = pd.read_csv(file, sep=separator, decimal="," if separator == ";" else ".",
                            skip_blank_lines=False)
    except (ValueError, UnicodeError, pd.errors.ParserError):
        st.error(f"{label} выборка — проверьте формат CSV и кодировку UTF-8")
        st.stop()

    if frame.empty:
        st.error(f"{label} выборка не содержит данных")
        st.stop()
    columns = frame.columns.tolist()
    default = next((name for name in ("prediction", "predictions", "predicted_price", "y_pred")
                    if name in columns), columns[0])
    column = default
    if len(columns) > 1:
        column = st.selectbox(f"{label} — столбец прогноза", columns, index=columns.index(default))
    values = pd.to_numeric(frame[column], errors="coerce")
    valid = np.isfinite(values)
    if not valid.any():
        st.error(f"{label} выборка — нет числовых прогнозов")
        st.stop()
    if not valid.all():
        st.warning(f"{label} выборка — пропущено строк с некорректной ценой: {(~valid).sum()}")
    return values[valid].to_numpy(dtype=float)


def charts(samples, bins):
    edges = np.histogram_bin_edges(np.concatenate(list(samples.values())), bins=bins)
    histograms, quantiles = [], []
    levels = np.linspace(0, 1, 101)
    for name, values in samples.items():
        counts, _ = np.histogram(values, bins=edges)
        histograms.append(pd.DataFrame({
            "Выборка": name, "От": edges[:-1], "До": edges[1:],
            "Объектов": counts, "Доля": counts / len(values),
        }))
        quantiles.append(pd.DataFrame({
            "Выборка": name, "Квантиль": levels, "Цена": np.quantile(values, levels),
        }))

    color = alt.Color("Выборка:N", title=None, legend=alt.Legend(orient="top"),
                      scale=alt.Scale(domain=list(samples), range=[COLORS[k] for k in samples]))
    hist = alt.Chart(pd.concat(histograms)).mark_bar(opacity=0.62).encode(
        x=alt.X("От:Q", bin="binned", title="Прогноз цены"), x2="До:Q",
        y=alt.Y("Доля:Q", stack=None, axis=alt.Axis(format=".0%")), color=color,
        tooltip=["Выборка:N", alt.Tooltip("От:Q", format=".2f"), alt.Tooltip("До:Q", format=".2f"),
                 "Объектов:Q", alt.Tooltip("Доля:Q", format=".1%")],
    )
    curve = alt.Chart(pd.concat(quantiles)).mark_line(strokeWidth=3, point=False).encode(
        x=alt.X("Квантиль:Q", axis=alt.Axis(format=".0%")),
        y=alt.Y("Цена:Q", title="Прогноз цены"), color=color,
        tooltip=["Выборка:N", alt.Tooltip("Квантиль:Q", format=".0%"),
                 alt.Tooltip("Цена:Q", format=".2f")],
    )
    return hist, curve


def main():
    st.set_page_config(page_title="Прогнозы цен", layout="wide")
    st.title("Прогнозы цен на жильё")
    with st.sidebar:
        st.header("Выборки")
        st.caption("CSV с колонкой prediction или другим числовым столбцом")
        files = {name: st.file_uploader(name, type="csv") for name in COLORS}
        bins = st.slider("Интервалы гистограммы", 5, 50, 20)

    uploads = {name: file for name, file in files.items() if file is not None}
    if not uploads:
        st.caption("Пример · базовая выборка за 21 марта 2026 года, новая за 17 сентября")
        uploads = {"Базовая": EXAMPLES / "base.csv", "Новая": EXAMPLES / "new.csv"}
    elif len(uploads) == 1:
        st.caption("Для сравнения добавьте второй CSV в боковой панели")

    samples = {name: read_predictions(file, name) for name, file in uploads.items()}
    for name, values in samples.items():
        st.subheader(name)
        cols = st.columns(4)
        cols[0].metric("Объектов", len(values))
        cols[1].metric("Средняя цена", f"{values.mean():,.2f}")
        cols[2].metric("Медиана", f"{np.median(values):,.2f}")
        cols[3].metric("90-й процентиль", f"{np.quantile(values, 0.9):,.2f}")

    if len(samples) == 2:
        delta = np.median(samples["Новая"]) - np.median(samples["Базовая"])
        st.write(f"Разница медиан (новая − базовая)  {delta:+,.2f}")

    hist, curve = charts(samples, bins)
    left, right = st.columns(2)
    left.subheader("Распределение цен")
    left.caption("Доля объектов в каждом ценовом интервале")
    left.altair_chart(hist, use_container_width=True)
    right.subheader("Цены по квантилям")
    right.caption("На отметке 50% показана медиана каждой выборки")
    right.altair_chart(curve, use_container_width=True)


if __name__ == "__main__":
    main()
