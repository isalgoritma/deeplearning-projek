import pandas as pd
import streamlit as st

from app_pages.common import (
    ASSETS_DIR,
    CLASS_NAMES_EN,
    EN_TO_ID,
    MODEL_NAMES,
    format_decimal,
    format_percent,
    page_header,
)


page_header(
    "Perbandingan Model",
    "Tinjau kinerja MobileNetV2 dan ResNet50 pada protokol evaluasi yang sama.",
    "2",
)


@st.cache_data(show_spinner=False)
def _read_csv(path: str, modified_ns: int) -> pd.DataFrame:
    del modified_ns
    return pd.read_csv(path, encoding="utf-8-sig")


def load_csv(filename: str) -> pd.DataFrame | None:
    path = ASSETS_DIR / filename
    if not path.is_file():
        return None
    return _read_csv(str(path), path.stat().st_mtime_ns)


def numeric(value: object) -> float | None:
    if pd.isna(value):
        return None
    return float(value)


def display_number(value: object, digits: int = 2) -> str:
    number = numeric(value)
    return "—" if number is None else format_decimal(number, digits)


def display_percent(value: object) -> str:
    number = numeric(value)
    return "—" if number is None else format_percent(number)


comparison = load_csv("tabel_perbandingan.csv")
if comparison is None:
    st.info("Tabel evaluasi belum tersedia. Nilai metrik akan muncul di sini setelah berkas CSV ditambahkan.")
else:
    st.success(
        "Metrik berikut berasal dari hasil evaluasi yang disediakan.",
        icon=":material/check_circle:",
    )

model_rows: dict[str, pd.Series] = {}
if comparison is not None and {"Model", "Akurasi", "Macro-F1"}.issubset(comparison.columns):
    for model_name in MODEL_NAMES:
        rows = comparison.loc[comparison["Model"] == model_name]
        if not rows.empty:
            model_rows[model_name] = rows.iloc[0]

model_columns = st.columns(len(MODEL_NAMES))
for index, (column, model_name) in enumerate(zip(model_columns, MODEL_NAMES), start=1):
    with column:
        with st.container(border=True):
            title_col, model_id_col = st.columns([2, 1], vertical_alignment="center")
            with title_col:
                st.subheader(model_name)
            with model_id_col:
                st.caption(f"MODEL {index:02}", text_alignment="right")
            row = model_rows.get(model_name)
            values = (
                [
                    ("Akurasi", "Akurasi", "percent"),
                    ("Macro-F1", "Macro-F1", "percent"),
                    ("Parameter", "Parameter", "integer"),
                    ("Ukuran", "Ukuran (MB)", "decimal"),
                    ("ms/citra", "Inferensi (ms/citra)", "decimal"),
                ]
                if row is not None
                else [
                    ("Akurasi", "", "percent"),
                    ("Macro-F1", "", "percent"),
                    ("Parameter", "", "integer"),
                    ("Ukuran", "", "decimal"),
                    ("ms/citra", "", "decimal"),
                ]
            )
            metric_columns = st.columns(5)
            for metric_column, (label, source_column, value_type) in zip(
                metric_columns, values
            ):
                with metric_column:
                    st.caption(label)
                    value = row.get(source_column) if row is not None else None
                    if value_type == "percent":
                        rendered = display_percent(value) if value is not None else "—"
                    elif value_type == "integer":
                        rendered = (
                            display_number(value, 0) if value is not None else "—"
                        )
                    else:
                        rendered = (
                            display_number(value) if value is not None else "—"
                        )
                    st.markdown(f"**{rendered}**")

st.subheader("Ringkasan evaluasi")
if comparison is None:
    st.info("Ringkasan evaluasi belum tersedia.")
else:
    summary = comparison.copy()
    percent_columns = [
        "Akurasi",
        "Macro-F1",
        "Akurasi 3 kelompok",
        "Macro-F1 3 kelompok",
    ]
    for column in percent_columns:
        if column in summary:
            summary[column] = summary[column].map(display_percent)
    if "Parameter" in summary:
        summary["Parameter"] = summary["Parameter"].map(
            lambda value: display_number(value, 0)
        )
    for column in ("Ukuran (MB)", "Waktu latih (menit)", "Inferensi (ms/citra)"):
        if column in summary:
            summary[column] = summary[column].map(display_number)
    st.dataframe(summary, hide_index=True, width="stretch")

view = st.segmented_control(
    "Visualisasi evaluasi",
    ["Kurva latih", "Confusion matrix", "Per kelas", "Fase 1 vs 2", "3 kelompok"],
    default="Per kelas",
    key="comparison_view",
)

if view == "Kurva latih":
    curve_columns = st.columns(len(MODEL_NAMES))
    for column, model_name in zip(curve_columns, MODEL_NAMES):
        with column:
            path = ASSETS_DIR / f"{model_name}_kurva.png"
            if path.is_file():
                st.image(path, alt=f"Kurva pelatihan {model_name}", width="stretch")
            else:
                st.info(f"Kurva pelatihan {model_name} belum tersedia.")
elif view == "Confusion matrix":
    path = ASSETS_DIR / "confusion_matrix.png"
    if path.is_file():
        st.image(path, alt="Confusion matrix sembilan kelas", width="stretch")
    else:
        st.info("Confusion matrix belum tersedia.")
elif view == "Per kelas":
    st.subheader("Evaluasi per kelas")
    class_rows = []
    for english_name in CLASS_NAMES_EN:
        row: dict[str, str] = {"Kelas RealWaste": EN_TO_ID[english_name]}
        for model_name in MODEL_NAMES:
            report = load_csv(f"{model_name}_laporan_kelas.csv")
            if report is None or report.empty:
                row[model_name] = "—"
                continue
            label_column = report.columns[0]
            matching = report.loc[report[label_column] == english_name]
            if matching.empty or "f1-score" not in matching:
                row[model_name] = "—"
            else:
                row[model_name] = display_percent(matching.iloc[0]["f1-score"])
        class_rows.append(row)
    st.dataframe(pd.DataFrame(class_rows), hide_index=True, width="stretch")
    st.caption("F1-score per kelas · set uji")
elif view == "Fase 1 vs 2":
    phase_table = load_csv("tabel_fase1_vs_fase2.csv")
    if phase_table is None:
        st.info("Tabel fase 1 vs 2 belum tersedia.")
    else:
        for column in ("Akurasi", "Macro-F1"):
            if column in phase_table:
                phase_table[column] = phase_table[column].map(display_percent)
        st.dataframe(phase_table, hide_index=True, width="stretch")
else:
    st.subheader("Evaluasi tiga kelompok")
    group_metric_columns = st.columns(2)
    for column, label in zip(
        group_metric_columns, ["Akurasi 3 kelompok", "Macro-F1 3 kelompok"]
    ):
        with column:
            with st.container(border=True):
                st.caption(label)
                values = [
                    f"{name}: {display_percent(model_rows[name].get(label))}"
                    if name in model_rows and label in model_rows[name]
                    else f"{name}: —"
                    for name in MODEL_NAMES
                ]
                for value in values:
                    st.markdown(f"**{value}**")
    path = ASSETS_DIR / "confusion_3kelompok.png"
    if path.is_file():
        st.image(path, alt="Confusion matrix tiga kelompok", width="stretch")
    else:
        st.info("Confusion matrix tiga kelompok belum tersedia.")

with st.container(border=True):
    st.markdown("**Kesimpulan**")
    required = {"Akurasi", "Macro-F1", "Ukuran (MB)", "Inferensi (ms/citra)"}
    if comparison is None or not required.issubset(comparison.columns):
        st.caption(
            "Kesimpulan belum dapat dihitung karena metrik evaluasi belum tersedia."
        )
    elif all(name in model_rows for name in MODEL_NAMES) and all(
        numeric(model_rows[name][column]) is not None
        for name in MODEL_NAMES
        for column in required
    ):
        first, second = MODEL_NAMES
        first_row, second_row = model_rows[first], model_rows[second]
        accuracy_delta = abs(
            numeric(first_row["Akurasi"]) - numeric(second_row["Akurasi"])
        ) * 100
        f1_delta = abs(
            numeric(first_row["Macro-F1"]) - numeric(second_row["Macro-F1"])
        ) * 100
        accuracy_leader = (
            first if numeric(first_row["Akurasi"]) > numeric(second_row["Akurasi"])
            else second if numeric(first_row["Akurasi"]) < numeric(second_row["Akurasi"])
            else None
        )
        f1_leader = (
            first if numeric(first_row["Macro-F1"]) > numeric(second_row["Macro-F1"])
            else second if numeric(first_row["Macro-F1"]) < numeric(second_row["Macro-F1"])
            else None
        )
        accuracy_text = (
            f"{accuracy_leader} memiliki akurasi lebih tinggi dengan selisih "
            f"{format_decimal(accuracy_delta)} poin persentase."
            if accuracy_leader
            else "Akurasi kedua model sama."
        )
        f1_text = (
            f"{f1_leader} memiliki Macro-F1 lebih tinggi dengan selisih "
            f"{format_decimal(f1_delta)} poin persentase."
            if f1_leader
            else "Macro-F1 kedua model sama."
        )
        size_values = {
            name: numeric(model_rows[name]["Ukuran (MB)"]) for name in MODEL_NAMES
        }
        latency_values = {
            name: numeric(model_rows[name]["Inferensi (ms/citra)"])
            for name in MODEL_NAMES
        }
        smaller_model = min(size_values, key=size_values.__getitem__)
        faster_model = min(latency_values, key=latency_values.__getitem__)
        st.caption(
            f"{accuracy_text} {f1_text} "
            f"{smaller_model} memiliki ukuran berkas lebih kecil "
            f"({format_decimal(size_values[smaller_model])} MB), sedangkan "
            f"{faster_model} memiliki waktu inferensi lebih rendah "
            f"({format_decimal(latency_values[faster_model])} ms/citra). "
            "Perbandingan ini terbatas pada hasil evaluasi yang tersedia."
        )
    else:
        st.caption("Kesimpulan belum dapat dihitung karena ada metrik yang kosong.")
