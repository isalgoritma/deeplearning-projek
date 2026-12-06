import streamlit as st

from app_pages.common import (
    ASSETS_DIR,
    CLASS_NAMES_EN,
    CLASSES,
    EN_TO_ID,
    ID_TO_EN,
    MODEL_NAMES,
    MODEL_PATHS,
    class_group,
    example_path,
    format_decimal,
    format_percent,
    page_header,
)
from core import Prediction, predict


page_header(
    "Galeri Grad-CAM",
    "Eksplorasi perhatian model pada prediksi benar, salah, dan kelas yang tertukar.",
    "3",
)


@st.cache_data(show_spinner=False)
def cached_prediction(arch: str, image_bytes: bytes) -> Prediction:
    return predict(arch, image_bytes)


filter_columns = st.columns(3)
with filter_columns[0]:
    model_filter = st.selectbox("Model", ["Semua model", *MODEL_NAMES])
with filter_columns[1]:
    class_filter = st.selectbox("Kelas", ["Semua kelas", *CLASSES])
with filter_columns[2]:
    prediction_filter = st.selectbox(
        "Jenis prediksi", ["Semua jenis", "Benar", "Salah"]
    )

gallery_col, guide_col = st.columns([3, 1], gap="medium")
available_models = [
    model_name for model_name in MODEL_NAMES if MODEL_PATHS[model_name].is_file()
]
examples = [
    (english_name, path, path.read_bytes())
    for english_name in CLASS_NAMES_EN
    if (path := example_path(english_name)) is not None
]

records: list[tuple[str, str, Prediction]] = []
if available_models and examples:
    with st.spinner("Menjalankan kedua model pada foto contoh..."):
        for english_name, _, image_bytes in examples:
            for model_name in available_models:
                records.append(
                    (english_name, model_name, cached_prediction(model_name, image_bytes))
                )

selected_english = (
    ID_TO_EN[class_filter] if class_filter != "Semua kelas" else None
)
filtered_records = [
    (english_name, model_name, result)
    for english_name, model_name, result in records
    if (model_filter == "Semua model" or model_name == model_filter)
    and (selected_english is None or english_name == selected_english)
    and (
        prediction_filter == "Semua jenis"
        or (result["top1"] == english_name) == (prediction_filter == "Benar")
    )
]

with gallery_col:
    st.subheader("Contoh per kelas")
    st.caption("Prediksi dan Grad-CAM dihitung langsung dari kedua model.")
    if not available_models:
        st.info("Berkas model belum tersedia; hasil prediksi tidak ditampilkan.")
    elif not examples:
        st.info("Foto contoh belum tersedia.")
    elif not filtered_records:
        st.info("Tidak ada hasil yang cocok dengan filter tersebut.")
    else:
        for english_name in CLASS_NAMES_EN:
            class_results = [
                (model_name, result)
                for label, model_name, result in filtered_records
                if label == english_name
            ]
            if not class_results:
                continue
            sample_path = example_path(english_name)
            if sample_path is None:
                continue
            with st.container(border=True):
                st.markdown(f"**{EN_TO_ID[english_name]}**")
                st.caption(
                    f"Label asli: {english_name} · Kelompok: "
                    f"{class_group(english_name)}"
                )
                result_columns = st.columns(1 + len(class_results))
                with result_columns[0]:
                    st.caption("GAMBAR ASLI")
                    st.image(
                        sample_path,
                        alt=f"Foto {EN_TO_ID[english_name]}",
                        width="stretch",
                    )
                for column, (model_name, result) in zip(
                    result_columns[1:], class_results
                ):
                    with column:
                        st.caption(f"GRAD-CAM {model_name}")
                        st.image(
                            result["overlay"],
                            alt=(
                                f"Grad-CAM {model_name}, prediksi "
                                f"{result['label']}"
                            ),
                            width="stretch",
                        )
                        is_correct = result["top1"] == english_name
                        st.badge(
                            "Benar" if is_correct else "Salah",
                            color="green" if is_correct else "red",
                        )
                        st.markdown(f"**Prediksi: {result['label']}**")
                        st.badge(result["group"], color="blue")
                        st.caption(
                            f"Confidence · {format_percent(result['confidence'])}"
                        )
                        st.caption(f"Inferensi · {format_decimal(result['ms'])} ms")

    st.subheader("Grad-CAM evaluasi")
    gradcam_type = st.selectbox(
        "Jenis Grad-CAM",
        ["Benar", "Salah", "Kelas tertukar"],
        key="gradcam_evaluation_type",
    )
    gradcam_assets = {
        "Benar": "gradcam_benar.png",
        "Salah": "gradcam_salah.png",
        "Kelas tertukar": "gradcam_tertukar.png",
    }
    gradcam_path = ASSETS_DIR / gradcam_assets[gradcam_type]
    if gradcam_path.is_file():
        st.image(
            gradcam_path,
            alt=f"Grad-CAM evaluasi: {gradcam_type}",
            width="stretch",
        )
    else:
        st.info(f"Grad-CAM untuk kategori “{gradcam_type}” belum tersedia.")

with guide_col:
    with st.container(border=True):
        st.markdown("**Membaca Grad-CAM**")
        st.write(
            "Warna hangat pada peta menunjukkan area dengan kontribusi lebih "
            "tinggi terhadap prediksi model."
        )
        st.caption(
            "Tinjau fokus pada objek, pengaruh latar, dan perbedaan perhatian "
            "antar model. Grad-CAM bersifat kualitatif, bukan bukti lokalisasi pasti."
        )
