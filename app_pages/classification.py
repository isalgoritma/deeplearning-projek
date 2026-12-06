import hashlib
from io import BytesIO
from pathlib import Path

import streamlit as st
from PIL import Image, UnidentifiedImageError

from app_pages.common import (
    CLASSES,
    MODE_TAMPILAN,
    MODEL_NAMES,
    MODEL_PATHS,
    example_image,
    example_path,
    format_decimal,
    format_percent,
    page_header,
)
from core import Prediction, predict


page_header(
    "Klasifikasi",
    "Kenali jenis sampah dan bandingkan perhatian dua model CNN melalui Grad-CAM.",
    "1",
)

upload_col, model_col = st.columns([3, 1], vertical_alignment="bottom")
uploaded = None
upload_error = None
upload_image = None
upload_bytes = None

with upload_col:
    with st.container(border=True):
        uploaded = st.file_uploader(
            "Tarik dan lepas gambar di sini — JPG atau PNG",
            key="classification_upload",
        )
        if uploaded is None:
            st.caption("Unggah satu gambar sampah atau pilih contoh di bawah.")
        elif Path(uploaded.name).suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            upload_error = (
                f"Format {Path(uploaded.name).suffix or 'berkas'} tidak didukung. "
                "Gunakan JPG atau PNG."
            )
        else:
            upload_bytes = uploaded.getvalue()
            try:
                upload_image = Image.open(BytesIO(upload_bytes)).convert("RGB")
                st.success(f"{uploaded.name} · siap dianalisis")
            except (UnidentifiedImageError, OSError):
                upload_error = "Berkas tidak dapat dibaca sebagai gambar JPG atau PNG."
        if upload_error:
            st.error(upload_error)

with model_col:
    model_choice = st.selectbox(
        "Model",
        ["Bandingkan keduanya", *MODEL_NAMES],
        key="classification_model",
    )
    selected_example = st.session_state.get("selected_example")
    has_valid_upload = upload_image is not None
    can_classify = upload_error is None and (
        has_valid_upload or selected_example is not None
    )
    classify_clicked = st.button(
        "Klasifikasikan",
        type="primary",
        disabled=not can_classify,
        width="stretch",
        key="classify_button",
    )

st.subheader("Coba contoh")
st.caption("9 kelas · foto contoh")
example_columns = st.columns(len(CLASSES), gap="small")
for column, label in zip(example_columns, CLASSES):
    with column:
        st.image(example_image(label), alt=f"Foto kelas {label}", width="stretch")
        if st.button(label, key=f"example_{label}", width="stretch"):
            st.session_state.selected_example = label
            st.session_state.classification_result = None
            st.rerun()

if uploaded is not None:
    selected_label = None
    display_image = upload_image
    display_name = uploaded.name
    data_bytes = upload_bytes if upload_image is not None else None
else:
    selected_label = selected_example
    display_image = example_image(selected_label) if selected_label else None
    display_name = (
        f"Contoh kelas {selected_label}" if selected_label else None
    )
    selected_path = example_path(selected_label) if selected_label else None
    data_bytes = selected_path.read_bytes() if selected_path else None

signature = None
if data_bytes is not None:
    signature = (
        hashlib.sha256(data_bytes).hexdigest(),
        model_choice,
    )

if classify_clicked and data_bytes is not None:
    selected_models = (
        MODEL_NAMES if model_choice == "Bandingkan keduanya" else [model_choice]
    )
    model_results: dict[str, Prediction | None] = {}
    with st.spinner("Menjalankan prediksi dan Grad-CAM..."):
        for model_name in selected_models:
            if MODEL_PATHS[model_name].is_file():
                model_results[model_name] = predict(model_name, data_bytes)
            else:
                model_results[model_name] = None
    st.session_state.classification_result = {
        "signature": signature,
        "results": model_results,
    }

st.subheader("Hasil klasifikasi")
if upload_error:
    with st.container(border=True):
        st.error("File tidak dapat diproses")
        st.write(upload_error)
        st.caption("Pilih gambar lain berformat JPG/PNG melalui area unggah di atas.")
else:
    current_result = st.session_state.get("classification_result")
    if (
        display_image is not None
        and current_result is not None
        and current_result["signature"] == signature
    ):
        model_results = current_result["results"]
        available_results = [
            (model_name, result)
            for model_name, result in model_results.items()
            if result is not None
        ]
        if any(result["confidence"] < 0.60 for _, result in available_results):
            st.warning(
                "Keyakinan rendah, gambar mungkin di luar domain RealWaste.",
                icon=":material/warning:",
            )
        elif MODE_TAMPILAN:
            st.caption("Prediksi model yang tersedia ditampilkan di bawah.")

        result_columns = st.columns(1 + len(model_results))
        with result_columns[0]:
            st.markdown("**Gambar asli**")
            st.image(display_image, alt="Gambar sampah yang dipilih", width="stretch")
            with st.container(border=True):
                st.markdown(f"**{display_name}**")
                st.caption("Gambar masukan untuk prediksi.")

        if not available_results:
            with result_columns[1]:
                st.info(
                    "Tambahkan berkas model untuk menjalankan prediksi dan Grad-CAM.",
                    icon=":material/pending:",
                )
        else:
            for column, (model_name, result) in zip(
                result_columns[1:], available_results
            ):
                with column:
                    st.markdown(f"**Grad-CAM {model_name}**")
                    st.image(
                        result["overlay"],
                        alt=f"Grad-CAM {model_name} untuk {result['label']}",
                        width="stretch",
                    )
                    with st.container(border=True):
                        st.subheader(result["label"])
                        group_colors = {
                            "Organik": "green",
                            "Daur ulang": "blue",
                            "Residu": "orange",
                        }
                        st.badge(
                            result["group"],
                            color=group_colors[result["group"]],
                        )
                        st.caption(
                            f"Confidence · {format_percent(result['confidence'])}"
                        )
                        st.progress(
                            result["confidence"],
                            text=format_percent(result["confidence"]),
                        )
                        st.caption("Top-3 prediksi")
                        for rank, item in enumerate(result["top3"], start=1):
                            st.caption(
                                f"{rank}. {item['label']} · "
                                f"{format_percent(item['confidence'])}"
                            )
                        st.caption(f"Waktu inferensi · {format_decimal(result['ms'])} ms")
    elif display_image is None:
        with st.container(border=True, height=330, vertical_alignment="center"):
            with st.container(horizontal=True, horizontal_alignment="center"):
                st.badge("LANGKAH 01 / 03", color="green")
            st.subheader("Mulai dari satu gambar sampah", text_alignment="center")
            st.caption(
                "Unggah JPG/PNG atau pilih contoh untuk melihat prediksi "
                "dan Grad-CAM.",
                text_alignment="center",
            )
            with st.container(horizontal=True, horizontal_alignment="center"):
                st.caption("01 Pilih gambar")
                st.caption("→")
                st.caption("02 Pilih model")
                st.caption("→")
                st.caption("03 Klasifikasikan")
    else:
        with st.container(border=True, height=220, vertical_alignment="center"):
            st.subheader("Gambar siap dianalisis", text_alignment="center")
            st.caption(
                "Pilih model, lalu tekan Klasifikasikan untuk menjalankan "
                "prediksi dan Grad-CAM.",
                text_alignment="center",
            )
