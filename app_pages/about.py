import streamlit as st

from app_pages.common import CLASSES, class_group, page_header


page_header(
    "Tentang",
    "Mengenal dataset, pendekatan, dan batasan proyek klasifikasi sampah.",
    "4",
)

with st.container(border=True):
    left, center, right = st.columns([5, 1, 2])
    with left:
        st.subheader("Dua arsitektur. Satu tujuan.")
        st.write(
            "Membandingkan MobileNetV2 dan ResNet50 untuk klasifikasi sampah, "
            "serta menelaah area perhatian model melalui Grad-CAM."
        )
    with center:
        st.caption("Kelas sampah")
        st.markdown("## 9")
    with right:
        st.caption("Lisensi dataset")
        st.markdown("**CC BY-NC-SA 4.0**")

st.subheader("Dataset RealWaste")
with st.container(border=True):
    st.write(
        "Sembilan kategori sampah untuk eksperimen klasifikasi citra. "
        "Pengelompokan berikut bersifat operasional antarmuka; ikuti fasilitas "
        "pengolahan setempat."
    )
    groups = ["Organik", "Daur ulang", "Residu"]
    group_columns = st.columns(3)
    for column, group in zip(group_columns, groups):
        with column:
            labels = [label for label in CLASSES if class_group(label) == group]
            with st.container(border=True):
                st.markdown(f"**{group}**")
                st.caption(" · ".join(labels))

st.subheader("Alur metode")
step_columns = st.columns(5, gap="small")
for column, step in zip(
    step_columns,
    [
        "01 Dataset",
        "02 Praproses",
        "03 Latih CNN",
        "04 Evaluasi",
        "05 Grad-CAM",
    ],
):
    with column:
        with st.container(border=True):
            st.caption(step)

limit_col, team_col = st.columns(2)
with limit_col:
    with st.container(border=True):
        st.subheader("Keterbatasan")
        st.markdown(
            "- Citra di luar domain dapat menurunkan keyakinan model.\n"
            "- Pencahayaan, latar, dan objek campuran memengaruhi prediksi.\n"
            "- Confidence bukan jaminan kebenaran prediksi.\n"
            "- Grad-CAM bukan bukti lokalisasi pasti."
        )
with team_col:
    with st.container(border=True):
        st.subheader("Identitas kelompok")
        st.caption("Proyek kuliah Deep Learning")
        st.write("Kelompok: [nama kelompok]")
        st.write("Anggota / NIM: [nama dan NIM]")
        st.write("Program studi: [program studi]")
        st.write("Dosen pengampu: [nama dosen]")

st.success(
    "Untuk pembelajaran dan penelitian nonkomersial. Cantumkan atribusi dataset "
    "dan patuhi lisensi CC BY-NC-SA 4.0.",
    icon=":material/info:",
)
