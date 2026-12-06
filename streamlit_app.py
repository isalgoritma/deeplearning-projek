import streamlit as st

from app_pages.common import placeholder_notice


st.set_page_config(
    page_title="Klasifikasi Sampah RealWaste",
    page_icon=":material/recycling:",
    layout="wide",
)

pages = [
    st.Page(
        "app_pages/classification.py",
        title="Klasifikasi",
        icon=":material/image_search:",
        default=True,
    ),
    st.Page(
        "app_pages/comparison.py",
        title="Perbandingan Model",
        icon=":material/compare_arrows:",
    ),
    st.Page(
        "app_pages/gradcam.py",
        title="Galeri Grad-CAM",
        icon=":material/visibility:",
    ),
    st.Page(
        "app_pages/about.py",
        title="Tentang",
        icon=":material/info:",
    ),
]
page = st.navigation(pages, position="hidden")

with st.sidebar:
    st.markdown(":green-badge[REALWASTE / LAB]")
    st.markdown("### Klasifikasi Sampah RealWaste")
    st.caption("Eksplorasi model CNN")
    st.space("large")
    for index, nav_page in enumerate(pages, start=1):
        st.page_link(
            nav_page,
            label=f"{index:02d}  {nav_page.title}",
            icon=nav_page.icon,
            width="stretch",
        )
    st.space("large")
    st.caption("Dataset: RealWaste, 9 kelas")
    st.caption("Proyek kuliah Deep Learning")

placeholder_notice()
page.run()
