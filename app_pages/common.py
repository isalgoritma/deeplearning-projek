import json
from pathlib import Path

import streamlit as st
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
EXAMPLES_DIR = ROOT / "contoh"
ASSETS_DIR = ROOT / "assets"
MODEL_PATHS = {
    name: ROOT / "models" / f"{name}.keras"
    for name in ("MobileNetV2", "ResNet50")
}
MODEL_NAMES = list(MODEL_PATHS)
MODE_TAMPILAN = not all(path.is_file() for path in MODEL_PATHS.values())

CLASS_NAMES_EN = json.loads((ROOT / "class_names.json").read_text(encoding="utf-8"))
CONFIG = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
EN_TO_ID = {
    "Cardboard": "Karton",
    "Food Organics": "Sisa makanan",
    "Glass": "Kaca",
    "Metal": "Logam",
    "Miscellaneous Trash": "Sampah lain",
    "Paper": "Kertas",
    "Plastic": "Plastik",
    "Textile Trash": "Tekstil",
    "Vegetation": "Vegetasi",
}
ID_TO_EN = {indonesian: english for english, indonesian in EN_TO_ID.items()}
CLASSES = [EN_TO_ID[name] for name in CLASS_NAMES_EN]
GROUPS = CONFIG["GROUP"]
GROUP_NAMES = CONFIG["group_names"]
LAST_CONV = CONFIG["LAST_CONV"]
IMAGE_SIZE = int(CONFIG["IMG"])


def page_header(title: str, description: str, page_number: str) -> None:
    left, right = st.columns([8, 1], vertical_alignment="bottom")
    with left:
        st.caption("RISET TERAPAN  /  DEEP LEARNING")
        st.title(title)
        st.caption(description)
    with right:
        st.caption(f"0{page_number} / 04")


def english_class(label: str) -> str:
    return label if label in EN_TO_ID else ID_TO_EN[label]


def indonesian_class(label: str) -> str:
    return EN_TO_ID[english_class(label)]


def class_group(label: str) -> str:
    return GROUPS[english_class(label)]


def example_path(label: str) -> Path | None:
    filename = english_class(label).replace(" ", "_")
    for suffix in (".jpg", ".jpeg", ".png", ".webp"):
        candidate = EXAMPLES_DIR / f"{filename}{suffix}"
        if candidate.is_file():
            return candidate
    return None


def example_image(label: str) -> Image.Image:
    path = example_path(label)
    if path:
        with Image.open(path) as image:
            return image.convert("RGB")
    return Image.new("RGB", (480, 300), "#e8eeea")


def format_decimal(value: float, digits: int = 2) -> str:
    formatted = f"{value:,.{digits}f}"
    return formatted.replace(",", "\0").replace(".", ",").replace("\0", ".")


def format_percent(value: float) -> str:
    return f"{format_decimal(value * 100)}%"


def placeholder_notice() -> None:
    if MODE_TAMPILAN:
        missing = [name for name, path in MODEL_PATHS.items() if not path.is_file()]
        st.info(
            "Mode tampilan — sebagian berkas model belum tersedia "
            f"({', '.join(missing)}). Model tersebut tidak dapat menjalankan "
            "prediksi dan Grad-CAM.",
            icon=":material/info:",
        )
