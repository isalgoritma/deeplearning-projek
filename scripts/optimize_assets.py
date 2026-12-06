from pathlib import Path

from PIL import Image


ASSETS_DIR = Path(__file__).resolve().parents[1] / "assets"
MAX_WIDTH = 1800


def optimize_pngs() -> None:
    for path in sorted(ASSETS_DIR.glob("*.png")):
        with Image.open(path) as source:
            if source.width <= MAX_WIDTH:
                continue
            source.load()
            height = round(source.height * MAX_WIDTH / source.width)
            mode = "RGBA" if "A" in source.getbands() else "RGB"
            resized = source.convert(mode).resize(
                (MAX_WIDTH, height),
                Image.Resampling.LANCZOS,
            )

        temporary_path = path.with_name(f"{path.stem}.optimized.png")
        resized.save(temporary_path, format="PNG", optimize=True)
        temporary_path.replace(path)
        print(f"{path.name}: resized to {MAX_WIDTH}x{height}")


if __name__ == "__main__":
    optimize_pngs()
