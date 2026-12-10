import numpy as np
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.Data.Utils.samplers import causal_image_sampler
from src.Data.Utils.render_image import render_image, show_image

cache_dir  = PROJECT_ROOT / "caches" / "data_cache"
cache_dir.mkdir(parents=True, exist_ok=True)

def generate_dataset(N,img_size):
    rng = np.random.default_rng()
    d = causal_image_sampler(N, img_size, rng, fixed=None)
    noise = rng.uniform(-1, 1, size=(N, img_size, img_size))

    images = render_image(
        S=d["shape"],
        B=d["background"],
        L=d["illumination"],
        E=d["exposure"],
        noise=noise,
    )

    np.savez_compressed(
        cache_dir / f"image_dataset.npz",
        images=images,
        shape=d["shape"],
        background=d["background"],
        illumination=d["illumination"],
        exposure=d["exposure"],
        noise=noise,
    )


generate_dataset(10000,256)

with np.load(PROJECT_ROOT / "caches" / "data_cache" / "image_dataset.npz") as data:
    images = data["images"]
    labels = data["shape"]