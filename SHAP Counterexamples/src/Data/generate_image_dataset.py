import numpy as np
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.Data.Utils.samplers import causal_image_sampler
from src.Data.Utils.render_image import render_image

cache_dir  = PROJECT_ROOT / "caches" / "data_cache"
cache_dir.mkdir(parents=True, exist_ok=True)

def generate_dataset(N_train,N_test,img_size):
    rng_train = np.random.default_rng(0)
    d_train = causal_image_sampler(N_train, img_size, rng_train, fixed=None)
    noise_train = rng_train.uniform(-1, 1, size=(N_train, img_size, img_size))

    images_train = render_image(
        S=d_train["shape"],
        B=d_train["background"],
        L=d_train["illumination"],
        E=d_train["exposure"],
        noise=noise_train,
    )

    np.savez_compressed(
        cache_dir / f"image_train_dataset.npz",
        images=images_train,
        shape=d_train["shape"],
        background=d_train["background"],
        illumination=d_train["illumination"],
        exposure=d_train["exposure"],
        noise=noise_train,
    )

    rng_test = np.random.default_rng(42)
    d_test = causal_image_sampler(N_test, img_size, rng_test, fixed=None)
    noise_test = rng_test.uniform(-1, 1, size=(N_test, img_size, img_size))

    images_test = render_image(
        S=d_test["shape"],
        B=d_test["background"],
        L=d_test["illumination"],
        E=d_test["exposure"],
        noise=noise_test,
    )

    np.savez_compressed(
        cache_dir / f"image_test_dataset.npz",
        images=images_test,
        shape=d_test["shape"],
        background=d_test["background"],
        illumination=d_test["illumination"],
        exposure=d_test["exposure"],
        noise=noise_test,
    )

generate_dataset(8000,2000,256) #80-20 Train Test split for N=10'000