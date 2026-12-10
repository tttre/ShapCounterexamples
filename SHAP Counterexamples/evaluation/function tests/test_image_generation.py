import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.Data.Utils.samplers import causal_image_sampler
from src.Data.Utils.render_image import render_image

N = 5
img_size = 256
rng = np.random.default_rng(1)

d = causal_image_sampler(N, img_size, rng, fixed=None)
noise = rng.uniform(-1, 1, size=(N, img_size, img_size))

images = render_image(
    S=d["shape"],
    B=d["background"],
    L=d["illumination"],
    E=d["exposure"],
    noise=noise,
)

fig, axes = plt.subplots(1, N, figsize=(10, 3), squeeze=False)

for i in range(N):
    axes[0, i].imshow(images[i], cmap="gray", vmin=0, vmax=1)
    axes[0, i].axis("off")

plt.tight_layout()
plt.show()
