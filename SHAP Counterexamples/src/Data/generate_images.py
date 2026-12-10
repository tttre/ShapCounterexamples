import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


### Causal Image Sampler
def causal_image_sampler(N, img_size, rng, fixed=None):
    #Intervention Assignment Function
    fixed = {} if fixed is None else fixed
    def assign(name, natural_values):
        if name in fixed:
            return np.full(N, fixed[name])
        return natural_values

    # Background binary B
    B = assign("background",rng.binomial(n=1, p=0.5, size=N))

    # Shape mask
    S = assign("shape",rng.choice([0,1], size=N))

    # Illumination
    L = assign("illumination",rng.choice([0.7,1.0,1.3], size = N))

    # Exposure
    E = assign("exposure",1 - 0.5*(L-1))

    return {"shape": S, "background": B, "illumination": L, "exposure": E}

def render_image(S,B,L,E,noise):
    # Circle and Square 0-1 Mask
    def circle_mask(size):
        x = np.arange(size) - (size-1) / 2
        y = np.arange(size) - (size-1) / 2
        X, Y = np.meshgrid(x, y)
        return (X**2 + Y**2 <= (size / 4)**2).astype(float)

    def square_mask(size):
        x = np.arange(size) - (size-1)/2
        y = np.arange(size) - (size-1)/2
        X,Y = np.meshgrid(x,y)
        return ((np.abs(X) <= size/4) & (np.abs(Y) <= size/4)).astype(float) # & means element-wise AND

    # Background Render without shape or illumination/exposure
    H = 0.35 + 0.08 * B[:, None, None] * noise

    # Choose shape mask
    mCircle = circle_mask(img_size)
    mSquare = square_mask(img_size)
    masks = np.stack([mCircle, mSquare])
    sMask = masks[S]

    # non-illumination/exposure shape render over background
    R = 0.75 * sMask + (1-sMask) * H

    # Rendered Image
    img = np.clip(R * L[:, None, None] * E[:, None, None],a_min = 0, a_max=1)
    return img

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



