import numpy as np
import matplotlib.pyplot as plt

def render_image(S,B,L,E,noise):
    img_size = noise.shape[1]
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


def show_image(image):
    plt.imshow(image, cmap="gray", vmin=0, vmax=1)
    plt.axis("off")
    plt.show()