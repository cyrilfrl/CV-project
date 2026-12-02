from pathlib import Path

import cv2
import numpy as np


def _get_parent_dir() -> Path:
    curr_path = Path(__file__).resolve()
    for directory in curr_path.parents:
        if (directory / "pyproject.toml").is_file():
            return directory
    raise FileNotFoundError(
        "Could not find the parent directory containing pyproject.toml"
    )


def resize_frames(frames, size=(960, 540)):
    return [cv2.resize(frame, size) for frame in frames]


def phase_correlation_map(a, b, window=True, eps=1e-9):
    """Normalised cross-power spectrum -> inverse FFT. a, b: float32 grayscale, same shape."""
    if window:
        hann = cv2.createHanningWindow(a.shape[::-1], cv2.CV_32F)
        a, b = a * hann, b * hann
    Fa, Fb = np.fft.fft2(a), np.fft.fft2(b)
    R = Fb * np.conj(Fa)
    R /= np.maximum(np.abs(R), eps)  # keep the phase only
    corr = np.real(np.fft.ifft2(R))
    return np.fft.fftshift(corr)  # zero shift at the centre of the map


resize_gray_u8 = lambda im, scale: cv2.resize(
    cv2.cvtColor(im, cv2.COLOR_BGR2GRAY),
    None,
    fx=1 / scale,
    fy=1 / scale,
    interpolation=cv2.INTER_AREA,  # low pass filter
).astype(np.uint8)

resize_gray_f32 = lambda im, scale: cv2.resize(
    cv2.cvtColor(im, cv2.COLOR_BGR2GRAY),
    None,
    fx=1 / scale,
    fy=1 / scale,
    interpolation=cv2.INTER_AREA,
).astype(np.float32)


def phase_correlation_plot(frames, warp):
    scale = 4
    small = lambda im: cv2.resize(
        cv2.cvtColor(im, cv2.COLOR_BGR2GRAY),
        None,
        fx=1 / scale,
        fy=1 / scale,
        interpolation=cv2.INTER_AREA,
    ).astype(np.float32)
    a, b = small(warp(frames[0])), small(warp(frames[15]))
    corr = phase_correlation_map(a, b)

    # peak position relative to the centre = shift (sign convention: content of b vs a)
    py, px = np.unravel_index(np.argmax(corr), corr.shape)
    sx, sy = px - corr.shape[1] // 2, py - corr.shape[0] // 2
    print("my peak:", (sx, sy), "peak height:", corr.max())

    hann = cv2.createHanningWindow(a.shape[::-1], cv2.CV_32F)
    print("OpenCV :", cv2.phaseCorrelate(a, b, hann))

    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

    fig = plt.figure()
    # ax = fig.add_subplot(2, 2, 1)
    # ax.imshow(a, cmap="gray")
    # ax.set_title("Image 1")
    # ax = fig.add_subplot(2, 2, 2)
    # ax.imshow(b, cmap="gray")
    # ax.set_title("Image 2")
    ax = fig.add_subplot(1, 1, 1, projection="3d")
    Y, X = np.mgrid[0 : corr.shape[0], 0 : corr.shape[1]]
    X = X - corr.shape[1] // 2
    Y = Y - corr.shape[0] // 2
    ax.plot_surface(X, Y, corr, cmap="viridis", linewidth=0)
    # ax.set_title("Phase correlation map")
    ax.set_xlabel("Δx")
    ax.set_ylabel("Δy")
    plt.tight_layout()
    plt.savefig("phase_corr.pdf")
