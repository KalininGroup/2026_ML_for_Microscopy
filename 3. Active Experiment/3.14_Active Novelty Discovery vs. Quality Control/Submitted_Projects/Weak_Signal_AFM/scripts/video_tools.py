"""What every scene of the video shares: the page, the recorded voice, and writing H.264."""
from pathlib import Path

import numpy as np

FPS, RATE = 30, 44100
INK, MUTED, GRID, PAPER = "#122C43", "#53697a", "#d5dee2", "#ffffff"


def place(x, y, w, h):
    """A box in pixels from the top left corner, as matplotlib wants it."""
    return [x / 1920, 1 - (y + h) / 1080, w / 1920, h / 1080]


def new_page(background=PAPER):
    """An empty 1920 x 1080 figure, and axes over all of it that count pixels from the top left corner."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 27, "text.color": INK, "axes.labelcolor": INK,
                         "xtick.color": INK, "ytick.color": INK, "axes.edgecolor": MUTED})
    fig = plt.figure(figsize=(19.2, 10.8), dpi=100, facecolor=background)
    page = fig.add_axes([0, 0, 1, 1], xlim=(0, 1920), ylim=(1080, 0)); page.axis("off")
    return fig, page


def pixels(fig):
    """The figure as an RGB array; closes the figure."""
    import matplotlib.pyplot as plt

    fig.canvas.draw()
    out = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)
    return out


def voice(path, start, length):
    """`length` seconds of a recording from second `start`, each piece at its own time.

    The preview stores nothing at all during the pauses, so joining its pieces would move the voice too early.
    """
    import av

    sound = np.zeros(int(length * RATE), dtype=np.float32)
    with av.open(str(path)) as source:
        for frame in source.decode(audio=0):
            at = round((float(frame.pts * frame.time_base) - start) * RATE)
            for part in av.AudioResampler(format="fltp", layout="mono", rate=RATE).resample(frame):
                samples = part.to_ndarray()[0]
                first, last = max(at, 0), min(at + len(samples), len(sound))
                if first < last:
                    sound[first:last] = samples[first - at:last - at]
                at += len(samples)
    return sound


def write_film(path, frames, sound=None):
    """Write RGB frames as H.264, with `sound` (one channel of samples) if given."""
    import av

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), "w") as out:
        video = out.add_stream("libx264", rate=FPS, options={"crf": "16", "preset": "medium"})
        video.width, video.height, video.pix_fmt = 1920, 1080, "yuv420p"
        track = out.add_stream("aac", rate=RATE) if sound is not None else None
        for frame in frames:
            out.mux(video.encode(av.VideoFrame.from_ndarray(frame, format="rgb24")))
        out.mux(video.encode())
        if sound is not None:
            for i in range(0, len(sound), 1024):
                part = av.AudioFrame.from_ndarray(sound[None, i:i + 1024], format="fltp", layout="mono")
                part.sample_rate, part.pts = RATE, i
                out.mux(track.encode(part))
            out.mux(track.encode())
