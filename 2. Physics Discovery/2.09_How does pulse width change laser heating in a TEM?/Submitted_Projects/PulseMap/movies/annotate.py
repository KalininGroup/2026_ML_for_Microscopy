"""Rebuild the annotated HRTEM comparison from Liu et al.'s publisher MP4s."""

import argparse
import csv
import hashlib
import io
import math
from pathlib import Path
import shutil
import subprocess
import tempfile
from urllib.request import urlopen

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
MAP = HERE.parent / 'data' / 'movie-frame-pulse-map.csv'
MOVIES = {
    'S1': {
        'name': 'nn1c00571_si_002.mp4', 'id': 27830016,
        'md5': 'd82dc8f4854f390edce7713f80a5aaee', 'title': 'Graphene',
        'before': (398, 136), 'after': (386, 166),
    },
    'S2': {
        'name': 'nn1c00571_si_003.mp4', 'id': 27830019,
        'md5': '58ba63a944fb57bfe1842699cc698737', 'title': 'MoSe₂',
        'before': (299, 108), 'after': (300, 106),
    },
}
ROI_SIZE = 200              # native pixels per side, origin at image top left
SIZE = 375                  # display width of each square panel
INK = '#182F38'
MUTED = '#44616C'
TEAL = '#006F72'
AQUA = '#55F6D6'


def verify(path, expected):
    # Compare against the checksum Figshare publishes for this exact movie.
    with path.open('rb') as f:
        h = hashlib.md5()
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    if h.hexdigest() != expected:
        raise ValueError(f'Figshare checksum mismatch for {path.name}.')


def get_movie(folder, spec, download):
    path = folder / spec['name']
    if path.exists():
        verify(path, spec['md5'])
        return path
    if not download:
        raise FileNotFoundError(f'{path} is missing. Supply --download to retrieve the two Figshare MP4s.')
    folder.mkdir(parents=True, exist_ok=True)
    url = f'https://ndownloader.figshare.com/files/{spec["id"]}'
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        part = Path(temp) / path.name
        with urlopen(url, timeout=60) as source, part.open('wb') as dest:
            shutil.copyfileobj(source, dest)
        verify(part, spec['md5'])
        part.replace(path)
    return path


def select_frames(rows, movie_id, filename):
    mapped = {int(r['frame_index_0_based']): r for r in rows
              if r['movie_id'] == movie_id and r['publisher_filename'] == filename}
    target = sorted(i for i, r in mapped.items() if float(r['power_label_mW']) == 9.2)
    # ROI coordinates were chosen on these particular source frames.
    if target != list(range(76, 81)) or float(mapped[75]['power_label_mW']) != 8.9:
        raise ValueError(f'Frame map for {movie_id} differs from the annotated sequence.')
    return mapped[target[0] - 1], mapped[target[-1]]


def read_frame(path, row):
    i = int(row['frame_index_0_based'])
    cmd = ['ffmpeg', '-v', 'error', '-i', str(path), '-vf', f'select=eq(n\\,{i})',
           '-frames:v', '1', '-f', 'image2pipe', '-vcodec', 'png', 'pipe:1']
    data = subprocess.run(cmd, check=True, stdout=subprocess.PIPE).stdout
    return Image.open(io.BytesIO(data)).convert('RGB')


def graphene_spacings(frame):
    # Native scale bar spans x=16..183 at y=661. Average a 31-pixel-wide
    # strip across three visually selected dark bands with bilinear sampling.
    angle = math.radians(20.5)
    nx, ny = -math.sin(angle), math.cos(angle)
    strip = frame.convert('L').transform(
        (70, 31), Image.Transform.AFFINE,
        (nx, ny, 539 - 15 * ny, ny, -nx, 245 + 15 * nx),
        Image.Resampling.BILINEAR,
    )
    means = [sum(strip.getpixel((x, y)) for y in range(strip.height)) / strip.height
             for x in range(strip.width)]
    centers = [min(range(lo, hi), key=means.__getitem__) for lo, hi in [(2, 19), (23, 39), (45, 64)]]
    return [(b - a) * 5 / 168 for a, b in zip(centers, centers[1:])]


def font(size, bold=False):
    filename = 'DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf'
    try:
        return ImageFont.truetype(filename, size)
    except OSError:
        # Matplotlib bundles this font on platforms without system DejaVu Sans.
        from matplotlib import get_data_path
        return ImageFont.truetype(str(Path(get_data_path()) / 'fonts' / 'ttf' / filename), size)


def build_figure(args):
    with MAP.open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    figure = Image.new('RGB', (1257, 1264), 'white')
    draw = ImageDraw.Draw(figure)

    def label(x, y, message, size, color=INK, bold=False):
        draw.text((x, y), message, fill=color, font=font(size, bold))

    label(45, 24, 'TEM structure at the 9.2 mW step', 41, bold=True)
    label(46, 85, 'Amorphous tungsten selenide on two substrates  ·  10 ms pulses, 2 s apart', 23, MUTED)
    xs = [46, 441, 836]
    for number, (movie_id, spec) in enumerate(MOVIES.items()):
        path = get_movie(args.movie_dir, spec, args.download)
        prev, end = select_frames(rows, movie_id, spec['name'])
        before, after = read_frame(path, prev), read_frame(path, end)
        y = 152 + number * 512
        label(46, y, f'{movie_id}   {spec["title"]}', 29, TEAL, bold=True)
        indices = [r['frame_index_0_based'] for r in (prev, end)]
        for x, title in zip(xs, ['Full field at 9.2 mW', f'Prior step · frame {indices[0]} · 8.9 mW',
                                 f'Boxed region · frame {indices[1]} · 9.2 mW']):
            label(x, y + 46, title, 19)
        panels = [after.copy()]
        for frame, corner in [(before, spec['before']), (after, spec['after'])]:
            x0, y0 = corner
            panels.append(frame.crop((x0, y0, x0 + ROI_SIZE, y0 + ROI_SIZE)))
        x0, y0 = spec['after']
        rect = (x0, y0, x0 + ROI_SIZE - 1, y0 + ROI_SIZE - 1)
        ImageDraw.Draw(panels[0]).rectangle(rect, outline=AQUA, width=5)
        for x, panel in zip(xs, panels):
            figure.paste(panel.resize((SIZE, SIZE), Image.Resampling.LANCZOS), (x, y + 78))
        if movie_id == 'S1':
            a, b = graphene_spacings(after)
            line = f'Three dark bands cross the boxed region. Their center spacings are approximately {a:.2f} and {b:.2f} nm.'
        else:
            line = 'A compact dark feature lies among patches of fine periodic contrast. The MoSe₂ lattice also contributes to this image.'
        label(46, y + 466, line, 19)
    draw.line((46, 1170, 1211, 1170), fill='#B4C7CC', width=2)
    label(46, 1185, 'Frame 75 at 18.75 s and frame 80 at 20.00 s of playback. Both follow earlier staircase exposures.', 18, MUTED)
    label(46, 1217, 'Adapted from Liu et al., ACS Nano (2021), Movies S1 and S2  ·  CC BY-NC 4.0  ·  Crops and markings added', 17, MUTED)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.save(args.output)
    print(args.output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--movie-dir', type=Path, default=HERE / '.cache', help='directory for the two publisher MP4s')
    parser.add_argument('--download', action='store_true', help='retrieve missing publisher MP4s from ACS Figshare')
    parser.add_argument('--output', type=Path, default=HERE / '9p2mW-regions.png')
    build_figure(parser.parse_args())
