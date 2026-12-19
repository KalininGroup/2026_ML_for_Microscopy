from pathlib import Path
for variant in 'ABCDE':
    folder=Path('candidates/height',variant)
    folder.mkdir(exist_ok=True)
    (folder/'eucentric_height.py').write_text(Path('experiments/scripts/height.template').read_text().replace("MODE = 'E'","MODE = "+repr(variant)))
