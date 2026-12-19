# Quickstart

```bash
git clone https://github.com/tipiorgup/Pigeon_project && cd Pigeon_project
python3 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt

python examples/synthetic_demo.py          # no data needed
python -m pytest -q -m "not data"

export PIGEON_DATA="/path/to/unpacked-packages"
python src/run_afm.py --check
python src/run_afm.py --fields brass --fast
```

The synthetic demo builds artificial arrays in memory. Look for an ROI where the EDS criterion is met but the joint
replay is `UNTESTED` (no AFM coverage), and one whose relief decision changes between two height scenarios.

Next: {doc}`installation` for requirements and data, {doc}`running` for every command.
