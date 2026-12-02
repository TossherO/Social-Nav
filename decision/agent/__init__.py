"""Long-horizon task planning and monitoring through navigation runtime adapters."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = Path(__file__).resolve().parent/'configs'


def floor_files(floor):
    import yaml

    filename = {'floor1': 'interactive_floor1.yaml', 'floor2': 'interactive.yaml'}[floor]
    path = ROOT/'navigation/commissioning'/filename
    return path, ROOT/yaml.safe_load(path.read_text())['catalog']
