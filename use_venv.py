"""Start files call ensure() first: when they are started with another Python (for example plain "python"
in a new terminal), they start again with the project's own Python in .venv, where all packages are."""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
VENV_PYTHON = os.path.join(HERE, ".venv", "Scripts" if os.name == "nt" else "bin",
                           "python.exe" if os.name == "nt" else "python")


def ensure(script: str):
    """script: __file__ of the start file. Returns only when this already is the project's Python."""
    if not os.path.exists(VENV_PYTHON) or os.environ.get("STEPWATCH_IN_VENV"):
        return
    if os.path.normcase(os.path.realpath(sys.prefix)) == os.path.normcase(os.path.realpath(os.path.join(HERE, ".venv"))):
        return
    env = {**os.environ, "STEPWATCH_IN_VENV": "1"}        # never more than one restart
    sys.exit(subprocess.call([VENV_PYTHON, os.path.abspath(script), *sys.argv[1:]], env=env))
