"""Start the live step tracker.  python run.py --help"""
if __name__ == "__main__":       # started with another Python: use the project's own (.venv)
    import use_venv
    use_venv.ensure(__file__)
from stepwatch.app import main

if __name__ == "__main__":
    main()
