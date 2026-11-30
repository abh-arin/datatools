from pathlib import Path


def show(n):
    file = Path(__file__).parent / f"20240802553_Abhijith_Nair_{n}.py"

    if file.exists():
        print(file.read_text())
    else:
        print("Experiment not found")
