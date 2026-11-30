from pathlib import Path

def show(n):
    file = Path(__file__).parent / f"exp{n}.py"

    if file.exists():
        print(file.read_text())
    else:
        print("Experiment not found")
