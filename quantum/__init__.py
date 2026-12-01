from pathlib import Path

def show(n):
    file = Path(__file__).parent / f'EXP{n}.py'
    if file.exists():
        print(file.read_text())
    else:
        print('Experiment not found')


from .algorithms import ALGORITHMS

def algorithm(n):
    print(ALGORITHMS.get(n, "Experiment not found"))
