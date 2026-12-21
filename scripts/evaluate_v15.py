"""Explicitly run the official ten worlds. Refuse to replace an existing report."""
from pathlib import Path
import argparse


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=Path('results/policy.json'))
    path = parser.parse_args().out
    if path.exists():
        raise FileExistsError(f'{path} exists. Choose a new --out path.')
    from submission import agent
    from survive_day.eval import evaluate, write_report
    path.parent.mkdir(parents=True, exist_ok=True)
    report = evaluate(agent)
    write_report(report, path)
    print(path, report['median_survival_steps'], report['completed_day_count'])


if __name__ == '__main__':
    main()
