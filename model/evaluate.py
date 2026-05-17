"""
evaluate.py  –  Evaluate all trained models on the validation split.

Usage:
    python evaluate.py
    python evaluate.py --predictions path/to/predictions.txt
"""

import argparse
import re
from pathlib import Path
from datetime import date
from collections import Counter

import torch
from vocab import check_conditions, evaluate_predictions, parse_line, COND_VOCAB


def eval_predictions_file(pred_file: Path):
    """Evaluate a predictions file against conditions it contains."""
    preds, conds = [], []
    with open(pred_file) as f:
        for line in f:
            toks = re.findall(r'\[([^\]]+)\]', line.strip())
            date_str = line.strip().split(']')[-1].strip()
            preds.append(date_str)
            conds.append(toks)
    sc = evaluate_predictions(preds, conds)
    print(f'\nEvaluation of {pred_file.name}:')
    print(f'  Day    : {sc["day"]:.1%}')
    print(f'  Month  : {sc["month"]:.1%}')
    print(f'  Leap   : {sc["leap"]:.1%}')
    print(f'  Decade : {sc["decade"]:.1%}')
    print(f'  ALL    : {sc["all"]:.1%}')
    print(f'  Valid  : {sc["valid"]:.1%}')

    # Show failure examples
    failures = []
    with open(pred_file) as f:
        for line in f:
            toks = re.findall(r'\[([^\]]+)\]', line.strip())
            ds   = line.strip().split(']')[-1].strip()
            r    = check_conditions(ds, toks)
            if not r.get('all', False):
                failures.append((toks, ds, r))
    print(f'\nFailure examples (first 8):')
    for toks, ds, r in failures[:8]:
        failed = [k for k, v in r.items() if not v and k != 'valid']
        print(f'  cond={toks}  pred={ds!r}  failed={failed}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--predictions', default=None, help='Path to a predictions file')
    args = parser.parse_args()

    if args.predictions:
        eval_predictions_file(Path(args.predictions))
    else:
        # Default: evaluate the test predictions file if it exists
        default = Path(__file__).parent.parent / 'data' / 'predictions_test.txt'
        if default.exists():
            eval_predictions_file(default)
        else:
            print('No predictions file found. Run predict.py first.')
