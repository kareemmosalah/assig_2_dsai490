"""
vocab.py  –  Shared vocabulary, tokenization, and evaluation utilities.
"""
import re
from datetime import date
from collections import Counter
import torch

# ── Condition vocabulary ──────────────────────────────────────────────────────
DAYS    = ['MON', 'TUE', 'WED', 'THU', 'FRI', 'SAT', 'SUN']
MONTHS  = ['JAN', 'FEB', 'MAR', 'APR', 'MAY', 'JUN',
           'JUL', 'AUG', 'SEP', 'OCT', 'NOV', 'DEC']
LEAPS   = ['False', 'True']
DECADES = [str(d) for d in range(180, 221)]

COND_VOCAB = DAYS + MONTHS + LEAPS + DECADES
COND2IDX   = {t: i for i, t in enumerate(COND_VOCAB)}
N_COND     = len(COND_VOCAB)   # 62

# ── Output vocabulary  (digit-level, fixed 10-char zero-padded output) ────────
OUT_VOCAB = ['<PAD>', '<SOS>', '<EOS>'] + list('0123456789-')
OUT2IDX   = {c: i for i, c in enumerate(OUT_VOCAB)}
IDX2OUT   = {i: c for c, i in OUT2IDX.items()}
N_OUT     = len(OUT_VOCAB)     # 14
PAD_IDX, SOS_IDX, EOS_IDX = 0, 1, 2
DATE_LEN  = 10                 # "dd-mm-yyyy" always 10 chars after normalisation
SEQ_LEN   = DATE_LEN + 2      # + SOS + EOS = 12


def normalize_date(ds: str) -> str:
    """'1-1-1800' → '01-01-1800'  (always 10 chars)"""
    p = ds.split('-')
    return f'{int(p[0]):02d}-{int(p[1]):02d}-{p[2]}'


def parse_line(line: str) -> tuple[list[str], str | None]:
    """Parse one data.txt line → (4 condition tokens, date_str | None)."""
    line = line.strip()
    tokens   = re.findall(r'\[([^\]]+)\]', line)
    date_str = line.split(']')[-1].strip() or None
    return tokens, date_str


def cond_to_vec(ct: list[str]) -> torch.Tensor:
    """4 condition tokens → LongTensor (4,)."""
    return torch.tensor([COND2IDX[t] for t in ct], dtype=torch.long)


def date_to_seq(ds: str) -> torch.Tensor:
    """'3-12-1962' → LongTensor [SOS, '0','3','-','1','2','-','1','9','6','2', EOS]."""
    nd  = normalize_date(ds)
    ids = [SOS_IDX] + [OUT2IDX[c] for c in nd] + [EOS_IDX]
    return torch.tensor(ids, dtype=torch.long)   # length = SEQ_LEN


def seq_to_date(ids) -> str:
    chars = []
    for idx in ids:
        if isinstance(idx, torch.Tensor): idx = idx.item()
        if idx in (SOS_IDX, PAD_IDX): continue
        if idx == EOS_IDX:             break
        chars.append(IDX2OUT.get(idx, '?'))
    return ''.join(chars)


# ── Condition checking ────────────────────────────────────────────────────────
def is_leap(year: int) -> bool:
    return (year % 4 == 0 and year % 100 != 0) or (year % 400 == 0)


def check_conditions(date_str: str, ct: list[str]) -> dict[str, bool]:
    try:
        p = date_str.split('-')
        d, m, y = int(p[0]), int(p[1]), int(p[2])
        dt = date(y, m, d)
    except Exception:
        return dict(day=False, month=False, leap=False, decade=False, valid=False)
    return dict(
        day    = DAYS[dt.weekday()]   == ct[0],
        month  = MONTHS[dt.month - 1] == ct[1],
        leap   = str(is_leap(y))      == ct[2],
        decade = str(y // 10)         == ct[3],
        valid  = True,
    )


def evaluate_predictions(preds: list[str], cond_list: list[list[str]]) -> dict[str, float]:
    """Return per-condition pass rates + overall 'all' pass rate."""
    counts = Counter()
    total  = len(preds)
    for pred, ct in zip(preds, cond_list):
        for k, v in check_conditions(pred, ct).items():
            counts[k] += int(v)
    counts['all'] = sum(
        1 for p, c in zip(preds, cond_list) if all(check_conditions(p, c).values())
    )
    return {k: counts[k] / total for k in ['day', 'month', 'leap', 'decade', 'all', 'valid']}
