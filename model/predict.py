"""
predict.py  –  DSAI 490 Assignment 2: Dates Generator
Usage:
    python predict.py -i path/to/input_file -o path/to/output_file

The best model (Transformer) is used by default.
"""

import argparse
import re
import torch
import torch.nn as nn
from pathlib import Path

# ── Vocabulary ────────────────────────────────────────────────────────────────
DAYS    = ['MON', 'TUE', 'WED', 'THU', 'FRI', 'SAT', 'SUN']
MONTHS  = ['JAN', 'FEB', 'MAR', 'APR', 'MAY', 'JUN',
           'JUL', 'AUG', 'SEP', 'OCT', 'NOV', 'DEC']
LEAPS   = ['False', 'True']
DECADES = [str(d) for d in range(180, 221)]

COND_VOCAB = DAYS + MONTHS + LEAPS + DECADES
COND2IDX   = {t: i for i, t in enumerate(COND_VOCAB)}
N_COND     = len(COND_VOCAB)   # 62

OUT_VOCAB  = ['<PAD>', '<SOS>', '<EOS>'] + list('0123456789-')
OUT2IDX    = {c: i for i, c in enumerate(OUT_VOCAB)}
IDX2OUT    = {i: c for c, i in OUT2IDX.items()}
N_OUT      = len(OUT_VOCAB)    # 14
PAD_IDX, SOS_IDX, EOS_IDX = 0, 1, 2
DATE_LEN   = 10   # "dd-mm-yyyy"


# ── Transformer model definition ─────────────────────────────────────────────
DM = 32   # must match training (tiny transformer)

class TransformerDateGen(nn.Module):
    def __init__(self):
        super().__init__()
        self.ce = nn.Embedding(N_COND, 16)
        self.cp = nn.Linear(16, DM)
        self.oe = nn.Embedding(N_OUT, 16)
        self.op = nn.Linear(16, DM)
        enc_layer = nn.TransformerEncoderLayer(DM, 2, 64, dropout=0.0, batch_first=True)
        dec_layer = nn.TransformerDecoderLayer(DM, 2, 64, dropout=0.0, batch_first=True)
        self.enc = nn.TransformerEncoder(enc_layer, 1)
        self.dec = nn.TransformerDecoder(dec_layer, 1)
        self.fc  = nn.Linear(DM, N_OUT)

    def _positional_encoding(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        pos = torch.arange(T, device=x.device).float().unsqueeze(1)
        i   = torch.arange(0, D, 2, device=x.device).float()
        pe  = torch.zeros(T, D, device=x.device)
        pe[:, 0::2] = torch.sin(pos / 10000 ** (i / D))
        pe[:, 1::2] = torch.cos(pos / 10000 ** (i / D))
        return x + pe.unsqueeze(0)

    def forward(self, cond: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
        src = self._positional_encoding(self.cp(self.ce(cond)))
        mem = self.enc(src)
        T   = tgt.size(1)
        mask = nn.Transformer.generate_square_subsequent_mask(T, device=tgt.device)
        t   = self._positional_encoding(self.op(self.oe(tgt)))
        d   = self.dec(t, mem, tgt_mask=mask)
        return self.fc(d)

    @torch.no_grad()
    def generate_batch(self, conds: torch.Tensor) -> list[str]:
        """Greedy batch decode. conds: (B, 4) → list of date strings."""
        self.eval()
        B = conds.size(0)
        tokens = torch.full((B, 1), SOS_IDX, dtype=torch.long, device=conds.device)
        done   = torch.zeros(B, dtype=torch.bool)
        results: list[list[int]] = [[] for _ in range(B)]

        for _ in range(DATE_LEN + 1):
            logits = self.forward(conds, tokens)      # (B, T, N_OUT)
            nxt    = logits[:, -1].argmax(-1)         # (B,)
            for i in range(B):
                if not done[i]:
                    if nxt[i].item() == EOS_IDX:
                        done[i] = True
                    else:
                        results[i].append(nxt[i].item())
            if done.all():
                break
            tokens = torch.cat([tokens, nxt.unsqueeze(1)], dim=1)

        dates = []
        for r in results:
            chars = [IDX2OUT[x] for x in r
                     if IDX2OUT.get(x, '') not in ('<PAD>', '<SOS>', '<EOS>')]
            dates.append(''.join(chars))
        return dates


# ── Helpers ───────────────────────────────────────────────────────────────────
def parse_condition_line(line: str) -> list[str]:
    """Extract the 4 condition tokens from a line."""
    return re.findall(r'\[([^\]]+)\]', line.strip())


def load_model(weights_path: Path, device: torch.device) -> TransformerDateGen:
    model = TransformerDateGen().to(device)
    model.load_state_dict(torch.load(weights_path, map_location=device, weights_only=True))
    model.eval()
    return model


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description='Dates Generator – Inference')
    parser.add_argument('-i', '--input',  required=True,  help='Path to input conditions file')
    parser.add_argument('-o', '--output', required=True,  help='Path to write predictions')
    parser.add_argument('--weights', default=None,
                        help='Path to model weights (default: transformer_weights.pt next to this script)')
    parser.add_argument('--batch-size', type=int, default=512)
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')

    # Locate weights
    weights_path = Path(args.weights) if args.weights else Path(__file__).parent / 'transformer_weights.pt'
    if not weights_path.exists():
        raise FileNotFoundError(f'Weights not found at: {weights_path}')

    model = load_model(weights_path, device)
    print(f'Model loaded from {weights_path}')

    # Read input
    input_lines = Path(args.input).read_text().strip().split('\n')
    cond_vecs = []
    for line in input_lines:
        toks = parse_condition_line(line)
        cond_vecs.append(torch.tensor([COND2IDX[t] for t in toks], dtype=torch.long))

    cond_tensor = torch.stack(cond_vecs).to(device)   # (N, 4)

    # Batch inference
    all_preds: list[str] = []
    BS = args.batch_size
    for start in range(0, len(cond_tensor), BS):
        batch = cond_tensor[start:start + BS]
        all_preds.extend(model.generate_batch(batch))

    # Write output  (format: same as data.txt – conditions + date)
    out_lines = [f'{line.strip()} {pred}' for line, pred in zip(input_lines, all_preds)]
    Path(args.output).write_text('\n'.join(out_lines))
    print(f'Wrote {len(out_lines)} predictions → {args.output}')


if __name__ == '__main__':
    main()
