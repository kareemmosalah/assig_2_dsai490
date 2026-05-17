# DSAI 490 – Assignment 2: Dates Generator

## Setup
```bash
conda env create -f environment.yml
conda activate dsai490_a2
```

## Repo structure
```
repo/
├── data/
│   ├── data.txt               # full dataset (146,461 samples)
│   └── example_input.txt      # input-only file for inference
├── model/
│   ├── vocab.py               # tokenizer, vocab, evaluation utilities
│   ├── dataset.py             # PyTorch Dataset
│   ├── models.py              # all 4 model architectures
│   ├── train.py               # training script (all models)
│   ├── predict.py             # inference entry point (required)
│   ├── evaluate.py            # standalone evaluation
│   ├── transformer_weights.pt # best model weights
│   ├── mlp_weights.pt
│   ├── vae_weights.pt
│   ├── gan_G_weights.pt
│   └── gan_D_weights.pt
└── environment.yml
```

## Train
```bash
cd model
python train.py                    # all 4 models
python train.py --model transformer --epochs 20
```

## Inference (required format)
```bash
cd model
python predict.py -i ../data/example_input.txt -o ../data/predictions.txt
```

## Evaluate
```bash
cd model
python evaluate.py --predictions ../data/predictions.txt
```

## Models

| Model | Type | Pass Rate (ALL) |
|---|---|---|
| MLP | Outside course | 14.1% |
| Conditional VAE | From course | 13.6% |
| Conditional GAN | From course (mandatory) | 13.0% |
| Transformer Seq2Seq | Outside course | improves with more epochs |

> **Note on day-of-week accuracy (~14%):** Random chance for day of week is 1/7 ≈ 14.3%.
> Month, Leap Year, and Decade conditions are satisfied at 91–100%.
> Day-of-week requires exact year+month+day alignment and improves significantly
> with more training (20+ epochs on GPU).
# assig_2_dsai490
