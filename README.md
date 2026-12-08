# Piano LLM: from tags to sheet music

A personal project: a piano piece generator (MIDI) driven by a closed list of tags such as genre, period, form, difficulty, speed or dynamics.

```bash
./venv/bin/python scripts/generate_aria.py --preset "Valse romantique" --n 3 --wav -o outputs/cli
```

This repository contains **code only**: no data, no tokens, no trained weights, no generated MIDI. See [Licences and data](#licences-and-data).

The code, comments and command-line output are in French; preset names (`"Valse romantique"`) and generation modes (`juge`, `amorce`, `libre`) are kept as they appear in the code.

## Overview

The project followed two successive routes.

1. **Qwen3.5-0.8B, trained by us.**
   - We added 2,982 MIDI tokens to it (the `AbsTokenizer` from [Aria](https://github.com/EleutherAI/aria-utils), about 3 tokens per note).
   - It was pre-trained on 1 billion tokens of [Aria-MIDI](https://huggingface.co/datasets/loubb/aria-midi), then fine-tuned on about 3,000 MuseScore scores and on tags.
   - It writes valid, regular, polyphonic pieces, but by ear the music stays choppy and has no structure: rated 1 to 3 out of 5. One billion tokens is not enough to learn the shape of a piece.
2. **[aria-medium-base](https://huggingface.co/loubb/aria-medium-base) (Apache-2.0), fine-tuned.**
   - The model is reimplemented (`scripts/aria_model.py`: same weights, identical logits), then fine-tuned on 150 M tokens (Aria-MIDI and MuseScore) with the tags.
   - Notes twice as long, almost no loops, 79 tokens/s at generation time: rated 4 out of 5 on average by ear (first 3 rated pieces).

Aria nevertheless **ignores** its header tags. On the same music, its loss is identical with the true tags and with the tags of another piece, even after two corrective attempts. Style is therefore controlled another way:

- **The opening carries the style.** The model writes several openings itself, in 5-second steps, and at each step a **judge** keeps the candidate that best matches the requested tags. The judge combines:
  - technical measurements on the MIDI: speed, dynamics, style, polyphony, register;
  - a logistic regression on Aria's hidden states for genre, period, form and difficulty. Its balanced accuracy is 0.62 to 0.65, against 0.17 to 0.33 for chance;
  - a "typical" likelihood, neither too low (chaos) nor too high (loops), plus penalties for repetition and overly short notes.
- **A continuation without loops.** The rest is generated in 10-second chunks; a chunk that repeats the previous 30 seconds is regenerated.

A detailed report with losses, comparisons and incidents is in `outputs/bilan_projet.html` (in French). It is not versioned.

## Available tags

| Tag | Values |
|---|---|
| `--genre` | classical, pop, jazz, ragtime, film |
| `--period` | baroque, classical, romantic, modern |
| `--form` | sonata, etude, waltz, fugue, canon, mazurka |
| `--difficulty` | beginner, intermediate, advanced |
| `--speed` | very_calm, calm, moderate, lively, very_lively |
| `--dynamics` | soft, medium, loud |
| `--style` | score, performance |
| `--polyphony`, `--register` | thin / medium / thick, low / mid / high |

The list is deliberately short. It keeps only the values that the judge recognises well and that are frequent enough in the data, and duplicates were merged.

`--list` prints these values and the presets.

## Installation

You need Python 3.12 and an NVIDIA GPU with about 2 GB of VRAM to generate, and 8 to 10 GB to train. The project was developed on an RTX 5060 Ti 16 GB (Blackwell, sm_120), which requires torch built for CUDA 13.0.

```bash
python3.12 -m venv ~/venvs/music_llm
```

```bash
~/venvs/music_llm/bin/pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu130
```

```bash
ln -s ~/venvs/music_llm venv
```

`requirements-lock.txt` pins all 106 packages of the original environment.

## Usage

**Command-line generation**: each piece produces a `.mid`, a `.json` (tags, seed, chosen opening, measurements) and, with `--wav`, a `.wav` rendered with a simple synthesiser.

```bash
./venv/bin/python scripts/generate_aria.py --genre film --speed calm --dynamics soft --n 2 -o outputs/cli
```

`--mode` chooses how style is controlled:
- `juge` (default): the opening is generated, then judged;
- `amorce`: the opening comes from a real piece in the dataset, for personal use only;
- `libre`: no control.

**Test interface** (Gradio, http://127.0.0.1:7860): tags from drop-down lists, listening, piano roll, a requested / obtained table and subjective ratings.

```bash
./venv/bin/python scripts/app.py
```

## Reproducing the model

The data is not provided. Download Aria-MIDI (the "pruned" version) into `data/aria-midi/raw/`, and use your own score MIDI files in place of MuseScore. Long jobs resume after an interruption; on a shared machine, run them as services (`systemd-run --user`).

| Step | Script |
|---|---|
| Train / validation / test split (by work or by title) | `make_splits.py` |
| Parallel tokenisation into memmaps | `tokenize_dataset.py --source aria`, then `--source musescore` |
| Fact sheets (key, tempo, density…) and tags | `extract_facts.py`, `build_tags.py` (*) |
| Tag tokens added to aria-medium-base | `add_tag_tokens_aria.py` |
| Aria fine-tuning: 150 M tokens, ~6.6 h on an RTX 5060 Ti | `run_aria_tags.sh` |
| Judge: Aria hidden states on ~25,000 openings, then classifiers | `judge.py extract`, `judge.py train` |
| Check whether the model reads its header | `tag_loss_test.py` |

(*) The genres, periods and forms of the MuseScore scores were annotated from their titles; these annotations are not provided.

`train_aria.py --max-time-run 20` skips corrupted files containing giant silences: five files in our corpus made the model generate endless silence.

**Qwen route (historical)**: `build_midi_vocab.py`, `data_mix.py`, `train.py`, `run_trial.sh`, `run_pretrain.sh`, `run_finetune.sh`, `run_tags.sh`, `eval_tags.py`, `compare_baseline.py`, `compare_finetune.py`.

## Licences and data

- **Code in this repository**: MIT licence (`LICENSE`).
- **aria-medium-base** and **aria-utils**: Apache-2.0 (EleutherAI / loubb).
- **Aria-MIDI**: CC-BY-NC-SA 4.0, non-commercial use. Our fine-tuned weights and our judge were trained on this data and on MuseScore scores: they are **not published**, and generated MIDI is not redistributed.
- **MuseScore scores**: downloaded for personal use; they are not redistributed.

## Layout

```
scripts/          all the code; each script describes its purpose and usage at the top of the file
requirements*.txt dependencies
data/, models/, runs/, outputs/   data, weights, training runs, results (not versioned)
```
