# Markov1-pre

**Markov1-pre** is a lightweight, statistical subword language model built to run directly on CPU using a single zero-dependency Python script (`app.py`). It supports a **512-token context window** and standard LLM decoding controls without requiring neural network libraries, GPU hardware, or external packages.

---

## Overview

| Property | Details |
| :--- | :--- |
| **Model Name** | `Markov1-pre` |
| **Inference Script** | `app.py` (Python 3.8+, standard library only) |
| **Checkpoint Format** | `model.json` |
| **Tokenizer** | Byte-Pair Encoding (BPE) subword tokenizer |
| **Context Window** | Configurable up to **512 subtokens** |
| **Dependencies** | None (`pip install` not required) |

---

## How It Works

When `app.py` loads a `model.json` file, it reconstructs its lookup indexes in memory and generates text token by token through four stages:

1. **Subword Tokenization**: Prompts and outputs are processed using a Byte-Pair Encoding vocabulary that preserves spaces and punctuation cleanly, allowing the model to combine common word roots and endings.
2. **Variable-Order Suffix Matching**: Instead of requiring an exact match across all 512 tokens, the engine searches for the longest matching phrase ending at the current position and blends probabilities down to shorter matches. This prevents dead ends on unfamiliar prompts.
3. **512-Token Topic Cache**: To keep longer passages coherent, the runner scans up to 512 preceding subtokens, giving higher weight to recent and distinctive content words along with closely associated terms.
4. **LLM-Style Decoding Pipeline**: Before picking the next subtoken, candidate probabilities are adjusted using **Repetition Penalty**, **Temperature**, **Top-K**, and **Top-P (nucleus)** filtering.

---

## Quick Start

Place `app.py` and your `model.json` file in the same folder, then run:

```bash
python app.py
```

Once the `>>>` prompt appears, type a starting phrase and press **Enter** to stream a continuation, or press **Enter** on a blank line to start from a random opening.

### Command-Line Flags

You can configure decoding behavior right from the terminal:

```bash
# Run interactively with custom sampling settings and instant (0 ms) output
python app.py --model model.json --temp 0.80 --top-k 20 --top-p 0.90 --rep-penalty 1.15 --delay 0

# Generate a single passage from a seed prompt and exit
python app.py --model model.json --seed "Along the river" --tokens 160 --once
```

| Flag | Default | Description |
| :--- | :--- | :--- |
| `-m`, `--model` | `model.json` | Path to the JSON model file |
| `--temp` | `0.85` | Sampling temperature (lower is more focused; higher is more varied) |
| `--top-k` | `20` | Limits sampling to the top K subtokens (`0` disables Top-K) |
| `--top-p` | `0.90` | Nucleus probability threshold |
| `--rep-penalty` | `1.15` | Penalizes subtokens that appeared in the last 36 tokens |
| `-n`, `--tokens` | `160` | Maximum number of subtokens to generate |
| `--window` | `512` | Active context window size (1 to 512 tokens) |
| `--max-suffix` | `4` | Maximum exact phrase match depth (2 to 16 tokens) |
| `--topic-cache` | `0.65` | Strength of the 512-token topic cache (`0` disables it) |
| `--delay` | `10` | Delay in milliseconds between streamed tokens (`0` for instant output) |
| `--subwords` | `off` | Prints `|` boundaries between subword tokens |
| `--seed` | `""` | Initial prompt text |
| `--once` | `off` | Generates one passage and exits instead of opening the interactive prompt |

---

## Interactive Prompt Commands

Inside the `>>>` prompt, you can adjust settings or inspect predictions on the fly using slash commands:

| Command | Description |
| :--- | :--- |
| `/temp <value>` | Set sampling temperature (e.g., `/temp 0.75`) |
| `/topk <int>` | Set Top-K cutoff (`0` disables Top-K) |
| `/topp <value>` | Set Top-P nucleus threshold (e.g., `/topp 0.90`) |
| `/rep <value>` | Set repetition penalty (e.g., `/rep 1.15`) |
| `/tokens <int>` | Set maximum subtokens per generation |
| `/window <int>` | Set active context window (`1` to `512`) |
| `/suffix <int>` | Set maximum suffix match depth (`2` to `16`) |
| `/topic <value>` | Set 512-token topic cache weight |
| `/delay <ms>` | Set streaming delay in milliseconds (`0` for instant output) |
| `/inspect [seed]` | View top next-subtoken probabilities, matched depth, and active topics |
| `/topics` | Show the active 512-token topics from the previous generation |
| `/subwords` | Toggle visible `|` markers between subword tokens |
| `/load <file.json>` | Switch to a different `model.json` file |
| `/params` | Display all active settings and loaded model stats |
| `/help` | List all available commands |
| `/quit` | Exit the program |

---

## Checkpoint Structure (`model.json`)

`app.py` expects a JSON checkpoint containing the model's BPE vocabulary, merge rules, context settings, and encoded token sequence:

```json
{
  "version": 2,
  "engine": "SubwordMarkovOption1And2",
  "contextWindow": 512,
  "maxSuffixOrder": 4,
  "tokenizer": {
    "merges": [["▁", "t", "▁t"], ["▁t", "h", "▁th"]],
    "vocab": ["<|doc|>", "▁", "t", "h", "▁t", "▁th"]
  },
  "corpusTokenIds": [5, 12, 34, 0]
}
```

---

## Limitations

- **Stylistic Generation Only**: Because `Markov1-pre` relies on statistical phrase matching and word associations rather than deep neural reasoning, it is suited for stylistic text continuation and creative experimentation rather than factual Q&A or instruction
following.
- **Verbatim Repetition**: Setting `--max-suffix` to a high value alongside a very low `--temp` can cause the model to reproduce long verbatim passages from its underlying checkpoint data.

## disclamer
This was AI generated and I did not wan't to do the boring stuff.
