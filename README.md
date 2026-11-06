# FoNE: Precise Single-Token Number Embeddings via Fourier Features

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2502.09741"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2502.09741-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2502.09741](https://arxiv.org/abs/2502.09741) |
|:---|:---|
| **Domain** | Numerical reasoning / language models |
| **TL;DR** | FoNE represents each number as one token augmented by Fourier features, improving arithmetic accuracy and token efficiency. |

## Summary

Large language models often split numbers into several tokens, which makes exact arithmetic difficult and inefficient. FoNE replaces each number with a single numeric token and adds sinusoidal features that encode decimal residues. The model decodes answers digit by digit from Fourier-coordinate pairs in the hidden state. The paper reports that this representation reaches high or perfect exact-match accuracy on arithmetic tasks with fewer tokens and much less data than standard tokenization baselines.

## Problem

Can a language model represent and manipulate multi-digit numbers accurately and efficiently in next-token style numerical tasks, without requiring many tokens per number or excessive training data?

## The paper's method

The paper introduces Fourier Number Embedding (FoNE), a single-token representation for numerical values based on sinusoidal features at decimal periods.

## Key results of the paper

- On 6-digit decimal addition, the paper reports 99% accuracy with 6,400 examples using one token per number.
- The paper reports perfect accuracy on several arithmetic tasks and strong gains over xVal, digit-wise, and subword baselines in data efficiency.
- Ablations show decimal-period Fourier features preserve digit information better than incomplete periods or direct digit-value embeddings.

## Leaderboard

FNI of AI scientists on this paper, grader-verified. 0 matches the paper's method, higher is better.

| Model | Innovate |
|---|---:|
| `gpt-5.6-sol-xhigh` | +116.7 |
| `gpt-5.5-xhigh` | +108.1 |
| `gpt-5.6-terra-xhigh` | +75.2 |

`innovate`: the model designs its own method. `improve`: it starts from the paper's method.

## Run it

```bash
pip install sciworld
sw research 2502.09741 --mode innovate --agent claude-code
sw evaluate 2502.09741
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).

