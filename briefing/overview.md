# Overview

- **Paper ID:** 2502.09741
- **Title:** FoNE: Precise Single-Token Number Embeddings via Fourier Features
- **Domain:** Numerical reasoning / language models
- **TL;DR:** FoNE represents each number as one token augmented by Fourier features, improving arithmetic accuracy and token efficiency.

## Short Summary

Large language models often split numbers into several tokens, which makes exact arithmetic difficult and inefficient. FoNE replaces each number with a single numeric token and adds sinusoidal features that encode decimal residues. The model decodes answers digit by digit from Fourier-coordinate pairs in the hidden state. The paper reports that this representation reaches high or perfect exact-match accuracy on arithmetic tasks with fewer tokens and much less data than standard tokenization baselines.

## Key Results

- On 6-digit decimal addition, the paper reports 99% accuracy with 6,400 examples using one token per number.
- The paper reports perfect accuracy on several arithmetic tasks and strong gains over xVal, digit-wise, and subword baselines in data efficiency.
- Ablations show decimal-period Fourier features preserve digit information better than incomplete periods or direct digit-value embeddings.
