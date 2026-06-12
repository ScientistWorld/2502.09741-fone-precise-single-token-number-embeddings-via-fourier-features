# Paper's Method

## Key Contribution

The paper introduces Fourier Number Embedding (FoNE), a single-token representation for numerical values based on sinusoidal features at decimal periods.

## Approach

All numbers in an input string are extracted and replaced by a `[NUM]` token. The token embedding for each `[NUM]` position is augmented with pairs of cosine and sine values, where each pair encodes the number modulo a decimal period. A Transformer processes the resulting sequence. For numeric outputs, the final hidden state is split into coordinate pairs; each pair is compared against circular embeddings of digits 0 through 9, and cross-entropy over digits gives the training loss.

## Main Claims

Primary claim: a Transformer using FoNE learns arithmetic tasks with high exact-match accuracy while using one token per number and far fewer training examples than digit-wise or subword tokenization. Secondary claims include improved parameter efficiency, faster training/inference through shorter sequences, successful use across addition/subtraction/multiplication, and ablations showing that decimal-period Fourier features are necessary.
