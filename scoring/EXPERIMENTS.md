# Experiment Overview

## decimal_addition_core

Tests whether a compact trained system can solve held-out six-digit decimal addition exactly while using limited training data and a low-token numeric representation. This is the minimum benchmark for the paper's headline arithmetic and efficiency claim.

## decimal_addition_small_scaled

Tests the same exact-answer decimal addition objective on shorter operands, while preserving held-out evaluation and the same resource constraints. This scaled setting is included to verify whether the benchmark can distinguish compact numeric representations from digit-expanded representations before spending more compute on the full six-digit target.
