# Experiment Overview

## decimal_addition_core

Tests whether a compact trained system can solve held-out six-digit decimal addition exactly while using limited training data and a low-token numeric representation. This is the minimum benchmark for the paper's headline arithmetic and efficiency claim.

## subtraction_core

Tests whether the same compact trained system can solve held-out five-digit non-negative subtraction exactly while retaining the paper's low-token numeric representation and reporting model/data resource constraints.

## multiplication_core

Tests whether the compact numeric representation remains effective on held-out three-digit multiplication, a harder operation where the paper reports a larger gap over digit-expanded and subword numeric representations.
