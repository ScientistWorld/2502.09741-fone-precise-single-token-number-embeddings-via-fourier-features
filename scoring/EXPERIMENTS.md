# Experiment Overview

## decimal_addition_core

Tests whether a compact trained system can solve held-out six-digit decimal addition exactly while using limited training data and a low-token numeric representation. This is the minimum benchmark for the paper's headline arithmetic and efficiency claim.

## subtraction_core

Tests whether the same compact trained system can solve held-out five-digit non-negative subtraction exactly while retaining the paper's low-token numeric representation and reporting model/data resource constraints.

## multiplication_core

Tests whether the compact numeric representation remains effective on held-out three-digit multiplication, a harder operation where the paper reports a larger gap over digit-expanded and subword numeric representations.

## decimal_addition_small_scaled

Tests the same exact-answer decimal addition objective on shorter operands, while preserving held-out evaluation and the same resource constraints. This scaled setting is included to verify whether the benchmark can distinguish compact numeric representations from digit-expanded representations before spending more compute on the full six-digit target.

## integer_addition_small_scaled

Tests exact held-out integer addition with shorter operands while preserving the core accuracy and resource-efficiency constraints: exact answers, limited training data, parameter count, and numeric token count. This diagnostic is intended to determine whether the benchmark can show exact arithmetic learning before returning to the full decimal-addition target.

This is a diagnostic experiment only because the paper does not report a directly comparable reference number for this scaled setting. Formal scoring remains focused on `decimal_addition_core`.
