# Experiment Overview

All three experiments score answers to held-out prompts that the evaluator draws itself, at a fixed training-data and model budget. Each task's model has at most 14.6M parameters and trains only on that task's fixed training examples.

## decimal_addition_core

Can a compact model learn 6-digit decimal addition (three decimals) exactly from only 6,400 examples? This is the benchmark's headline data-efficiency setting. A representation that does not capture place values cannot learn the task from this little data.

## subtraction_low_data

The same question for 5-digit subtraction with only 3,200 examples. At this budget even strong single-token approaches still make errors, so gains in data efficiency show up here.

## multiplication_core

Can the model learn 3-digit multiplication (6-digit products) from 360,000 examples? Each output digit depends on many input digits, which makes this the hardest operation. The training examples cover most operand pairs, but every scored pair is one that appears in neither the training nor the validation examples, so memorising pairs does not help; only methods that generalise the operation score well. Current approaches are close to, but below, perfect accuracy here.
