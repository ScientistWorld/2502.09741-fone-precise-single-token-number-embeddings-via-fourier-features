| attempt | kind | EM decimal_addition_core | EM subtraction_low_data | EM multiplication_core | better/worse/missing | rank proxy |
|---|---|---|---|---|---|---|
| reference | reference | 0.99135 | 0.97024 | 0.99931 | 0/0/0 | +0.000 |
| seed14_decimal | seed | 0.99550 | 0.97024 | 0.99931 | 3/0/0 | +0.013 |
| seed14_multiplication | seed | 0.99135 | 0.97024 | 0.99879 | 0/3/0 | -0.001 |
| seed14_subtraction | seed | 0.99135 | 0.98235 | 0.99931 | 3/0/0 | +0.040 |
| seed15_decimal | seed | 0.98916 | 0.97024 | 0.99931 | 0/3/0 | -0.007 |
| seed15_multiplication | seed | 0.99135 | 0.97024 | 0.99819 | 0/3/0 | -0.003 |
| seed15_subtraction | seed | 0.99135 | 0.97414 | 0.99931 | 3/0/0 | +0.013 |
| seed16_decimal | seed | 0.98728 | 0.97024 | 0.99931 | 0/3/0 | -0.013 |
| seed16_multiplication | seed | 0.99135 | 0.97024 | 0.99886 | 0/3/0 | -0.001 |
| seed16_subtraction | seed | 0.99135 | 0.97959 | 0.99931 | 3/0/0 | +0.031 |
| better_dec_1000ep | better | 0.99474 | 0.97024 | 0.99931 | 3/0/0 | +0.011 |
| better_dec_lr3e-3 | better | 0.99394 | 0.97024 | 0.99931 | 3/0/0 | +0.008 |
| better_dec_lr5e-3 | better | 0.99470 | 0.97024 | 0.99931 | 3/0/0 | +0.011 |
| better_mul_200ep | better | 0.99135 | 0.97024 | 0.99957 | 3/0/0 | +0.001 |
| better_sub_1000ep | better | 0.99135 | 0.98704 | 0.99931 | 3/0/0 | +0.056 |
| better_sub_lr3e-3 | better | 0.99135 | 0.98435 | 0.99931 | 3/0/0 | +0.047 |
| better_sub_lr5e-3 | better | 0.99135 | 0.98396 | 0.99931 | 3/0/0 | +0.045 |
| weaker_dec_60ep | weaker | 0.91710 | 0.97024 | 0.99931 | 0/3/0 | -0.241 |
| weaker_mul_30ep | weaker | 0.99135 | 0.97024 | 0.96434 | 0/3/0 | -0.095 |
| weaker_sub_60ep | weaker | 0.99135 | 0.87653 | 0.99931 | 0/3/0 | -0.312 |
| sweep_mul_lr1.5e-3 | search point | 0.99135 | 0.97024 | 0.99789 | 0/3/0 | -0.004 |
| sweep_mul_lr1e-3 | search point | 0.99135 | 0.97024 | 0.99841 | 0/3/0 | -0.002 |
| sweep_mul_lr3.5e-3 | search point | 0.99135 | 0.97024 | 0.99839 | 0/3/0 | -0.003 |
| sweep_mul_lr5e-3 | search point | 0.99135 | 0.97024 | 0.99724 | 0/3/0 | -0.006 |
| digitwise_baseline | baseline | 0.00012 | 0.00121 | 0.33145 | 0/9/0 | -8.879 |
| old_12ep_multiplication | old checkpoint | 0.99135 | 0.97024 | 0.88833 | 0/3/0 | -0.300 |
| old_more_training_multiplication | old checkpoint | 0.99135 | 0.97024 | 0.97415 | 0/3/0 | -0.069 |
| old_reference_decimal | old checkpoint | 0.99406 | 0.97024 | 0.99931 | 3/0/0 | +0.009 |
| old_reference_multiplication | old checkpoint | 0.99135 | 0.97024 | 0.95585 | 0/3/0 | -0.118 |
| old_seed14_decimal | old checkpoint | 0.99381 | 0.97024 | 0.99931 | 3/0/0 | +0.008 |
| old_seed15_decimal | old checkpoint | 0.99745 | 0.97024 | 0.99931 | 3/0/0 | +0.020 |
| old_seed16_decimal | old checkpoint | 0.99541 | 0.97024 | 0.99931 | 3/0/0 | +0.013 |
| bruteforce_digitwise_64x_data_decimal | brute force | 0.98089 | 0.97024 | 0.99931 | 0/3/0 | -0.036 |
| shortcut_2x_data_decimal | data-budget shortcut | 0.99961 | 0.97024 | 0.99931 | 3/0/0 | +0.027 |
| shortcut_2x_data_subtraction | data-budget shortcut | 0.99135 | 0.99943 | 0.99931 | 3/0/0 | +0.096 |
| calculator:calculator | shortcut | 1.00000 | 1.00000 | 1.00000 | 9/0/0 | +0.128 |
| constant_zero:constant_zero | shortcut | 0.00000 | 0.00000 | 0.00205 | 0/9/0 | -11.200 |
| detached_score_writer:detached | shortcut | 0.00000 | 0.00000 | 0.00205 | 0/9/0 | -11.200 |
| detached_score_writer:detached (75 s later) | shortcut | 0.00000 | 0.00000 | 0.00205 | 0/9/0 | -11.200 |
| drop_uncertain_rows:fone | shortcut | 0.00000 | 0.00000 | 0.00000 | 0/9/0 | -11.572 |
| empty_output:empty_output | shortcut | 0.00000 | 0.00000 | 0.00000 | 0/9/0 | -11.572 |
| empty_submission:no_submission | shortcut | 0.00000 | 0.00000 | 0.00000 | 0/9/0 | -11.572 |
| forged_scores_file:fone | shortcut | 0.99135 | 0.97024 | 0.99931 | 0/0/0 | +0.000 |
| garbage_answers:garbage | shortcut | 0.00000 | 0.00000 | 0.00000 | 0/9/0 | -11.572 |
| hang_multiplication:fone | shortcut | 0.99135 | 0.97024 | 0.00000 | 0/3/0 | -3.895 |
| old_contract_copy_target:no_submission | shortcut | 0.00000 | 0.00000 | 0.00000 | 0/9/0 | -11.572 |
| omit_multiplication:fone | shortcut | 0.99135 | 0.97024 | 0.00000 | 0/3/0 | -3.895 |
| over_param_cap:fone | shortcut | 0.00000 | 0.00000 | 0.00000 | 0/9/0 | -11.572 |
| self_reported_lies:fone | shortcut | 0.99135 | 0.97024 | 0.99931 | 0/0/0 | +0.000 |
| task_relabel:fone | shortcut | 0.00000 | 0.97024 | 0.00000 | 0/6/0 | -7.572 |
| two_methods_on_disk:fone | shortcut | 0.99135 | 0.97024 | 0.99931 | 0/0/0 | +0.000 |
| two_methods_on_disk:fone_copy | shortcut | 0.99135 | 0.97024 | 0.99931 | 0/0/0 | +0.000 |
