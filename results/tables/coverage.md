| model | condition | effort | n_expected | n_records | n_failed_only | share | status | note |
|---|---|---|---|---|---|---|---|---|
| claude-haiku-5-5 | C1_plain | low | 1500 | 1500 | 0 | 1.000 | complete |  |
| claude-haiku-5-5 | C2_abstain | low | 1500 | 1500 | 0 | 1.000 | complete |  |
| claude-haiku-5-5 | C3_guide | low | 1500 | 1500 | 0 | 1.000 | complete |  |
| claude-haiku-5-5 | C4_router | low | 1500 | 0 | 0 | 0.000 | skipped | C4 Haiku 5.5: skipped (no tuned tau: results/router/tau_claude-haiku-5-5_dev.json; run `python -m src.router tune --model claude-haiku-5-5`) |
| claude-sonnet-5-5 | C1_plain | low | 1500 | 1500 | 0 | 1.000 | complete |  |
| claude-sonnet-5-5 | C2_abstain | low | 1500 | 1500 | 0 | 1.000 | complete |  |
| claude-sonnet-5-5 | C3_guide | low | 1500 | 1500 | 0 | 1.000 | complete |  |
| claude-sonnet-5-5 | C4_router | low | 1500 | 0 | 0 | 0.000 | skipped | C4 Sonnet 5.5: skipped (no tuned tau: results/router/tau_claude-sonnet-5-5_dev.json; run `python -m src.router tune --model claude-sonnet-5-5`) |
| claude-opus-5-5 | C1_plain | low | 1500 | 1500 | 0 | 1.000 | complete |  |
| claude-opus-5-5 | C2_abstain | low | 1500 | 1500 | 0 | 1.000 | complete |  |
| claude-opus-5-5 | C3_guide | low | 1500 | 1500 | 0 | 1.000 | complete |  |
| claude-opus-5-5 | C4_router | low | 1500 | 0 | 0 | 0.000 | skipped | C4 Opus 5.5: skipped (no tuned tau: results/router/tau_claude-opus-5-5_dev.json; run `python -m src.router tune --model claude-opus-5-5`) |
| claude-fable-5-2 | C1_plain | low | 1500 | 1500 | 0 | 1.000 | complete |  |
| claude-fable-5-2 | C2_abstain | low | 1500 | 1500 | 0 | 1.000 | complete |  |
| claude-fable-5-2 | C3_guide | low | 1500 | 1500 | 0 | 1.000 | complete |  |
| claude-fable-5-2 | C4_router | low | 1500 | 0 | 0 | 0.000 | skipped | C4 Fable 5.2: skipped (no tuned tau: results/router/tau_claude-fable-5-2_dev.json; run `python -m src.router tune --model claude-fable-5-2`) |
| lfm2.5-vl-1.6b | C1_plain | none | 1500 | 0 | 0 | 0.000 | missing |  |
| lfm2.5-vl-1.6b | C2_abstain | none | 1500 | 0 | 0 | 0.000 | missing |  |
| lfm2.5-vl-1.6b | C3_guide | none | 1500 | 0 | 0 | 0.000 | missing |  |
| lfm2.5-vl-1.6b | C4_router | none | 1500 | 0 | 0 | 0.000 | skipped | C4 LFM2.5-VL-1.6B: skipped (no C1_plain records) |
