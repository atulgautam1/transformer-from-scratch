# Experiments log

Every run recorded here with its config, git SHA and results, so that a number in
the README can be traced to the exact code and hyperparameters that produced it.

Template for each entry:

```
### <run name>
- date:        YYYY-MM-DD
- config:      configs/<file>.yaml
- git SHA:     <short sha>
- hardware:    <e.g. Colab T4 16GB>
- steps:       <completed> / <planned>
- best val loss / PPL:
- SacreBLEU:   <score> (signature: <full sacrebleu signature>)
- notes:
```

## Completed runs

None yet. Training begins at milestone M6; the primary run is
`configs/multi30k_small.yaml` on a Colab T4.

## Planned ablations (M8)

Mirroring the paper's Table 3 at our scale. Each is one YAML diff against
`configs/multi30k_small.yaml` plus one row below.

| # | Varied | Paper's finding | Our result |
|---|---|---|---|
| 1 | `n_heads` in {1, 2, 4, 8} at fixed `d_model` | h=1 clearly worse; excessive h also degrades | pending |
| 2 | label smoothing on/off | hurts PPL, helps BLEU | pending |
| 3 | post-LN vs pre-LN x warmup on/off | (not in paper; Xiong et al. 2020) post-LN needs warmup | pending |
| 4 | sinusoidal vs learned positional encoding | nearly identical | pending |
| 5 | `d_ff` in {512, 1024, 2048} | larger is better | pending |

## Baseline to beat

Not the paper's 27.3 BLEU -- see deviations D1/D2. The meaningful targets are:

1. The M4 overfit smoke test: 20 sentence pairs to loss < 0.1. A model that cannot
   memorise 20 pairs has a bug, regardless of what its validation curve looks like.
2. A published Multi30k EN-DE reference point for a comparable small Transformer,
   recorded here once the primary run completes.
