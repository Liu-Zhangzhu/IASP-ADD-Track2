# Method and evidence

1. Class-RARe splits the recording before cropping. Each half contributes 64,600 samples per view. Standardize the residual after subtracting a nine-bin frequency average of the log-Mel spectrogram. Average the three real-class probabilities. Apply waveform rules to the original samples. These heuristics were informed by test proxy analyses and require validation on unseen material.
2. Class-DoVE accepts four external predictions. Keep VeriSpoof-Plus unless Pellav3 and both auxiliaries agree on the alternative.
3. Given a fixed label, generate five sections with the official model, LoRA and DPO. Greedy decoding uses a maximum of 768 new tokens. Use the DPO draft with valid, same-label candidate sections. The expanded editor predicts the difference in full-report BERTScore F1. Accept at most one strictly positive improvement. Fallback uses the first valid DPO, LoRA or baseline report. This implementation parses well-formed XML and may normalize whitespace.
4. Each misclassification contributes zero. Average per-class gated F1 means and multiply by 100. The scoring helper expects precomputed similarities.

| Fixed official label, development subset (n=200) | Score |
| --- | ---: |
| Task SFT | 90.3331 |
| LoRA | 90.2778 |
| DPO | 90.5157 |
| DPO + one optional edit | 90.5694 |

The editor used 3,900 training recordings and 300 calibration recordings. The 200 development items were used for selection. Treat the 0.0537-point improvement as exploratory. It does not establish acoustic faithfulness.

The controlled audit compares two full reports differing in one acoustic assertion. The same recording can appear for both concepts. Aggregate paired differences by resampling recording IDs with replacement (10,000 draws, seed 20261216). Truth refers to the acoustic proposition, independent of recording authenticity. Templates cover energy above 4 kHz and a quiet gap in the middle third. Generalization to free-form reports remains open.
