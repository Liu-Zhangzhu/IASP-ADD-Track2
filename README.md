# IASP-ADD | ADD 2026 Track 2

Audio deepfake detection with label-conditioned evidence generation and constrained editing. This research release contains inference components and a paired acoustic-claim audit. It has no competition recordings, predictions, private paths or weights.

[ADD 2026 Track 2 technical report (PDF)](docs/IASP_ADD_Track2.pdf)

## Quick start

Python 3.10+ from the repository root. The synthetic example and unit tests use the standard library.

```sh
python -m unittest -v
python -m iasp example.jsonl
```

The synthetic example fuses four labels, constructs the user instruction, then uses **illustrative** edit scores. Only Noise changes. A zero or negative gain retains the DPO report. The sample contains no recorded speech. See [method notes](METHOD.md) for experimental boundaries.

## Component inference

Install platform-matched builds of PyTorch, torchvision and torchaudio. Use only checkpoints you are authorized to use. The following commands are independent except that the edit stage consumes the generator output.

```sh
python -m pip install -r requirements.txt
python check_models.py weights/editor.pt weights/best.pt
python -m iasp.detect weights/best.pt example.wav
```

Detection expects 16 kHz WAV. For the optional external ensemble call `iasp.core.dove(veri,pella,arena,anti)` with four lower-case predictions. Detector weights and third-party systems are not distributed.

### Optional generation on a CUDA device

Use the competition environment with a compatible ms-swift installation exposing `swift.llm`, `PtEngine._add_adapter` and Qwen2.5-Omni support. These version-sensitive GPU paths have not been end-to-end validated in this standalone release. Check the API before processing a full split.

```sh
python -c "from swift.llm import PtEngine, get_model_tokenizer, get_template; assert hasattr(PtEngine, '_add_adapter')"
python -m iasp.infer generate --weights weights/official --lora weights/lora --dpo weights/dpo --input inputs.jsonl --output candidates.jsonl
python -m iasp.infer edit --weights weights/official --editor weights/editor.pt --input candidates.jsonl --output reports.jsonl
```

Each input line has `id`, local path `audio`, predicted `label` (real/fake), and `messages` using the official unconditioned chat template including its audio placeholder. Use the task-SFT base and matching adapters. The generator appends the fixed label. Reports are research outputs including Decision. Follow the organizer's exporter for submission formatting. Existing output files are protected. The runner is for inference only.

## Paired evidence audit

```sh
python audit.py CONTROLLED_rows.jsonl PAIRS.jsonl
```

Requires NumPy and locally prepared data. The first file contains `id, concept, correct_fact, wrong_fact, margin, is_balanced`; the second contains `id, group, name, truth`. Use group dev, concepts high_band_energy and quiet_gap, truth 0/1. Margin is the correct-minus-incorrect verifier logit. Resample recordings as clusters and retain their paired observations. See METHOD.md. No real participant data is bundled.

## Release scope

The team must approve licensing and attribution before public distribution. Dataset, base model and adapter access are separate. No redistribution rights are implied. References: [BERTScore](https://arxiv.org/abs/1904.09675), [Qwen2.5-Omni](https://arxiv.org/abs/2503.20215), [SEAR](https://arxiv.org/abs/2609.39847).
