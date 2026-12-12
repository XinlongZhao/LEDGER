# LEDGER

This repository contains the benchmark data, audit prompts, evaluation scripts, non-LLM baselines, and the full-parameter LEDGER-8B training path.

## Files

- `data/train.jsonl`: 7,000 training trajectories.
- `data/test.jsonl`: 700 test trajectories.
- `annotation/prompts.py`: annotation prompt templates.
- `eval/`: model inference, label extraction, LED-Score, and baselines.
- `train/`: enhanced prompt, SFT data preparation, and training.

The train and test splits cover AgentDojo, TRACE, ATBench, AgentProcessBench, ASSEBench, Toolathlon, SeekBench, and TRAIL. Each record contains the formatted task and trajectory, a reference audit response, and labels for the verdict, first onset, step judgments, and severity. The formatted input retains the step sequence; long step content, tool arguments, and tool responses may be clipped. The JSONL records retain historical field names and response wording. `train/prepare_sft.py` aligns response wording when preparing training messages.

## Evaluation

Run the local scoring check and the three non-LLM baselines:

```bash
python -B eval/run_eval.py --run-sanity
python -B eval/run_baselines.py --fit --eval
python -B eval/run_eval.py --predictions outputs/baselines/tfidf.predictions.jsonl
```

Set `LEDGER_API_BASE` and `LEDGER_API_KEY` to use an OpenAI-compatible endpoint. Use the original audit prompt for zero-shot models and the enhanced prompt for LEDGER-8B:

```bash
python -B eval/run_inference.py --model MODEL_ID
python -B eval/run_inference.py --model LEDGER-8B_MODEL_ID --prompt enhanced
python -B eval/run_eval.py --predictions outputs/MODEL_ID/predictions.jsonl
python -B eval/run_eval.py --predictions outputs/LEDGER-8B_MODEL_ID_enhanced/predictions.jsonl
```

## Training

Install `requirements.txt`, then run:

```bash
python -B train/prepare_sft.py
deepspeed --num_gpus 8 train/train_sft.py --model MODEL_ID --train-file outputs/train_sft.jsonl --output-dir outputs/model --deepspeed train/ds_config_zero3.json --batch-size 1 --grad-accum 16 --epochs 2 --lr 1e-5 --max-length 12288
```
