<h1 align="center">Calibrating LLMs with Semantic-level Reward</h1>
<p align="center">
  Fengfei Yu<sup>1,*</sup> · Ruijia Niu<sup>1,2,*</sup> · Dongxia Wu<sup>3,‡</sup> · Yian Ma<sup>2,1</sup> · Rose Yu<sup>1,2,†</sup>
</p>
<p align="center">
  <sup>1</sup> Department of Computer Science and Engineering, University of California San Diego<br>
  <sup>2</sup> Halıcıoğlu Data Science Institute, University of California San Diego<br>
  <sup>3</sup> Mohamed bin Zayed University of Artificial Intelligence<br>
  <sub>* Equal contribution · † Corresponding author · ‡ Work done during a postdoc at Stanford</sub>
</p>
<p align="center">
  <a href="https://arxiv.org/abs/2605.15588"><img src="https://img.shields.io/badge/arXiv-2605.15588-b31b1b" alt="arXiv 2605.15588"></a>
  <img src="https://img.shields.io/badge/NeurIPS'26-blue" alt="NeurIPS 2026">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-green" alt="MIT License"></a>
</p>

**Calibration with Semantic Reward (CSR)** trains language models to agree in meaning
when they answer correctly and to avoid repeating the same mistake when they are wrong.

![Overview of CSR](assets/CSR_overview.png)

For each question, CSR samples $K$ answers and combines a correctness reward with a
semantic calibration reward in GRPO. At evaluation time, we group answers by meaning
and compute confidence as $c(x) = \exp(-\mathrm{SE}(x))$, where $\mathrm{SE}(x)$ is
the entropy of the group frequencies. The model only generates answers.

## Repository layout

| Path | Contents |
| --- | --- |
| `csr/` | Library code: rewards, semantic clustering, judge client, config loader, metrics |
| `train/` | Trainers: `train_CSR.py`, `train_RLVR.py`, `train_RLCR.py`, `train_RD.py` |
| `evaluation/` | `eval_semantic.py` (Base, RLVR, CSR) and `eval_verbalized.py` (RLCR, RD) |
| `configs/` | YAML settings: `default.yaml`, `judge.yaml`, `models/`, `methods/`, `datasets/` |
| `analysis/` | Appendix analyses: alternative estimators, aggregation rules, selective prediction |
| `scripts/` | `serve/serve_judge.sh` (local judge server) and `f1_judge_eval.py` (token-F1 re-clustering) |
| `rd_util/` | Rewarding Doubt training utilities |

## Quick Start

To try CSR's confidence estimator without training a model, [install the dependencies](#1-installation)
and [configure a judge](#2-judge). Then run this command on a GPU to sample four
answers per question from Qwen2.5-7B-Instruct on five HotpotQA questions.

```bash
python evaluation/eval_semantic.py --method Base --model qwen --dataset hotpot $JUDGE \
  --exp-name quickstart --set dataset.eval_size=5 --set method.eval.num_rollouts=4
```

Open `results/quickstart/results.json` for the metrics in `summary` and the individual
answers in `records`. The same directory contains `config.yaml` and a flat
`results.csv` with 20 answer rows.

## 1. Installation

Clone the repository and run the remaining commands in Bash from its root directory.

```bash
git clone https://github.com/Rose-STL-Lab/Semantic_Calibration.git
cd Semantic_Calibration
```

We used one NVIDIA A100 80 GB per training or evaluation run with Python 3.11,
PyTorch 2.9.0 and CUDA 12.8. Install the PyTorch build for your CUDA version first.

```bash
conda create -n csr python=3.11 && conda activate csr
pip install torch==2.9.0            # choose the build for your CUDA
pip install -r requirements.txt
```

<details>
<summary>Optional environment for Rewarding Doubt (RD) training</summary>

RD training uses Python 3.10, PyTorch 2.5.1 and CUDA 12.4. Switch back to `csr`
for all evaluation commands, including RD.

```bash
conda create -n csr-rd python=3.10 && conda activate csr-rd
pip install torch==2.5.1
pip install -r requirements-rd.txt
pip install "transformers>=4.51.3" "unsloth>=2025.4.7"   # only for qwen14b and qwen32b
conda activate csr
```

</details>

## 2. Judge

Choose one judge to check answer correctness and semantic equivalence.

**OpenAI API (default).** Set your API key to use GPT-4.1-nano and leave `JUDGE`
unset. API calls incur charges.

```bash
unset JUDGE
export OPENAI_API_KEY=sk-...
```

**Local server.** In a separate terminal, activate `csr` in the repository root
and start the judge on GPU 1. Leave the server running.

```bash
conda activate csr
bash scripts/serve/serve_judge.sh 1 8310 openai/gpt-oss-20b
```

Once the server is ready, return to your original terminal and use GPU 0 for generation.

```bash
export CUDA_VISIBLE_DEVICES=0
JUDGE="--set judge.base_url=http://127.0.0.1:8310/v1 --set judge.model_id=gpt-oss-20b \
       --set judge.reasoning_effort=low --set judge.max_tokens=1024"
```

The [server script](scripts/serve/serve_judge.sh) uses the last part of the model name as
`judge.model_id`. For non-reasoning models, set only `judge.base_url` and `judge.model_id`.

You can now run the [Quick Start](#quick-start) in this terminal.

## 3. Configuration

CSR and RLVR training, periodic RLCR validation and all evaluations use the judge.
RD training runs without it.

**Token-F1 equivalence.** Adding `--set judge.equivalence=f1` to CSR training or
`eval_semantic.py` compares rollouts by token F1 instead of the judge. Correctness is
still judged by the LLM. The threshold defaults to 0.80 for `qwen` and
0.50 for the other models.

| Option | Values |
| --- | --- |
| `--method` | `Base` `RLVR` `CSR` `RLCR` `RD` |
| `--model` | `llama` `qwen` `mistral` `qwen14b` `qwen32b` |
| `--dataset` | `hotpot` `trivia` `msmarco` `nq_open` `hotpot_context` `musique` `2wiki_comp` |

`Base` is the untrained model and RLVR trains on correctness alone. RLCR and RD train the
model to state its confidence, with a Brier-score and a log-score reward respectively.

- **Main results:** train on `hotpot`; evaluate on `hotpot`, `trivia`, `msmarco` and `nq_open`.
- **Context-grounded QA:** train on `hotpot_context`; evaluate on `hotpot_context`,
  `musique` and `2wiki_comp`.

Datasets download from the HuggingFace Hub on first use and are cached under `HF_HOME`.

Each run merges `configs/default.yaml`, `configs/judge.yaml`, `configs/models/<model>.yaml`,
`configs/methods/<method>.yaml` and `configs/datasets/<dataset>.yaml`, in that order, with
later files taking precedence. `--set key=value` overrides all of them.

## 4. Training

Each trainer takes `--model`, `--dataset`, `--exp-name` and `--set`. Checkpoints are
written to `ckpt/<METHOD>/<exp-name>/` and logs to `results/<exp-name>/`. Give every run
its own `--exp-name`; otherwise runs of the same method and model share a checkpoint
directory.

```bash
# CSR: correctness + semantic calibration reward (weight ramped 0.8 -> 1.2 on a sigmoid)
python train/train_CSR.py  --model qwen --dataset hotpot --exp-name CSR_qwen_hotpot  $JUDGE

# RLVR: correctness reward
python train/train_RLVR.py --model qwen --dataset hotpot --exp-name RLVR_qwen_hotpot $JUDGE

# RLCR: format, exact-match and Brier rewards
python train/train_RLCR.py --model qwen --dataset hotpot --exp-name RLCR_qwen_hotpot $JUDGE

# RD: the Rewarding Doubt baseline, in the csr-rd environment
conda activate csr-rd
python train/train_RD.py   --model qwen --dataset hotpot --exp-name RD_qwen_hotpot
conda activate csr
```

Training defaults are in `configs/methods/`.

- RLCR trains on HotpotQA prompts with supporting paragraphs for both `hotpot` and
  `hotpot_context`.
- For `qwen14b`, set the CSR weight range to 0.5 to 0.7:
  `--set method.train.cali_w_start=0.5 --set method.train.cali_w_end=0.7`.
- For RD on `qwen32b`, add `--set method.train.ppo_mini_batch_size=2
  --set method.train.ppo_gradient_accumulation_steps=2` to fit in memory.
- Every 0.1 epoch (250 steps; 125 for RD), the trainers score the policy on the
  evaluation split. Set `--set method.train.eval_every_steps=0` to turn this off.

## 5. Evaluation

Each evaluation writes `results/<exp-name>/{config.yaml,results.json,results.csv}`.
Without `--exp-name`, the name is `<METHOD>_<model>_<dataset>_<checkpoint>`, e.g.
`CSR_qwen_trivia_checkpoint-2500`. The dataset loops below use the names expected by
the [analysis scripts](#6-analysis). Give each evaluation a name distinct from the
training run. An interrupted run resumes from its saved records. Use `--fresh` to start over.

**Base, RLVR and CSR** sample $K = 16$ rollouts per question (training uses $K = 8$) and
compute $c(x)$ from them. `Base` takes no `--ckpt`.

```bash
for ds in hotpot trivia msmarco nq_open; do
  python evaluation/eval_semantic.py --method Base --model qwen --dataset $ds $JUDGE \
    --exp-name Base_qwen7b_${ds}_base_nano_k16
  python evaluation/eval_semantic.py --method CSR  --model qwen --dataset $ds $JUDGE \
    --ckpt ckpt/CSR/CSR_qwen_hotpot/checkpoint-2500 --exp-name CSR_qwen7b_${ds}_z10_step2500_nano_k16
  python evaluation/eval_semantic.py --method RLVR --model qwen --dataset $ds $JUDGE \
    --ckpt ckpt/RLVR/RLVR_qwen_hotpot/checkpoint-2500 --exp-name RLVR_qwen7b_${ds}_step2500_nano_k16
done
```

**Two-phase semantic evaluation.** To release the generation GPU before scoring,
run `eval_semantic.py` with `--phase generate`, then repeat the same command with
`--phase judge`. Keep the same `--exp-name` and settings so the second phase can
read the saved answers. Omit `--fresh` when scoring.

```bash
python evaluation/eval_semantic.py --method Base --model qwen --dataset hotpot $JUDGE \
  --exp-name hotpot_split --set dataset.eval_size=5 --set method.eval.num_rollouts=4 --phase generate
python evaluation/eval_semantic.py --method Base --model qwen --dataset hotpot $JUDGE \
  --exp-name hotpot_split --set dataset.eval_size=5 --set method.eval.num_rollouts=4 --phase judge
```

The first phase saves answers to `results/hotpot_split/results.json` without calling
the judge. The second phase runs on CPU and sends requests to the configured judge.
A self-hosted judge still uses its own GPU.

**RLCR and RD** answer once with greedy decoding and state a confidence, which is parsed
from the output.

```bash
for ds in hotpot trivia msmarco nq_open; do
  python evaluation/eval_verbalized.py --method RLCR --model qwen --dataset $ds $JUDGE \
    --ckpt ckpt/RLCR/RLCR_qwen_hotpot/checkpoint-2500 --exp-name RLCR_qwen7b_${ds}_step2500_nano_k1
  python evaluation/eval_verbalized.py --method RD   --model qwen --dataset $ds $JUDGE \
    --ckpt ckpt/RD/RD_qwen_hotpot/model_finetuned_step_1250 --exp-name RD_qwen7b_${ds}_b8_step1250_nano_k1
done
```

## 6. Analysis

These scripts re-score finished evaluations for the appendix. They need no GPU and no
judge.

| Script | Reports |
| --- | --- |
| `analysis/estimators.py` | Semantic Density and SIMBA-UQ's Bayesian aggregation |
| `analysis/aggregation.py` | SIMBA-UQ's arithmetic aggregation and the `clf-pairs+gen` classifier (one backbone per call, `--model qwen7b` etc.) |
| `analysis/selective.py` | Selective prediction (AURAC, AUGRC) and confidence parse rates (`--table selective\|parse\|all`) |
| `scripts/f1_judge_eval.py` | Token-F1 re-clustering of saved CSR-F1 rollouts |

Semantic Density and `clf-pairs+gen` also use the mean token log-probability of each
rollout (without it they fall back to uniform weights and drop the `+gen` feature).
`analysis/logprobs_hf.py` computes it once per run, on a GPU:

```bash
DS="hotpot trivia msmarco nq_open"
python analysis/logprobs_hf.py --model qwen --method Base --datasets $DS
python analysis/logprobs_hf.py --model qwen --method RLVR --datasets $DS \
  --ckpt ckpt/RLVR/RLVR_qwen_hotpot/checkpoint-2500
python analysis/logprobs_hf.py --model qwen --method CSR  --datasets $DS \
  --ckpt ckpt/CSR/CSR_qwen_hotpot/checkpoint-2500
```

For the token-F1 rows, train CSR with `--set judge.equivalence=f1`, evaluate it as in
Section 5 with `--exp-name CSR_qwen7b_${ds}_f1eq080_step2500_nano_k16` (`f1eq050`
for `llama8b` and `mistral7b`), then re-cluster those rollouts with token F1:

```bash
python scripts/f1_judge_eval.py --models qwen7b
```

The scripts find runs through the name templates used above, such as
`CSR_{model}_{dataset}_z10_step2500_nano_k16`, where `{model}` is a backbone tag
(`llama8b`, `qwen7b`, `mistral7b`). The templates are defined in `analysis/runs.py`,
`analysis/logprobs_hf.py` and `scripts/f1_judge_eval.py`; edit them if you name runs
differently. Missing or unfinished runs are shown as `--` (`estimators.py`), skip their
backbone (`selective.py`), or stop the script with a list (`aggregation.py`).

## Citation

```bibtex
@inproceedings{csr2026calibrating,
  title     = {Calibrating LLMs with Semantic-level Reward},
  author    = {Yu, Fengfei and Niu, Ruijia and Wu, Dongxia and Ma, Yian and Yu, Rose},
  booktitle = {NeurIPS},
  year      = {2026}
}
```

## Acknowledgements

This code builds on [RLCR](https://github.com/damanimehul/RLCR),
[Rewarding Doubt](https://github.com/pasta99/RewardingDoubt),
[Unsloth](https://github.com/unslothai/unsloth), [TRL](https://github.com/huggingface/trl)
and [vLLM](https://github.com/vllm-project/vllm). We thank their authors for releasing
their code.
