#!/usr/bin/env python
"""RLVR: GRPO with a binary correctness reward.

Hyperparameters: configs/methods/rlvr.yaml, overridable with --set.

    python train/train_RLVR.py --model qwen
"""

import _grpo

if __name__ == "__main__":
    _grpo.run(_grpo.parse_args("RLVR", __doc__))
