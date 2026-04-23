"""
Train RLDEAFL_T on bbob-10D / difficult.

Smoke-test run: max_epoch = 20.
Runs on CUDA via the local `src` package (editable install of metaevobox).
"""

import os
import sys

# 缓解 CUDA 显存碎片（必须在 import torch 之前设置）
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

# 把 MetaBox 根目录加入 sys.path，使 `src.*` 可被 import
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src import Config, Trainer
from src.baseline.metabbo import RLDEAFL_T
from src.environment.optimizer import RLDEAFL_T_Optimizer
from src.environment.problem.utils import construct_problem_set


def main():
    user_config = {
        'train_problem': 'bbob-10D',
        'train_difficulty': 'difficult',
        'train_batch_size': 4,
        'train_parallel_mode': 'subproc',
        'device': 'cuda',
        'end_mode': 'epoch',
        'max_epoch': 20,
        'n_checkpoint': 20,
        'agent_save_dir': 'train/',
    }

    config = Config(user_config)
    config.train_name = ""
    config, datasets = construct_problem_set(config)

    metabbo = RLDEAFL_T(config)
    metabbo_opt = RLDEAFL_T_Optimizer(config)
    trainer = Trainer(config, metabbo, metabbo_opt, datasets)
    trainer.train()

    print("\n[DONE] RLDEAFL_T trained. checkpoints saved to: train/RLDEAFL_T/")


if __name__ == "__main__":
    main()
