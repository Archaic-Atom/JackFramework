#!/usr/bin/env python3
"""Verify explicit checkpoint resume runs only the remaining epoch.

验证显式续训只执行尚未完成的 epoch。
"""
from __future__ import annotations

import sys
import unittest
import warnings
from pathlib import Path
from types import SimpleNamespace

import torch

SOURCE_DIR = Path(__file__).resolve().parents[1] / 'Source'
sys.path.insert(0, str(SOURCE_DIR))

from JackFramework.Core.Graph._meta_ops import MetaOps  # noqa: E402
from JackFramework.Core.Mode.train_proc import TrainProc  # noqa: E402


class _FakeGraph:
    """Record resume checks without initializing a GPU graph.

    无需创建 GPU 图即可记录续训检查。
    """

    def __init__(self, saved_epoch: int) -> None:
        self.saved_epoch = saved_epoch
        self.aligned_epoch: int | None = None

    def restore_model(self) -> int:
        """Return the checkpoint epoch. 返回权重记录的 epoch。"""
        return self.saved_epoch

    def align_resume_scheduler(self, epoch: int) -> None:
        """Record schedule alignment. 记录调度器对齐。"""
        self.aligned_epoch = epoch


class _FakeTrainProc:
    """Capture training-loop epochs without executing batches.

    不执行 batch，仅记录训练循环的 epoch。
    """

    def __init__(self, saved_epoch: int = 8) -> None:
        self._args = SimpleNamespace(startEpoch=9, maxEpochs=10, dist=False)
        self._graph = _FakeGraph(saved_epoch)
        self.epochs: list[int] = []

    def _TrainProc__executor_training_proc(self, epoch: int) -> None:
        """Record one training epoch. 记录训练 epoch。"""
        self.epochs.append(epoch)

    def _TrainProc__executor_val_proc(self, epoch: int) -> None:
        """Check matching validation epoch. 核对对应的验证 epoch。"""
        assert epoch == self.epochs[-1]

    def _save_model(self, epoch: int) -> None:
        """Check the saved epoch label. 核对保存的 epoch 标签。"""
        assert epoch == self.epochs[-1]


class ResumeEpochTest(unittest.TestCase):
    """Cover checkpoint position and OneCycle learning-rate alignment.

    覆盖权重位置和 OneCycle 学习率对齐。
    """

    def test_only_final_epoch_runs(self) -> None:
        """Epoch eight resumes at nine and saves nine.

        第八轮权重只续跑并保存第九轮。
        """
        fake = _FakeTrainProc()
        TrainProc._TrainProc__preparation_proc(fake)
        TrainProc._TrainProc__training_loop(fake)
        self.assertEqual(fake.epochs, [9])
        self.assertEqual(fake._graph.aligned_epoch, 9)

    def test_wrong_checkpoint_epoch_is_rejected(self) -> None:
        """A stale checkpoint cannot skip training epochs.

        旧权重不能跳过尚未完成的训练 epoch。
        """
        fake = _FakeTrainProc(saved_epoch=7)
        with self.assertRaisesRegex(ValueError, 'does not precede'):
            TrainProc._TrainProc__preparation_proc(fake)

    def test_onecycle_lr_matches_saved_epoch(self) -> None:
        """Recreated schedule must agree with the optimizer's saved LR.

        重建的调度学习率必须与已保存优化器一致。
        """
        parameter = torch.nn.Parameter(torch.zeros(()))
        optimizer = torch.optim.AdamW([parameter], lr=1e-5)
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer, max_lr=1e-5, total_steps=10, pct_start=0.2)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', UserWarning)
            scheduler.step(9)
        saved_lr = optimizer.param_groups[0]['lr']

        parameter2 = torch.nn.Parameter(torch.zeros(()))
        optimizer2 = torch.optim.AdamW([parameter2], lr=1e-5)
        scheduler2 = torch.optim.lr_scheduler.OneCycleLR(
            optimizer2, max_lr=1e-5, total_steps=10, pct_start=0.2)
        optimizer2.param_groups[0]['lr'] = saved_lr
        fake = SimpleNamespace(_sch=[scheduler2], _opt=[optimizer2])
        MetaOps.align_resume_scheduler(fake, 9)
        self.assertEqual(scheduler2.last_epoch, 9)
        self.assertEqual(optimizer2.param_groups[0]['lr'], saved_lr)

        optimizer2.param_groups[0]['lr'] = 1e-3
        with self.assertRaisesRegex(ValueError, 'differs'):
            MetaOps.align_resume_scheduler(fake, 9)


if __name__ == '__main__':
    unittest.main()
