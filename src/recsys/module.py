"""LightningModule: SASRec + any loss from losses.py, evaluation from metrics.py."""

from __future__ import annotations

import lightning as L
import numpy as np
import torch

from recsys.config import TrainConfig
from recsys.data.splits import SplitData
from recsys.losses import SequenceLoss
from recsys.metrics import Evaluator, ndcg_from_ranks
from recsys.models import SASRec

VAL_KS = (1, 5, 10, 20, 50, 100)


class SeqRecModule(L.LightningModule):
    def __init__(self, cfg: TrainConfig, data: SplitData):
        super().__init__()
        self.cfg, self.data = cfg, data
        m = cfg.model
        self.model = SASRec(data.n_items, cfg.data.max_len, m.dim, m.blocks, m.heads, m.dropout, m.tie_embeddings, m.init_std)
        self.loss_fn = SequenceLoss(cfg.loss, data.n_items, data.pop)
        self.prob = "sigmoid" if cfg.loss.objective == "bce" else "softmax"
        self.val_history: list[float] = []
        self.val_per_user: list[np.ndarray] = []
        self.test_per_epoch: list[float] = []
        self.best_epoch, self.best_val = -1, -float("inf")
        self.test_output: tuple[dict, dict, np.ndarray] | None = None
        self._ev: dict[int, Evaluator] = {}

    # bookkeeping survives a resume from last.ckpt (interrupted run); not restored when test() loads best.ckpt
    _STATE = ("val_history", "val_per_user", "test_per_epoch", "best_epoch", "best_val")

    def on_save_checkpoint(self, checkpoint: dict) -> None:
        st = {k: getattr(self, k) for k in self._STATE}
        st["val_per_user"] = [torch.from_numpy(np.asarray(a)) for a in self.val_per_user]  # weights_only-safe
        st["best_val"], st["best_epoch"] = float(self.best_val), int(self.best_epoch)
        st["val_history"], st["test_per_epoch"] = [float(v) for v in self.val_history], [float(v) for v in self.test_per_epoch]
        checkpoint["recsys_state"] = st

    def on_load_checkpoint(self, checkpoint: dict) -> None:
        st = checkpoint.get("recsys_state")
        try:
            fitting = self.trainer.state.fn == "fit"
        except RuntimeError:  # not attached to a trainer
            fitting = False
        if st and fitting:
            for k, v in st.items():
                setattr(self, k, v)
            self.val_per_user = [t.numpy() for t in st["val_per_user"]]

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.cfg.optim.lr)

    # ------------------------------------------------------------------ training
    def training_step(self, batch, batch_idx):
        inp, tgt = batch
        h = self.model(inp)
        mask = inp != 0
        loss, logs = self.loss_fn(h[mask], tgt[mask], self.model.output_embeddings)
        bs = inp.shape[0]
        self.log("train/loss", loss, on_step=True, on_epoch=True, batch_size=bs)
        for k, v in logs.items():
            self.log(f"train/{k}", v, on_step=False, on_epoch=True, batch_size=bs)
        return loss

    # ------------------------------------------------------------------ evaluation
    def scores(self, inp: torch.Tensor) -> torch.Tensor:
        h = self.model.last_hidden(inp)
        with torch.autocast(device_type=self.device.type, enabled=False):
            s = h.float() @ self.model.output_embeddings.float().T  # fp32: no artificial ties
        s[:, 0] = float("-inf")
        return s

    def _examples(self, which: str):
        ex = self.data.val if which == "val" else self.data.test
        n = self.cfg.optim.limit_eval_examples
        return ex.subset(np.arange(min(n, len(ex)))) if n > 0 else ex

    def on_validation_epoch_start(self):
        self._ev = {0: Evaluator(self.data, self._examples("val"), full=False, device=self.device)}
        if self.cfg.log.save_val_per_user:
            self._ev[1] = Evaluator(self.data, self._examples("test"), full=False, device=self.device)

    def validation_step(self, batch, batch_idx, dataloader_idx: int = 0):
        s = self.scores(batch["input"])
        self._ev[dataloader_idx].update(s, batch["idx"], batch["hist_b"], batch["hist_i"], batch["target"])

    def on_validation_epoch_end(self):
        ev = self._ev[0]
        r = ev.ranks
        ndcg = ndcg_from_ranks(r, 10)
        val = float(np.nanmean(ndcg))
        self.log("val/ndcg@10", val, prog_bar=True)
        for k in VAL_KS:  # rank-based metrics are free once the ranks are known
            if k != 10:
                self.log(f"val/ndcg@{k}", float(np.nanmean(ndcg_from_ranks(r, k))))
            self.log(f"val/hr@{k}", float(np.nanmean(r <= k)))
        self.log("val/mrr", float(np.nanmean(1.0 / r)))
        self.log("val/median_rank", float(np.nanmedian(r)))
        if not self.trainer.sanity_checking:
            self.val_history.append(val)
            if val > self.best_val:
                self.best_val, self.best_epoch = val, self.current_epoch
            if self.cfg.log.save_val_per_user:
                self.val_per_user.append(ndcg.astype(np.float16))
                t = float(np.nanmean(ndcg_from_ranks(self._ev[1].ranks, 10)))
                self.test_per_epoch.append(t)

    def on_test_epoch_start(self):
        self._ev = {0: Evaluator(self.data, self._examples("test"), full=True, prob=self.prob, device=self.device)}

    def test_step(self, batch, batch_idx):
        s = self.scores(batch["input"])
        self._ev[0].update(s, batch["idx"], batch["hist_b"], batch["hist_i"], batch["target"])

    def on_test_epoch_end(self):
        ev = self._ev[0]
        metrics, curves = ev.compute("test/")
        self.test_output = (metrics, curves, ev.ranks)
        # also into the history, so W&B panels are not empty
        for k, v in metrics.items():
            if isinstance(v, (int, float, np.floating, np.integer)) and np.isfinite(v):
                self.log(k, float(v))
