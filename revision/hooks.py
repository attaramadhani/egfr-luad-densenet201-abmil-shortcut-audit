"""Hooks connecting revision/egfr_revision_training.py to src/train.Exp (P3, P11)."""
from __future__ import annotations

from . import egfr_revision_training as ert

LOSS_MAP = {
    "bce": dict(loss="bce"),
    "cw_bce": dict(loss="wbce"),
    "focal1": dict(loss="focal", gamma=1.0, alpha="none"),
    "focal2": dict(loss="focal", gamma=2.0, alpha="none"),
    "focal5": dict(loss="focal", gamma=5.0, alpha="none"),
}


def to_exp_cfg(exp, cfg: dict) -> dict:
    """Translate egfr_revision_training config dict into Exp.train_model format (D8)."""
    loss_cfg = LOSS_MAP[cfg["loss"]]
    return {
        **exp.base,
        **{k: cfg[k] for k in ("hidden", "attn", "dropout", "lr", "pooling")},
        **loss_cfg,
    }


def make_hooks(exp):
    """Build (train_abmil, predict_abmil, attention_weights) bound to an Exp instance."""

    def train_abmil(train_ids, val_ids, cfg: dict, seed: int, max_epochs: int,
                    early_stopping: bool, fixed_epochs: int | None = None):
        c = to_exp_cfg(exp, cfg)
        prev_max = exp.A.max_epoch
        exp.A.max_epoch = int(max_epochs)
        try:
            if early_stopping:
                model, _, best_ep = exp.train_model(c, list(train_ids), list(val_ids), seed=seed)
            else:
                # D7: pass val_ids=None so train_model trains exactly fixed_epochs without early stopping
                model, _, _ = exp.train_model(
                    c, list(train_ids), None, fixed_epochs=fixed_epochs, seed=seed
                )
                best_ep = int(fixed_epochs)
        finally:
            exp.A.max_epoch = prev_max

        _, probs = exp.predict(model, list(val_ids))
        return model, int(best_ep), dict(zip(val_ids, [float(x) for x in probs]))

    def predict_abmil(model, ids, patch_mask=None):
        _, probs = exp.predict(model, list(ids), patch_mask=patch_mask)
        return dict(zip(ids, [float(x) for x in probs]))

    def attention_weights(model, pid):
        _, _, attns = exp.predict(model, [pid], return_attn=True)
        return attns[pid]

    return train_abmil, predict_abmil, attention_weights


def bind_hooks(exp):
    """Register Exp hooks directly into revision.egfr_revision_training."""
    train_fn, pred_fn, attn_fn = make_hooks(exp)
    ert.register_hooks(train_fn, pred_fn, attn_fn)
    return train_fn, pred_fn, attn_fn
