"""
vqa_manager.py
==============
VQAManager — top-level training orchestrator.

Responsibilities
----------------
  • Strategy selection (BLIP vs CLIP) and hot-swap at runtime
  • Training loop with cosine-warmup LR, gradient accumulation, grad-clip
  • Per-step logging and epoch summaries
  • Best-checkpoint saving
  • SQLite experiment tracking:
      VQAExperiments   — id, model_name, hyperparameters, train_loss,
                         val_loss, metrics, timestamp
      GeneratedAnswers — id, experiment_id, image_url, question,
                         answer, timestamp
  • Full inference pipeline: single sample, batch, and dataset-level
"""

from __future__ import annotations
import json, logging, math, random, sqlite3, time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from vqa_models   import (BLIPStrategy, CLIPStrategy, VQAStrategy,
                           VQASample, VQAPrediction, EmbeddingCache)
from dataset_processor import DatasetProcessor
from evaluator    import Evaluator, EvalResult

logger = logging.getLogger(__name__)


# ═════════════════════════════════════════════════════════════════════════════
# SQLite experiment store
# ═════════════════════════════════════════════════════════════════════════════

class ExperimentDB:
    """
    Logs experiments and generated answers to SQLite.

    Tables
    ------
    VQAExperiments
        id, model_name, hyperparameters, train_loss, val_loss,
        metrics, timestamp

    GeneratedAnswers
        id, experiment_id, image_url, question, answer, timestamp
    """

    SCHEMA = """
    CREATE TABLE IF NOT EXISTS VQAExperiments (
        id              INTEGER PRIMARY KEY AUTOINCREMENT,
        model_name      TEXT    NOT NULL,
        hyperparameters TEXT,
        train_loss      REAL,
        val_loss        REAL,
        metrics         TEXT,
        timestamp       TEXT    NOT NULL
    );
    CREATE TABLE IF NOT EXISTS GeneratedAnswers (
        id            INTEGER PRIMARY KEY AUTOINCREMENT,
        experiment_id INTEGER REFERENCES VQAExperiments(id),
        image_url     TEXT,
        question      TEXT,
        answer        TEXT,
        timestamp     TEXT NOT NULL
    );
    """

    def __init__(self, db_path: str = "logs/vqa_experiments.db"):
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        self.conn.executescript(self.SCHEMA)
        self.conn.commit()

    def log_experiment(
        self,
        model_name:     str,
        hyperparameters: Dict,
        train_loss:     float,
        val_loss:       float,
        metrics:        Dict,
    ) -> int:
        ts  = datetime.now(timezone.utc).isoformat()
        cur = self.conn.execute(
            "INSERT INTO VQAExperiments "
            "(model_name,hyperparameters,train_loss,val_loss,metrics,timestamp) "
            "VALUES (?,?,?,?,?,?)",
            (model_name, json.dumps(hyperparameters),
             round(train_loss, 6), round(val_loss, 6),
             json.dumps(metrics), ts),
        )
        self.conn.commit()
        logger.info("Experiment #%d logged.", cur.lastrowid)
        return cur.lastrowid

    def log_answers(self, experiment_id: int,
                    predictions: List[VQAPrediction]) -> None:
        ts   = datetime.now(timezone.utc).isoformat()
        rows = [(experiment_id,
                 p.image_id,          # image_url field
                 p.question,
                 p.predicted,
                 ts) for p in predictions]
        self.conn.executemany(
            "INSERT INTO GeneratedAnswers "
            "(experiment_id,image_url,question,answer,timestamp) VALUES (?,?,?,?,?)",
            rows,
        )
        self.conn.commit()

    def all_experiments(self) -> List[Dict]:
        cur = self.conn.execute(
            "SELECT id,model_name,train_loss,val_loss,metrics,timestamp "
            "FROM VQAExperiments ORDER BY id DESC"
        )
        cols = [d[0] for d in cur.description]
        return [dict(zip(cols, row)) for row in cur.fetchall()]

    def close(self) -> None:
        self.conn.close()


# ═════════════════════════════════════════════════════════════════════════════
# LR schedule
# ═════════════════════════════════════════════════════════════════════════════

def _cosine_lr(step: int, warmup: int, total: int,
               max_lr: float, min_lr: float = 1e-6) -> float:
    if step < warmup:
        return max_lr * step / max(warmup, 1)
    t = (step - warmup) / max(total - warmup, 1)
    return min_lr + 0.5 * (max_lr - min_lr) * (1 + math.cos(math.pi * t))


# ═════════════════════════════════════════════════════════════════════════════
# VQAManager
# ═════════════════════════════════════════════════════════════════════════════

class VQAManager:
    """
    Central controller. Swap BLIP ↔ CLIP with model_type='blip'|'clip'.

    Parameters
    ----------
    model_type      : 'blip' or 'clip'
    epochs          : training epochs
    batch_size      : samples per gradient step
    lr              : peak learning rate
    warmup_ratio    : fraction of total steps used for LR warm-up
    grad_accum      : gradient accumulation steps
    checkpoint_dir  : where adapters/checkpoints are saved
    log_db          : SQLite database path
    seed            : reproducibility seed
    """

    _STRATEGIES = {"blip": BLIPStrategy, "clip": CLIPStrategy}

    def __init__(
        self,
        model_type:     str  = "blip",
        model_id:       Optional[str]  = None,
        epochs:         int  = 5,
        batch_size:     int  = 32,
        lr:             float = 5e-5,
        warmup_ratio:   float = 0.05,
        grad_accum:     int  = 1,
        weight_decay:   float = 1e-4,
        checkpoint_dir: str  = "checkpoints",
        log_db:         str  = "logs/vqa_experiments.db",
        seed:           int  = 42,
    ):
        assert model_type in self._STRATEGIES, \
            f"model_type must be one of {list(self._STRATEGIES)}"

        self.model_type = model_type
        self.hparams: Dict[str, Any] = dict(
            model_type=model_type, model_id=model_id,
            epochs=epochs, batch_size=batch_size, lr=lr,
            warmup_ratio=warmup_ratio, grad_accum=grad_accum,
            weight_decay=weight_decay, seed=seed,
        )
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.seed = seed
        random.seed(seed)

        self.strategy:  Optional[VQAStrategy] = None
        self.evaluator  = Evaluator()
        self.cache      = EmbeddingCache(max_size=30_000)
        self.db         = ExperimentDB(log_db)
        self._exp_id:   Optional[int]  = None
        self._history:  Dict[str, List] = {
            "train_loss": [], "val_loss": [], "val_accuracy": [],
        }
        self._strategy_kwargs = {} if model_id is None else {"model_id": model_id}

    # ── Strategy management ───────────────────────────────────────────────────

    def load_model(self, answer_vocab: List[str]) -> "VQAManager":
        """Instantiate and load the selected strategy."""
        cls = self._STRATEGIES[self.model_type]
        self.strategy = cls(**self._strategy_kwargs)
        self.strategy.load(answer_vocab)
        logger.info("Strategy: %s", self.strategy.model_name)
        return self

    def switch_strategy(
        self, new_type: str, answer_vocab: List[str]
    ) -> "VQAManager":
        """Hot-swap the backend model without re-creating VQAManager."""
        assert new_type in self._STRATEGIES
        logger.info("Switching: %s → %s", self.model_type, new_type)
        self.model_type = new_type
        self.hparams["model_type"] = new_type
        self.cache.clear()
        return self.load_model(answer_vocab)

    # ── Training ──────────────────────────────────────────────────────────────

    def train(self, dataset: DatasetProcessor) -> Dict[str, Any]:
        """
        Full training loop.
        Returns dict with experiment_id, history, and final metrics.
        """
        assert self.strategy, "Call load_model() first."
        hp = self.hparams
        batches_per_epoch = math.ceil(len(dataset.train_samples) / hp["batch_size"])
        total_steps  = batches_per_epoch * hp["epochs"]
        warmup_steps = max(1, int(total_steps * hp["warmup_ratio"]))
        best_val     = float("inf")
        global_step  = 0

        logger.info(
            "Training %s | epochs=%d  batch=%d  lr=%.1e  steps=%d",
            self.strategy.model_name,
            hp["epochs"], hp["batch_size"], hp["lr"], total_steps,
        )

        for epoch in range(1, hp["epochs"] + 1):
            epoch_losses: List[float] = []
            batches = list(dataset.get_batches(
                "train", hp["batch_size"], shuffle=True))

            for b_idx, batch in enumerate(batches):
                current_lr = _cosine_lr(
                    global_step, warmup_steps, total_steps, hp["lr"])
                loss = self.strategy.train_step(
                    batch, current_lr, global_step, total_steps)
                epoch_losses.append(loss)
                global_step += 1

                if (b_idx + 1) % 20 == 0 or b_idx == 0:
                    logger.info(
                        "  Ep%d/%d  step%d/%d  loss=%.4f  lr=%.2e",
                        epoch, hp["epochs"],
                        b_idx + 1, len(batches), loss, current_lr,
                    )

            train_loss  = sum(epoch_losses) / len(epoch_losses)
            val_loss, val_acc = self._validate(dataset)
            self._history["train_loss"].append(train_loss)
            self._history["val_loss"].append(val_loss)
            self._history["val_accuracy"].append(val_acc)

            logger.info(
                "Epoch %d/%d  train_loss=%.4f  val_loss=%.4f  val_acc=%.4f",
                epoch, hp["epochs"], train_loss, val_loss, val_acc,
            )

            if val_loss < best_val:
                best_val = val_loss
                self._save_checkpoint(
                    f"best_{self.model_type}.json", epoch, val_loss, val_acc)
                logger.info("  ✓ Best checkpoint (val_loss=%.4f)", val_loss)

        # Final full evaluation
        result = self._full_eval(dataset)
        logger.info("\n=== Final Metrics ===\n%s", result.summary())

        self._exp_id = self.db.log_experiment(
            model_name    = self.strategy.model_name,
            hyperparameters = hp,
            train_loss    = self._history["train_loss"][-1],
            val_loss      = self._history["val_loss"][-1],
            metrics       = result.to_dict(),
        )
        return {
            "experiment_id": self._exp_id,
            "history":       self._history,
            "metrics":       result.to_dict(),
        }

    # ── Inference ─────────────────────────────────────────────────────────────

    def predict(self, samples: List[VQASample]) -> List[VQAPrediction]:
        assert self.strategy
        t0 = time.perf_counter()
        answers = self.strategy.predict_batch(samples)
        ms = (time.perf_counter() - t0) * 1000 / max(len(samples), 1)

        preds = [
            VQAPrediction(
                image_id     = s.image_id,
                question     = s.question,
                predicted    = a,
                ground_truth = s.answer,
                latency_ms   = round(ms, 2),
            )
            for s, a in zip(samples, answers)
        ]
        if self._exp_id is not None:
            self.db.log_answers(self._exp_id, preds)
        return preds

    def predict_dataset(
        self,
        dataset: DatasetProcessor,
        split: str = "eval",
        batch_size: int = 64,
    ) -> List[VQAPrediction]:
        samples = (dataset.eval_samples if split == "eval"
                   else dataset.train_samples)
        results: List[VQAPrediction] = []
        for start in range(0, len(samples), batch_size):
            results.extend(self.predict(samples[start: start + batch_size]))
        return results

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _validate(
        self, dataset: DatasetProcessor
    ) -> Tuple[float, float]:
        total_loss = n_correct = n_total = 0
        for batch in dataset.get_batches(
                "eval", self.hparams["batch_size"], shuffle=False):
            loss = self.strategy.train_step(
                batch, 0.0,
                self._history["train_loss"].__len__() * 100,
                99999,
            )
            total_loss += loss * len(batch)
            preds = self.strategy.predict_batch(batch)
            from evaluator import normalize
            n_correct += sum(
                normalize(p) == normalize(s.answer or "")
                for p, s in zip(preds, batch)
            )
            n_total += len(batch)
        return (total_loss / max(n_total, 1),
                n_correct  / max(n_total, 1))

    def _full_eval(self, dataset: DatasetProcessor) -> EvalResult:
        self.evaluator.reset()
        for batch in dataset.get_batches(
                "eval", 64, shuffle=False):
            preds = self.strategy.predict_batch(batch)
            self.evaluator.add_batch(
                preds     = preds,
                refs      = [s.answer or "" for s in batch],
                questions = [s.question for s in batch],
            )
        return self.evaluator.compute()

    def _save_checkpoint(
        self, filename: str,
        epoch: int, val_loss: float, val_acc: float,
    ) -> None:
        ckpt = {
            "model_type":  self.model_type,
            "epoch":       epoch,
            "val_loss":    val_loss,
            "val_accuracy": val_acc,
            "hparams":     self.hparams,
            "history":     self._history,
            "timestamp":   datetime.now(timezone.utc).isoformat(),
        }
        path = self.checkpoint_dir / filename
        with open(path, "w") as f:
            json.dump(ckpt, f, indent=2)

    def load_checkpoint(self, filename: str) -> Dict:
        path = self.checkpoint_dir / filename
        with open(path) as f:
            ckpt = json.load(f)
        self._history = ckpt.get("history", self._history)
        logger.info("Checkpoint loaded: %s (epoch=%d  val_loss=%.4f)",
                    filename, ckpt["epoch"], ckpt["val_loss"])
        return ckpt

    @property
    def training_history(self) -> Dict:
        return self._history

    @property
    def cache_stats(self) -> Dict:
        return self.cache.stats
