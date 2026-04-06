"""
dataset_processor.py
====================
DatasetProcessor — loads and preprocesses the VQA dataset.

Dataset layout (from the supplied zip)
---------------------------------------
  dataset/
    data_train.csv          9,974 rows  (question, answer, image_id)
    data_eval.csv           2,494 rows
    data.csv               12,468 rows  (full)
    answer_space.txt          582 answer labels
    images/imageN.png       1,449 RGB images  (560 × 425)
    train_images_list.txt     795 image IDs for train
    test_images_list.txt      654 image IDs for test

Answer handling
---------------
The dataset has 3 answer types:
  1. Plain tokens    e.g. "chair", "2"           → as-is
  2. Underscore      e.g. "garbage_bin"          → as-is (in answer_space)
  3. Comma-separated e.g. "bag,book,paper"        → keep first token (multi-label)

Only the 582 canonical answer_space labels are used for classification.
Multi-label OOV answers are mapped to their first comma-split component.
"""

from __future__ import annotations
import csv, logging, os, random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, List, Optional

from vqa_models import VQASample

logger = logging.getLogger(__name__)


class DatasetProcessor:
    """
    Loads the VQA CSV files and builds typed VQASample objects.

    Parameters
    ----------
    data_dir        : root directory containing the dataset/ subfolder
    split           : 'train' | 'eval' | 'both'
    max_answer_vocab: top-K answers to keep in the closed vocabulary
    use_answer_space: if True, load vocab from answer_space.txt
    seed            : RNG seed for reproducibility
    """

    def __init__(
        self,
        data_dir: str,
        split: str = "both",
        max_answer_vocab: int = 582,
        use_answer_space: bool = True,
        seed: int = 42,
    ):
        self.data_dir = Path(data_dir)
        self.image_dir = self.data_dir / "images"
        self.split = split
        self.max_answer_vocab = max_answer_vocab
        self.use_answer_space = use_answer_space
        self.seed = seed

        self.train_samples: List[VQASample] = []
        self.eval_samples:  List[VQASample] = []
        self.answer_vocab:  List[str] = []
        self._answer2idx:   Dict[str, int] = {}

    # ── Public API ────────────────────────────────────────────────────────────

    def load(self) -> "DatasetProcessor":
        """Load CSVs, build vocabulary, resolve image paths."""
        self._build_vocab()
        if self.split in ("train", "both"):
            self.train_samples = self._load_csv("data_train.csv")
        if self.split in ("eval", "both"):
            self.eval_samples = self._load_csv("data_eval.csv")
        logger.info(
            "Dataset loaded | train=%d eval=%d vocab=%d images=%d",
            len(self.train_samples), len(self.eval_samples),
            len(self.answer_vocab),
            len(set(s.image_id for s in self.train_samples + self.eval_samples)),
        )
        return self

    def get_batches(
        self,
        split: str = "train",
        batch_size: int = 32,
        shuffle: bool = True,
    ) -> Iterator[List[VQASample]]:
        samples = self.train_samples if split == "train" else self.eval_samples
        indices = list(range(len(samples)))
        if shuffle:
            random.Random(self.seed).shuffle(indices)
        for start in range(0, len(indices), batch_size):
            yield [samples[i] for i in indices[start: start + batch_size]]

    def answer_to_idx(self, answer: str) -> int:
        return self._answer2idx.get(self._normalise_answer(answer), 0)

    def idx_to_answer(self, idx: int) -> str:
        return self.answer_vocab[idx] if 0 <= idx < len(self.answer_vocab) else "unknown"

    def in_vocab(self, answer: str) -> bool:
        return self._normalise_answer(answer) in self._answer2idx

    def statistics(self) -> Dict:
        all_s = self.train_samples + self.eval_samples
        q_lens = [len(s.question.split()) for s in all_s]
        a_cntr = Counter(s.answer for s in all_s)
        img_q  = Counter(s.image_id for s in all_s)
        return {
            "total":             len(all_s),
            "train":             len(self.train_samples),
            "eval":              len(self.eval_samples),
            "vocab_size":        len(self.answer_vocab),
            "unique_images":     len(img_q),
            "q_len_mean":        round(sum(q_lens)/max(len(q_lens),1), 2),
            "q_len_max":         max(q_lens, default=0),
            "q_per_img_mean":    round(sum(img_q.values())/max(len(img_q),1), 2),
            "top_answers":       a_cntr.most_common(10),
            "oov_rate":          self._oov_rate(all_s),
        }

    def report(self) -> str:
        s = self.statistics()
        lines = [
            "=" * 56,
            "  DatasetProcessor — VQA Indoor Scene",
            "=" * 56,
            f"  Total samples       : {s['total']:,}",
            f"  Train               : {s['train']:,}",
            f"  Eval                : {s['eval']:,}",
            f"  Answer vocab        : {s['vocab_size']:,}",
            f"  Unique images       : {s['unique_images']:,}",
            f"  Avg Q length (words): {s['q_len_mean']}",
            f"  Avg Q per image     : {s['q_per_img_mean']}",
            f"  OOV answer rate     : {s['oov_rate']:.2%}",
            "",
            "  Top-10 answers:",
        ]
        for ans, cnt in s["top_answers"]:
            lines.append(f"    {ans:<20}  {cnt:>5}")
        lines.append("=" * 56)
        return "\n".join(lines)

    # ── Internal ──────────────────────────────────────────────────────────────

    def _build_vocab(self) -> None:
        if self.use_answer_space:
            apath = self.data_dir / "answer_space.txt"
            if apath.exists():
                with open(apath) as f:
                    vocab = [l.strip() for l in f if l.strip()]
                self.answer_vocab  = vocab[: self.max_answer_vocab]
                self._answer2idx   = {a: i for i, a in enumerate(self.answer_vocab)}
                logger.debug("Vocab from answer_space.txt: %d", len(self.answer_vocab))
                return

        # Fallback: frequency-based from training data
        rows = self._read_raw_csv("data_train.csv")
        counter = Counter(self._normalise_answer(r["answer"]) for r in rows)
        self.answer_vocab = [a for a, _ in counter.most_common(self.max_answer_vocab)]
        self._answer2idx  = {a: i for i, a in enumerate(self.answer_vocab)}
        logger.debug("Vocab from frequency: %d", len(self.answer_vocab))

    def _load_csv(self, filename: str) -> List[VQASample]:
        rows = self._read_raw_csv(filename)
        samples: List[VQASample] = []
        for row in rows:
            img_id  = row["image_id"].strip()
            q       = row["question"].strip()
            answer  = self._normalise_answer(row["answer"].strip())
            img_path = self.image_dir / f"{img_id}.png"
            samples.append(VQASample(
                image_id   = img_id,
                question   = q,
                answer     = answer,
                image_path = str(img_path) if img_path.exists() else None,
            ))
        return samples

    def _read_raw_csv(self, filename: str) -> List[Dict]:
        p = self.data_dir / filename
        with open(p, encoding="utf-8") as f:
            return list(csv.DictReader(f))

    @staticmethod
    def _normalise_answer(answer: str) -> str:
        """
        Normalise an answer token:
        - comma-separated multi-label → keep only first token
        - strip whitespace
        - lowercase
        """
        if "," in answer:
            answer = answer.split(",")[0].strip()
        return answer.strip().lower()

    def _oov_rate(self, samples: List[VQASample]) -> float:
        oov = sum(1 for s in samples if s.answer not in self._answer2idx)
        return oov / max(len(samples), 1)

    # ── Question-type breakdown ───────────────────────────────────────────────

    def question_type_stats(self, split: str = "train") -> Dict[str, int]:
        """
        Categorise questions into semantic types.
        Returns dict: {type_name: count}
        """
        samples = self.train_samples if split == "train" else self.eval_samples
        cats: Dict[str, int] = {
            "color": 0, "counting": 0, "what-is": 0,
            "where": 0, "how-many": 0, "other": 0,
        }
        for s in samples:
            ql = s.question.lower()
            if "color" in ql or "colour" in ql:
                cats["color"] += 1
            elif "how many" in ql:
                cats["how-many"] += 1
            elif ql.startswith("how"):
                cats["counting"] += 1
            elif ql.startswith("where"):
                cats["where"] += 1
            elif ql.startswith("what"):
                cats["what-is"] += 1
            else:
                cats["other"] += 1
        return cats
