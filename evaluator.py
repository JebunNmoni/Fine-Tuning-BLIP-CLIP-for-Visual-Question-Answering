"""
evaluator.py
============
Evaluator — all VQA metrics plus human evaluation scaffold.

Metrics
-------
  Exact-match accuracy  (VQAv2 normalisation)
  Macro & weighted F1   (per-class precision/recall)
  BLEU-1 / BLEU-2 / BLEU-4  (corpus-level, pure Python)
  Per-question-type accuracy  (color / counting / what-is / where)

Human evaluation
----------------
  Evaluator.human_eval_csv() writes a ready-to-annotate CSV with
  5 rating dimensions: correctness, fluency, relevance, specificity,
  overall quality (1–5 each).
"""

from __future__ import annotations
import csv, logging, math, random, re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


# ── Result container ──────────────────────────────────────────────────────────

@dataclass
class EvalResult:
    accuracy:     float = 0.0
    f1_macro:     float = 0.0
    f1_weighted:  float = 0.0
    bleu1:        float = 0.0
    bleu2:        float = 0.0
    bleu4:        float = 0.0
    num_samples:  int   = 0
    num_correct:  int   = 0
    per_type_acc: Dict[str, float] = field(default_factory=dict)

    def summary(self) -> str:
        lines = [
            f"  Accuracy          : {self.accuracy:.4f}  ({self.num_correct}/{self.num_samples})",
            f"  F1  (macro)       : {self.f1_macro:.4f}",
            f"  F1  (weighted)    : {self.f1_weighted:.4f}",
            f"  BLEU-1            : {self.bleu1:.4f}",
            f"  BLEU-2            : {self.bleu2:.4f}",
            f"  BLEU-4            : {self.bleu4:.4f}",
        ]
        if self.per_type_acc:
            lines.append("  Per-type accuracy :")
            for qt, acc in sorted(self.per_type_acc.items(), key=lambda x: -x[1]):
                lines.append(f"    {qt:<14}  {acc:.4f}")
        return "\n".join(lines)

    def to_dict(self) -> Dict:
        return {
            "accuracy":    round(self.accuracy, 6),
            "f1_macro":    round(self.f1_macro, 6),
            "f1_weighted": round(self.f1_weighted, 6),
            "bleu1":       round(self.bleu1, 6),
            "bleu2":       round(self.bleu2, 6),
            "bleu4":       round(self.bleu4, 6),
            "num_samples": self.num_samples,
            "num_correct": self.num_correct,
        }


# ── VQAv2 text normalisation ──────────────────────────────────────────────────

_ARTICLES  = {"a", "an", "the"}
_PUNCT_RE  = re.compile(r"[^\w\s]")
_CONTR = {"aint":"ain't","arent":"aren't","cant":"can't","couldnt":"couldn't",
          "didnt":"didn't","doesnt":"doesn't","dont":"don't","hadnt":"hadn't",
          "hasnt":"hasn't","havent":"haven't","wouldnt":"wouldn't"}

def normalize(text: str) -> str:
    text = text.lower().strip().replace("_", " ")
    text = _PUNCT_RE.sub(" ", text)
    tokens = [_CONTR.get(t, t) for t in text.split()]
    tokens = [t for t in tokens if t not in _ARTICLES]
    return " ".join(tokens).strip()


# ── BLEU (pure Python, no external deps) ─────────────────────────────────────

def _ngrams(tokens: List[str], n: int) -> Counter:
    return Counter(tuple(tokens[i:i+n]) for i in range(len(tokens)-n+1))

def _corpus_bleu(refs: List[str], hyps: List[str], n: int) -> float:
    total_match = total_pred = 0
    for ref, hyp in zip(refs, hyps):
        rt, ht = ref.split(), hyp.split()
        rc, hc = _ngrams(rt, n), _ngrams(ht, n)
        clipped = {g: min(c, rc[g]) for g, c in hc.items()}
        total_match += sum(clipped.values())
        total_pred  += max(len(ht) - n + 1, 0)
    return total_match / total_pred if total_pred else 0.0


# ── F1 (pure Python) ─────────────────────────────────────────────────────────

def _f1_scores(preds: List[str], refs: List[str]) -> Tuple[float, float]:
    """Returns (macro_f1, weighted_f1) over all unique classes."""
    classes = sorted(set(refs) | set(preds))
    support = Counter(refs)
    tp = defaultdict(int); fp = defaultdict(int); fn = defaultdict(int)
    for p, r in zip(preds, refs):
        if p == r: tp[r] += 1
        else:      fp[p] += 1; fn[r] += 1

    per_f1: Dict[str, float] = {}
    for c in classes:
        pr = tp[c] / (tp[c] + fp[c]) if (tp[c] + fp[c]) else 0.0
        rc = tp[c] / (tp[c] + fn[c]) if (tp[c] + fn[c]) else 0.0
        per_f1[c] = 2*pr*rc/(pr+rc) if (pr+rc) else 0.0

    n = len(refs)
    macro    = sum(per_f1.values()) / len(per_f1) if per_f1 else 0.0
    weighted = sum(per_f1[c]*support[c] for c in classes) / n if n else 0.0
    return macro, weighted


# ── Evaluator class ───────────────────────────────────────────────────────────

class Evaluator:
    """
    Accumulates (prediction, reference) pairs then computes all metrics.

    Usage
    -----
        ev = Evaluator()
        ev.add_batch(preds=["chair","2"], refs=["chair","3"],
                     questions=["what is it?","how many?"])
        result = ev.compute()
        print(result.summary())
    """

    def __init__(self, do_normalize: bool = True):
        self.do_normalize = do_normalize
        self._preds:     List[str] = []
        self._refs:      List[str] = []
        self._questions: List[str] = []

    def reset(self) -> None:
        self._preds.clear(); self._refs.clear(); self._questions.clear()

    def add_batch(
        self,
        preds:     List[str],
        refs:      List[str],
        questions: Optional[List[str]] = None,
    ) -> None:
        assert len(preds) == len(refs)
        norm = normalize if self.do_normalize else (lambda x: x)
        self._preds.extend(norm(p) for p in preds)
        self._refs.extend(norm(r) for r in refs)
        self._questions.extend(questions or [""] * len(preds))

    def compute(self) -> EvalResult:
        if not self._preds:
            return EvalResult()

        preds, refs = self._preds, self._refs
        n       = len(preds)
        correct = [p == r for p, r in zip(preds, refs)]
        acc     = sum(correct) / n
        f1_mac, f1_wt = _f1_scores(preds, refs)
        b1 = _corpus_bleu(refs, preds, 1)
        b2 = _corpus_bleu(refs, preds, 2)
        b4 = _corpus_bleu(refs, preds, 4)

        # per question type
        qt_correct: Dict[str, List[bool]] = defaultdict(list)
        for q, ok in zip(self._questions, correct):
            ql = q.lower()
            if "color" in ql or "colour" in ql:      qt = "color"
            elif "how many" in ql:                   qt = "how-many"
            elif ql.startswith("how"):               qt = "how-other"
            elif ql.startswith("where"):             qt = "where"
            elif ql.startswith("what"):              qt = "what"
            else:                                    qt = "other"
            qt_correct[qt].append(ok)

        per_type = {k: sum(v)/len(v) for k, v in qt_correct.items()}

        return EvalResult(
            accuracy    = acc,
            f1_macro    = f1_mac,
            f1_weighted = f1_wt,
            bleu1       = b1,
            bleu2       = b2,
            bleu4       = b4,
            num_samples = n,
            num_correct = sum(correct),
            per_type_acc = per_type,
        )

    # ── VQAv2 soft accuracy ───────────────────────────────────────────────────

    @staticmethod
    def vqa_soft_accuracy(
        predictions: List[str],
        annotator_answers: List[List[str]],
    ) -> float:
        """
        Official VQAv2 accuracy: min(count_of_agreement / 3, 1.0).
        annotator_answers[i] = list of up to 10 human annotations.
        """
        scores = []
        for pred, humans in zip(predictions, annotator_answers):
            pn = normalize(pred)
            hn = [normalize(h) for h in humans]
            scores.append(min(hn.count(pn) / 3.0, 1.0))
        return sum(scores) / len(scores) if scores else 0.0

    # ── Human eval CSV ────────────────────────────────────────────────────────

    def human_eval_csv(
        self,
        preds:      List[str],
        refs:       List[str],
        questions:  List[str],
        image_ids:  Optional[List[str]] = None,
        sample_size: int = 100,
        output_path: str = "outputs/human_eval.csv",
        seed: int = 42,
    ) -> str:
        """
        Write CSV for human annotation.

        Rating dimensions (1–5 each):
          correctness   — factually correct?
          specificity   — precise or vague?
          relevance     — answers the question?
          fluency       — grammatical / natural?
          overall       — holistic quality

        Returns the output path.
        """
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        rng  = random.Random(seed)
        idxs = rng.sample(range(len(preds)), min(sample_size, len(preds)))
        iids = image_ids or [""] * len(preds)

        with open(output_path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["id", "image_id", "question", "ground_truth",
                        "model_answer",
                        "correctness_1-5", "specificity_1-5",
                        "relevance_1-5", "fluency_1-5", "overall_1-5", "notes"])
            for rank, idx in enumerate(idxs, 1):
                w.writerow([rank, iids[idx], questions[idx],
                            refs[idx], preds[idx],
                            "", "", "", "", "", ""])
        logger.info("Human eval CSV → %s (%d rows)", output_path, len(idxs))
        return output_path
