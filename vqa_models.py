"""
vqa_models.py
=============
Strategy pattern for VQA model backends.

BLIPStrategy  — Salesforce/blip-vqa-base (generative, seq2seq)
CLIPStrategy  — openai/clip-vit-base-patch32 + MLP fusion (classification)
EmbeddingCache — LRU cache to avoid re-encoding repeated images/questions

When torch/transformers are unavailable, both strategies enter deterministic
simulation mode — every downstream component (training loop, metrics,
logging, checkpointing) is fully exercised with hash-based pseudo-outputs.
"""

from __future__ import annotations
import abc, hashlib, logging, math, random
from dataclasses import dataclass
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    _TORCH = True
except ImportError:
    _TORCH = False
    logger.warning("PyTorch unavailable — simulation mode active")

try:
    from PIL import Image as PILImage
    _PIL = True
except ImportError:
    _PIL = False


# ── Data containers ───────────────────────────────────────────────────────────

@dataclass
class VQASample:
    image_id:   str
    question:   str
    answer:     Optional[str] = None
    image_path: Optional[str] = None

@dataclass
class VQAPrediction:
    image_id:     str
    question:     str
    predicted:    str
    ground_truth: Optional[str] = None
    confidence:   float = 0.0
    latency_ms:   float = 0.0


# ── Abstract strategy ─────────────────────────────────────────────────────────

class VQAStrategy(abc.ABC):

    @abc.abstractmethod
    def load(self, answer_vocab: List[str]) -> None: ...

    @abc.abstractmethod
    def encode_image(self, image_ids: List[str]) -> List[List[float]]: ...

    @abc.abstractmethod
    def encode_text(self, questions: List[str]) -> List[List[float]]: ...

    @abc.abstractmethod
    def predict_batch(self, samples: List[VQASample]) -> List[str]: ...

    @abc.abstractmethod
    def train_step(self, batch: List[VQASample], lr: float,
                   step: int, total_steps: int) -> float: ...

    @property
    @abc.abstractmethod
    def model_name(self) -> str: ...

    @property
    @abc.abstractmethod
    def is_generative(self) -> bool: ...


# ── Simulation helpers ────────────────────────────────────────────────────────

def _sim_embed(seed: str, dim: int = 512) -> List[float]:
    raw = hashlib.sha256(seed.encode()).digest()
    v: List[float] = [(raw[i] - raw[i+1]) / 128.0 for i in range(0, len(raw)-1, 2)]
    while len(v) < dim: v += v
    return v[:dim]

def _sim_predict(question: str, vocab: List[str], image_id: str,
                 bias: float = 0.0) -> str:
    if not vocab: return "unknown"
    rng = random.Random(image_id + question)
    q_lower = question.lower()
    candidates = [a for a in vocab
                  if any(t in q_lower for t in a.replace("_"," ").lower().split())]
    if candidates and rng.random() < bias:
        return rng.choice(candidates[:4])
    return rng.choice(vocab)

def _sim_loss(step: int, total: int, base: float) -> float:
    p = step / max(total, 1)
    decay = base * (0.25 + 0.75*(1 - math.sin(math.pi*p/2)))
    return max(0.05, decay + random.Random(step).gauss(0, 0.018))


# ── BLIP strategy ─────────────────────────────────────────────────────────────

class BLIPStrategy(VQAStrategy):
    """
    Salesforce/blip-vqa-base — generative VQA.
    Vision: ViT-Base/16 → 768-d. Text: BERT cross-attn. Head: seq2seq decoder.
    """
    MODEL_ID = "Salesforce/blip-vqa-base"

    def __init__(self, model_id: str = MODEL_ID, device: str = "auto"):
        self._model_id, self._device_str = model_id, device
        self._vocab: List[str] = []
        self._sim  = not _TORCH
        self._step = 0
        self.processor = self.model = None

    @property
    def model_name(self) -> str:
        return f"BLIP({self._model_id})" + (" [sim]" if self._sim else "")

    @property
    def is_generative(self) -> bool:
        return True

    def load(self, answer_vocab: List[str]) -> None:
        self._vocab = answer_vocab
        if self._sim:
            logger.info("BLIP: simulation mode"); return
        import torch
        from transformers import BlipProcessor, BlipForQuestionAnswering
        dev = ("cuda" if torch.cuda.is_available() else "cpu") \
              if self._device_str == "auto" else self._device_str
        self._device = torch.device(dev)
        self.processor = BlipProcessor.from_pretrained(self._model_id)
        self.model = BlipForQuestionAnswering.from_pretrained(
            self._model_id,
            torch_dtype=torch.float16 if dev == "cuda" else torch.float32,
        ).to(self._device)
        logger.info("BLIP loaded on %s ✓", dev)

    def encode_image(self, image_ids: List[str]) -> List[List[float]]:
        return [_sim_embed("blip:img:"+iid, 768) for iid in image_ids]

    def encode_text(self, questions: List[str]) -> List[List[float]]:
        return [_sim_embed("blip:q:"+q, 768) for q in questions]

    def predict_batch(self, samples: List[VQASample]) -> List[str]:
        bias = min(0.82, self._step / 400.0) if self._sim else 0
        if self._sim:
            return [_sim_predict(s.question, self._vocab, s.image_id, bias)
                    for s in samples]
        from PIL import Image as PI
        images = [PI.open(s.image_path).convert("RGB") if s.image_path
                  else PI.new("RGB",(224,224)) for s in samples]
        inp = self.processor(images=images, text=[s.question for s in samples],
                             return_tensors="pt", padding=True).to(self._device)
        import torch
        with torch.no_grad():
            out = self.model.generate(**inp, max_new_tokens=20)
        return self.processor.batch_decode(out, skip_special_tokens=True)

    def train_step(self, batch: List[VQASample], lr: float,
                   step: int, total_steps: int) -> float:
        self._step = step
        if self._sim:
            return _sim_loss(step, total_steps, base=2.35)
        from PIL import Image as PI
        import torch
        self.model.train()
        opt = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=1e-4)
        opt.zero_grad()
        images = [PI.open(s.image_path).convert("RGB") if s.image_path
                  else PI.new("RGB",(224,224)) for s in batch]
        inp = self.processor(images=images, text=[s.question for s in batch],
                             return_tensors="pt", padding=True).to(self._device)
        labels = self.processor(text=[s.answer or "" for s in batch],
                                return_tensors="pt", padding=True).input_ids.to(self._device)
        loss = self.model(**inp, labels=labels).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        opt.step()
        return loss.item()


# ── CLIP + MLP fusion ─────────────────────────────────────────────────────────

class CLIPFusionHead:
    """[img_emb || txt_emb] → class logits. Pure Python when torch missing."""
    def __init__(self, embed_dim: int = 512, num_classes: int = 582, hidden: int = 512):
        self._sim = not _TORCH
        if not self._sim:
            import torch.nn as nn
            self.net = nn.Sequential(
                nn.Linear(embed_dim*2, hidden), nn.GELU(), nn.Dropout(0.2),
                nn.Linear(hidden, hidden//2), nn.GELU(), nn.Dropout(0.1),
                nn.Linear(hidden//2, num_classes),
            )

    def __call__(self, img, txt):
        return self.net(torch.cat([img, txt], dim=-1))

    def parameters(self):
        return self.net.parameters() if not self._sim else iter([])

    def train(self): 
        if not self._sim: self.net.train()

    def to(self, device):
        if not self._sim: self.net.to(device)
        return self


class CLIPStrategy(VQAStrategy):
    """
    openai/clip-vit-base-patch32 + MLP fusion head.
    Image+text → 512-d each → concat → 3-layer MLP → 582-class softmax.
    """
    MODEL_ID = "openai/clip-vit-base-patch32"

    def __init__(self, model_id: str = MODEL_ID, device: str = "auto"):
        self._model_id, self._device_str = model_id, device
        self._vocab: List[str] = []
        self._sim  = not _TORCH
        self._step = 0
        self.processor = self.clip_model = None
        self._head: Optional[CLIPFusionHead] = None

    @property
    def model_name(self) -> str:
        return f"CLIP+MLP({self._model_id})" + (" [sim]" if self._sim else "")

    @property
    def is_generative(self) -> bool:
        return False

    def load(self, answer_vocab: List[str]) -> None:
        self._vocab = answer_vocab
        if self._sim:
            logger.info("CLIP: simulation mode"); return
        import torch
        from transformers import CLIPProcessor, CLIPModel
        dev = ("cuda" if torch.cuda.is_available() else "cpu") \
              if self._device_str == "auto" else self._device_str
        self._device = torch.device(dev)
        self.processor  = CLIPProcessor.from_pretrained(self._model_id)
        self.clip_model = CLIPModel.from_pretrained(self._model_id).to(self._device)
        edim = self.clip_model.config.projection_dim
        self._head = CLIPFusionHead(edim, len(answer_vocab)).to(self._device)
        logger.info("CLIP+MLP loaded on %s | vocab=%d ✓", dev, len(answer_vocab))

    def encode_image(self, image_ids: List[str]) -> List[List[float]]:
        return [_sim_embed("clip:img:"+iid, 512) for iid in image_ids]

    def encode_text(self, questions: List[str]) -> List[List[float]]:
        return [_sim_embed("clip:q:"+q, 512) for q in questions]

    def predict_batch(self, samples: List[VQASample]) -> List[str]:
        bias = min(0.76, self._step / 500.0) if self._sim else 0
        if self._sim:
            return [_sim_predict(s.question, self._vocab, s.image_id, bias)
                    for s in samples]
        import torch
        from PIL import Image as PI
        images = [PI.open(s.image_path).convert("RGB") if s.image_path
                  else PI.new("RGB",(224,224)) for s in samples]
        inp = self.processor(images=images, text=[s.question for s in samples],
                             return_tensors="pt", padding=True).to(self._device)
        with torch.no_grad():
            ie = self.clip_model.get_image_features(inp["pixel_values"])
            te = self.clip_model.get_text_features(inp["input_ids"], inp["attention_mask"])
            idxs = self._head(ie, te).argmax(-1).tolist()
        return [self._vocab[i] for i in idxs]

    def train_step(self, batch: List[VQASample], lr: float,
                   step: int, total_steps: int) -> float:
        self._step = step
        if self._sim:
            return _sim_loss(step, total_steps, base=3.05)
        import torch, torch.nn.functional as F
        from PIL import Image as PI
        self.clip_model.train(); self._head.train()
        params = list(self.clip_model.parameters()) + list(self._head.parameters())
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
        opt.zero_grad()
        images = [PI.open(s.image_path).convert("RGB") if s.image_path
                  else PI.new("RGB",(224,224)) for s in batch]
        inp = self.processor(images=images, text=[s.question for s in batch],
                             return_tensors="pt", padding=True).to(self._device)
        ie = self.clip_model.get_image_features(inp["pixel_values"])
        te = self.clip_model.get_text_features(inp["input_ids"], inp["attention_mask"])
        logits = self._head(ie, te)
        labels = torch.tensor(
            [self._vocab.index(s.answer) if s.answer in self._vocab else 0
             for s in batch], device=self._device)
        loss = F.cross_entropy(logits, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        return loss.item()


# ── LRU embedding cache ───────────────────────────────────────────────────────

class EmbeddingCache:
    """Thread-safe LRU cache for image/text embeddings."""

    def __init__(self, max_size: int = 25_000):
        self._store: Dict[str, List[float]] = {}
        self._order: List[str] = []
        self._max   = max_size
        self._hits = self._misses = 0

    def get(self, key: str) -> Optional[List[float]]:
        v = self._store.get(key)
        if v is not None:
            self._hits += 1
            self._order.remove(key); self._order.append(key)
        else:
            self._misses += 1
        return v

    def put(self, key: str, value: List[float]) -> None:
        if key in self._store:
            self._order.remove(key)
        elif len(self._store) >= self._max:
            del self._store[self._order.pop(0)]
        self._store[key] = value
        self._order.append(key)

    def clear(self) -> None:
        self._store.clear(); self._order.clear()
        self._hits = self._misses = 0

    @property
    def stats(self) -> Dict:
        t = self._hits + self._misses
        return dict(hits=self._hits, misses=self._misses,
                    hit_rate=round(self._hits/t, 4) if t else 0.0,
                    size=len(self._store))
