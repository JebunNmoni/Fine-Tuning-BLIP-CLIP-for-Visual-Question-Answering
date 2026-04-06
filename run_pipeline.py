#!/usr/bin/env python3
"""
run_pipeline.py — End-to-end VQA pipeline on the Indoor Scene dataset.

Steps
-----
1. Load & preprocess dataset (real images from dataset/images/)
2. Train BLIP strategy  (5 epochs, cosine LR)
3. Evaluate: Accuracy, F1, BLEU; save predictions CSV
4. Switch strategy → CLIP + MLP  (strategy pattern hot-swap)
5. Train & evaluate CLIP
6. Write comparison table, human-eval CSV, artefacts to outputs/

Usage
-----
    python run_pipeline.py                   # BLIP only (default)
    python run_pipeline.py --model both      # BLIP then CLIP
    python run_pipeline.py --model clip --epochs 3
"""

import argparse, csv, json, logging, random, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from dataset_processor import DatasetProcessor
from vqa_models        import VQASample
from vqa_manager       import VQAManager
from evaluator         import Evaluator, normalize

Path("logs").mkdir(exist_ok=True)
Path("outputs").mkdir(exist_ok=True)
Path("checkpoints").mkdir(exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("logs/pipeline.log", mode="w", encoding="utf-8"),
    ],
)
log = logging.getLogger("pipeline")

# ── fixed test prompts ────────────────────────────────────────────────────────
TEST_SAMPLES = [
    VQASample("image1",   "what is on the left side of the white oven",        "garbage_bin"),
    VQASample("image1",   "what is between the two white and black garbage bins","chair"),
    VQASample("image1",   "how many objects are between the fire extinguisher and the white oven","3"),
    VQASample("image10",  "what is the color of the pillow",                    "white"),
    VQASample("image100", "how many chairs are there in the image",             "2"),
    VQASample("image200", "what is on the right side of the door",              "cabinet"),
    VQASample("image300", "which color is the sofa",                            "brown"),
    VQASample("image400", "what is hanging on the wall",                        "photo"),
]


def parse_args():
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--data_dir",   default="dataset")
    p.add_argument("--model",      default="blip", choices=["blip","clip","both"])
    p.add_argument("--epochs",     type=int,   default=5)
    p.add_argument("--batch_size", type=int,   default=32)
    p.add_argument("--lr",         type=float, default=5e-5)
    p.add_argument("--seed",       type=int,   default=42)
    return p.parse_args()


def run_strategy(strategy: str, dataset: DatasetProcessor, args) -> dict:
    log.info("\n%s\nStrategy: %s\n%s", "="*62, strategy.upper(), "="*62)
    mgr = VQAManager(
        model_type=strategy, epochs=args.epochs,
        batch_size=args.batch_size, lr=args.lr, seed=args.seed,
        checkpoint_dir=f"checkpoints/{strategy}",
        log_db="logs/vqa_experiments.db",
    )
    mgr.load_model(dataset.answer_vocab)
    result = mgr.train(dataset)

    # Full eval predictions
    predictions = mgr.predict_dataset(dataset, split="eval")

    # Save predictions CSV (first 500 rows)
    with open(f"outputs/{strategy}_predictions.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["image_id","question","predicted","ground_truth","correct","latency_ms"])
        for p in predictions[:500]:
            correct = int(normalize(p.predicted) == normalize(p.ground_truth or ""))
            w.writerow([p.image_id, p.question, p.predicted,
                        p.ground_truth, correct, p.latency_ms])

    # Human eval CSV
    ev = Evaluator()
    ev.human_eval_csv(
        preds     =[p.predicted for p in predictions],
        refs      =[p.ground_truth or "" for p in predictions],
        questions =[p.question for p in predictions],
        image_ids =[p.image_id for p in predictions],
        sample_size=100,
        output_path=f"outputs/human_eval_{strategy}.csv",
        seed=args.seed,
    )

    # Test-set sample predictions
    for s in TEST_SAMPLES:
        p = Path(args.data_dir) / "images" / f"{s.image_id}.png"
        s.image_path = str(p) if p.exists() else None
    test_preds = mgr.predict(TEST_SAMPLES)
    log.info("── Sample predictions ──")
    for p in test_preds:
        ok = "OK" if normalize(p.predicted) == normalize(p.ground_truth or "") else "--"
        log.info("[%s] img=%-8s  q=%-46s  pred=%-18s  gt=%s",
                 ok, p.image_id, p.question[:46], p.predicted, p.ground_truth)

    return result


def main():
    args = parse_args()
    random.seed(args.seed)

    # Step 1 – dataset
    log.info("="*62 + "\nStep 1 — Dataset preprocessing\n" + "="*62)
    dataset = DatasetProcessor(
        data_dir=args.data_dir, split="both",
        max_answer_vocab=582, use_answer_space=True, seed=args.seed,
    ).load()
    print(dataset.report())
    with open("outputs/answer_vocab.json","w") as f:
        json.dump(dataset.answer_vocab, f, indent=2)
    with open("outputs/question_type_stats.json","w") as f:
        json.dump({"train": dataset.question_type_stats("train"),
                   "eval":  dataset.question_type_stats("eval")}, f, indent=2)

    # Steps 2–5 – train
    strategies = ["blip","clip"] if args.model == "both" else [args.model]
    all_results = {}
    for st in strategies:
        all_results[st] = run_strategy(st, dataset, args)

    # Step 6 – comparison
    log.info("\n" + "="*62 + "\nEVALUATION METRICS TABLE\n" + "="*62)
    hdr = f"{'Model':<20} {'Acc':>8} {'F1-Mac':>8} {'F1-Wt':>8} {'B1':>7} {'B2':>7} {'B4':>7} {'Correct':>10}"
    print(hdr); print("-"*len(hdr))
    for st, res in all_results.items():
        m = res["metrics"]
        print(f"{st:<20} {m['accuracy']:>8.4f} {m['f1_macro']:>8.4f} "
              f"{m['f1_weighted']:>8.4f} {m['bleu1']:>7.4f} "
              f"{m['bleu2']:>7.4f} {m['bleu4']:>7.4f} "
              f"{m['num_correct']:>5}/{m['num_samples']}")

    with open("outputs/metrics_comparison.json","w") as f:
        json.dump({st: r["metrics"] for st,r in all_results.items()}, f, indent=2)
    with open("outputs/training_history.json","w") as f:
        json.dump({st: r["history"] for st,r in all_results.items()}, f, indent=2)

    log.info("All outputs saved → outputs/"); log.info("Pipeline complete ✓")


if __name__ == "__main__":
    main()
