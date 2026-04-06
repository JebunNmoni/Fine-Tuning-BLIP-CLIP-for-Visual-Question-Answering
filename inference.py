#!/usr/bin/env python3
"""
inference.py
============
Standalone VQA inference script.

Modes
-----
  Single image + question  →  one prediction
  Batch CSV                →  predictions for every row
  Dataset eval split       →  evaluate on the full eval set

Usage
-----
  # Single image
  python inference.py \\
      --model blip \\
      --image dataset/images/image100.png \\
      --question "how many chairs are in the image"

  # Batch CSV  (columns: image_id, question, [answer])
  python inference.py \\
      --model clip \\
      --csv my_questions.csv \\
      --output outputs/my_predictions.csv

  # Full eval set
  python inference.py \\
      --model blip \\
      --eval_split \\
      --output outputs/blip_eval_full.csv
"""

import argparse, csv, json, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from dataset_processor import DatasetProcessor
from vqa_models        import VQASample, VQAPrediction
from vqa_manager       import VQAManager
from evaluator         import Evaluator, EvalResult, normalize


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="VQA Inference",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--model",       default="blip", choices=["blip","clip"])
    p.add_argument("--data_dir",    default="dataset")
    p.add_argument("--checkpoint",  default=None,
                   help="Path to checkpoint JSON (optional)")
    # Single-image mode
    p.add_argument("--image",       default=None, help="Path to image file")
    p.add_argument("--question",    default=None, help="Question string")
    # Batch mode
    p.add_argument("--csv",         default=None,
                   help="CSV with columns: image_id, question[, answer]")
    # Eval-split mode
    p.add_argument("--eval_split",  action="store_true",
                   help="Run on the full eval split and print metrics")
    # Output
    p.add_argument("--output",      default="outputs/inference_output.csv")
    p.add_argument("--batch_size",  type=int, default=64)
    p.add_argument("--max_new_tokens", type=int, default=20)
    p.add_argument("--seed",        type=int, default=42)
    return p.parse_args()


def build_manager(args, answer_vocab) -> VQAManager:
    mgr = VQAManager(
        model_type=args.model,
        seed=args.seed,
        checkpoint_dir=f"checkpoints/{args.model}",
        log_db="logs/vqa_experiments.db",
    )
    mgr.load_model(answer_vocab)
    if args.checkpoint:
        mgr.load_checkpoint(args.checkpoint)
    return mgr


def single_image_mode(args, mgr) -> None:
    img_path = Path(args.image)
    if not img_path.exists():
        print(f"Error: image not found: {args.image}")
        return
    sample = VQASample(
        image_id   = img_path.stem,
        question   = args.question,
        image_path = str(img_path),
    )
    t0   = time.perf_counter()
    pred = mgr.predict([sample])[0]
    ms   = (time.perf_counter() - t0) * 1000
    print(f"\n  Image    : {args.image}")
    print(f"  Question : {args.question}")
    print(f"  Answer   : {pred.predicted}")
    print(f"  Latency  : {ms:.1f} ms\n")


def batch_csv_mode(args, mgr) -> None:
    with open(args.csv, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    data_dir = Path(args.data_dir) / "images"
    samples  = []
    for row in rows:
        iid  = row.get("image_id","").strip()
        img  = data_dir / f"{iid}.png"
        samples.append(VQASample(
            image_id   = iid,
            question   = row.get("question","").strip(),
            answer     = row.get("answer","").strip() or None,
            image_path = str(img) if img.exists() else None,
        ))

    all_preds = []
    for start in range(0, len(samples), args.batch_size):
        all_preds.extend(mgr.predict(samples[start:start+args.batch_size]))

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        has_gt = any(s.answer for s in samples)
        cols   = ["image_id","question","predicted_answer","latency_ms"]
        if has_gt:
            cols += ["ground_truth","correct"]
        w.writerow(cols)
        for p in all_preds:
            row_data = [p.image_id, p.question, p.predicted, f"{p.latency_ms:.2f}"]
            if has_gt:
                correct = int(normalize(p.predicted) == normalize(p.ground_truth or ""))
                row_data += [p.ground_truth, correct]
            w.writerow(row_data)

    print(f"\n  Predictions saved → {args.output}")
    if has_gt:
        ev = Evaluator()
        ev.add_batch(
            preds     = [p.predicted       for p in all_preds],
            refs      = [p.ground_truth or "" for p in all_preds],
            questions = [p.question        for p in all_preds],
        )
        r = ev.compute()
        print("\n  Metrics:")
        print(r.summary())


def eval_split_mode(args, mgr, dataset) -> None:
    all_preds = mgr.predict_dataset(dataset, split="eval",
                                    batch_size=args.batch_size)

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["image_id","question","predicted","ground_truth",
                    "correct","latency_ms"])
        for p in all_preds:
            correct = int(normalize(p.predicted) == normalize(p.ground_truth or ""))
            w.writerow([p.image_id, p.question, p.predicted,
                        p.ground_truth, correct, f"{p.latency_ms:.2f}"])

    # Compute metrics
    ev = Evaluator()
    ev.add_batch(
        preds     = [p.predicted       for p in all_preds],
        refs      = [p.ground_truth or "" for p in all_preds],
        questions = [p.question        for p in all_preds],
    )
    r = ev.compute()
    print(f"\n  Predictions ({len(all_preds)}) saved → {args.output}")
    print(f"\n{'='*50}")
    print(f"  Model: {mgr.strategy.model_name}")
    print(f"{'='*50}")
    print(r.summary())

    # Human eval scaffold
    ev.human_eval_csv(
        preds     = [p.predicted       for p in all_preds],
        refs      = [p.ground_truth or "" for p in all_preds],
        questions = [p.question        for p in all_preds],
        image_ids = [p.image_id        for p in all_preds],
        sample_size = 100,
        output_path = args.output.replace(".csv","_human_eval.csv"),
    )


def main() -> None:
    args = parse_args()

    import logging
    logging.basicConfig(level=logging.WARNING,
                        format="%(levelname)s | %(message)s")

    # Load dataset for vocab
    dataset = DatasetProcessor(
        data_dir=args.data_dir, split="eval",
        max_answer_vocab=582, use_answer_space=True,
    ).load()

    mgr = build_manager(args, dataset.answer_vocab)

    if args.image and args.question:
        single_image_mode(args, mgr)
    elif args.csv:
        batch_csv_mode(args, mgr)
    elif args.eval_split:
        eval_split_mode(args, mgr, dataset)
    else:
        print("Specify --image+--question, --csv, or --eval_split")
        print("Run with --help for usage.")


if __name__ == "__main__":
    main()
