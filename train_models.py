
"""
train_models.py
===============
Step-by-step training pipeline:
  1. Run Genetic Algorithm to find best hyperparameters
  2. Train image CNN with best params
  3. Train audio LSTM with best params
  4. Save both models

Usage:
  python train_models.py [--skip-ga]   # use --skip-ga to reuse saved GA params
"""

import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import DATA_DIR, MODELS_DIR


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-ga", action="store_true",
                        help="Skip GA and use saved/default hyperparameters")
    args = parser.parse_args()

    os.makedirs(MODELS_DIR, exist_ok=True)

    # ── Step 1: GA Optimization ────────────────────────────────────────────
    from utils.ga_optimizer import run_ga, load_best_params

    if args.skip_ga:
        print("\n[STEP 1] Skipping GA — loading saved params...")
        best_params = load_best_params()
    else:
        print("\n[STEP 1] Running Genetic Algorithm optimization...")
        best_params = run_ga()

    print(f"\n  Best hyperparameters: {best_params}\n")

    # ── Step 2: Train image model ──────────────────────────────────────────
    print("[STEP 2] Training image emotion CNN...")
    from models.image_model import train_image_model, save_image_model

    img_model, img_acc = train_image_model(
        DATA_DIR,
        num_filters=best_params["num_filters"],
        dropout_rate=best_params["dropout_rate"],
        learning_rate=best_params["learning_rate"],
        batch_size=best_params["batch_size"],
        mini=False,
    )

    if img_model:
        save_image_model(img_model)
        print(f"  Image model final val accuracy: {img_acc:.4f}")
    else:
        print("  [SKIP] No FER-2013 data found — image model not trained.")

    # ── Step 3: Train audio model ──────────────────────────────────────────
    print("\n[STEP 3] Training audio emotion LSTM...")
    from models.audio_model import train_audio_model, save_audio_model

    aud_model, aud_acc = train_audio_model(
        DATA_DIR,
        lstm_units=best_params["lstm_units"],
        dropout_rate=best_params["dropout_rate"],
        learning_rate=best_params["learning_rate"],
        batch_size=best_params["batch_size"],
        mini=False,
    )

    if aud_model:
        save_audio_model(aud_model)
        print(f"  Audio model final val accuracy: {aud_acc:.4f}")
    else:
        print("  [SKIP] No RAVDESS data found — audio model not trained.")

    # ── Summary ────────────────────────────────────────────────────────────
    print("\n" + "=" * 50)
    print("  TRAINING COMPLETE")
    print(f"  Image val acc : {img_acc:.4f}" if img_model else "  Image : skipped")
    print(f"  Audio val acc : {aud_acc:.4f}" if aud_model else "  Audio : skipped")
    print("  Models saved in: models/")
    print("=" * 50)
    print("\nNext step: python blockchain/deploy_contract.py")
    print("Then:       python app.py")


if __name__ == "__main__":
    main()