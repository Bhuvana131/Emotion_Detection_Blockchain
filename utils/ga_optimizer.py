
"""
Genetic Algorithm Optimizer
============================
Uses DEAP to evolve hyperparameters for both the image CNN
and audio LSTM simultaneously.

Chromosome structure (5 genes):
  [learning_rate, dropout_rate, num_filters, lstm_units, batch_size_idx]

Fitness = weighted average of val_accuracy on both models (mini training run).
"""

import os, json, random
import numpy as np
from deap import base, creator, tools, algorithms

from config import (GA_POPULATION, GA_GENERATIONS, GA_CROSSOVER,
                    GA_MUTATION, GA_BEST_PARAMS, DATA_DIR, MODELS_DIR)


# ── Gene bounds ────────────────────────────────────────────────────────────

GENE_BOUNDS = {
    # gene index : (min, max, type)   type: 'float' or 'int'
    0: (0.0001, 0.01,  "float"),   # learning_rate
    1: (0.1,    0.5,   "float"),   # dropout_rate
    2: (32,     128,   "int"),     # num_filters (image CNN)
    3: (64,     256,   "int"),     # lstm_units  (audio LSTM)
    4: (0,      2,     "int"),     # batch_size index → [32, 64, 128]
}
BATCH_SIZES = [32, 64, 128]


def decode(individual):
    """Returns a human-readable dict from a raw individual list."""
    return {
        "learning_rate": round(float(individual[0]), 6),
        "dropout_rate":  round(float(individual[1]), 3),
        "num_filters":   int(individual[2]),
        "lstm_units":    int(individual[3]),
        "batch_size":    BATCH_SIZES[int(individual[4])],
    }


# ── DEAP setup ─────────────────────────────────────────────────────────────

def setup_deap():
    # Avoid duplicate class creation on re-import
    if not hasattr(creator, "FitnessMax"):
        creator.create("FitnessMax", base.Fitness, weights=(1.0,))
    if not hasattr(creator, "Individual"):
        creator.create("Individual", list, fitness=creator.FitnessMax)

    toolbox = base.Toolbox()

    def random_gene(idx):
        lo, hi, t = GENE_BOUNDS[idx]
        return random.uniform(lo, hi) if t == "float" else random.randint(lo, hi)

    toolbox.register("individual", tools.initCycle, creator.Individual,
                     [lambda i=i: random_gene(i) for i in range(5)], n=1)
    toolbox.register("population", tools.initRepeat, list, toolbox.individual)

    toolbox.register("evaluate",  evaluate_individual)
    toolbox.register("mate",      tools.cxBlend, alpha=0.4)
    toolbox.register("mutate",    mutate_individual, indpb=0.3)
    toolbox.register("select",    tools.selTournament, tournsize=3)

    return toolbox


# ── Fitness function ───────────────────────────────────────────────────────

def evaluate_individual(individual):
    """
    Trains both models for GA_MINI_EPOCHS and returns combined val accuracy.
    This is the core of the GA — runs fast because mini=True.
    """
    from models.image_model import train_image_model
    from models.audio_model  import train_audio_model

    p = decode(individual)
    print(f"\n[GA] Evaluating: {p}")

    _, img_acc = train_image_model(
        DATA_DIR,
        num_filters=p["num_filters"],
        dropout_rate=p["dropout_rate"],
        learning_rate=p["learning_rate"],
        batch_size=p["batch_size"],
        mini=True,
    )

    _, aud_acc = train_audio_model(
        DATA_DIR,
        lstm_units=p["lstm_units"],
        dropout_rate=p["dropout_rate"],
        learning_rate=p["learning_rate"],
        batch_size=p["batch_size"],
        mini=True,
    )

    # Weighted combined fitness
    fitness = 0.6 * img_acc + 0.4 * aud_acc
    print(f"[GA] img_acc={img_acc:.4f}  aud_acc={aud_acc:.4f}  fitness={fitness:.4f}")
    return (fitness,)


# ── Mutation ───────────────────────────────────────────────────────────────

def mutate_individual(individual, indpb):
    for i in range(len(individual)):
        if random.random() < indpb:
            lo, hi, t = GENE_BOUNDS[i]
            if t == "float":
                noise = random.gauss(0, (hi - lo) * 0.1)
                individual[i] = float(np.clip(individual[i] + noise, lo, hi))
            else:
                individual[i] = random.randint(lo, hi)
    return (individual,)


# ── Main GA run ────────────────────────────────────────────────────────────

def run_ga():
    print("=" * 60)
    print("  GENETIC ALGORITHM OPTIMIZATION")
    print(f"  Population: {GA_POPULATION}  |  Generations: {GA_GENERATIONS}")
    print("=" * 60)

    toolbox = setup_deap()
    pop = toolbox.population(n=GA_POPULATION)

    stats = tools.Statistics(lambda ind: ind.fitness.values)
    stats.register("max",  np.max)
    stats.register("mean", np.mean)
    stats.register("min",  np.min)

    hof = tools.HallOfFame(1)   # keep best individual ever

    pop, log = algorithms.eaSimple(
        pop, toolbox,
        cxpb=GA_CROSSOVER,
        mutpb=GA_MUTATION,
        ngen=GA_GENERATIONS,
        stats=stats,
        halloffame=hof,
        verbose=True,
    )

    best = hof[0]
    best_params = decode(best)
    best_fitness = best.fitness.values[0]

    print("\n" + "=" * 60)
    print("  GA COMPLETE")
    print(f"  Best fitness (combined val acc): {best_fitness:.4f}")
    print(f"  Best params: {best_params}")
    print("=" * 60)

    # Save best params to JSON
    os.makedirs(MODELS_DIR, exist_ok=True)
    result = {"params": best_params, "fitness": best_fitness,
              "log": [str(r) for r in log]}
    with open(GA_BEST_PARAMS, "w") as f:
        json.dump(result, f, indent=2)
    print(f"[GA] Best params saved → {GA_BEST_PARAMS}")

    return best_params


def load_best_params():
    """Load previously saved GA results. Falls back to defaults if not found."""
    if os.path.exists(GA_BEST_PARAMS):
        with open(GA_BEST_PARAMS) as f:
            return json.load(f)["params"]
    print("[GA] No saved params found — using defaults.")
    return {
        "learning_rate": 0.001,
        "dropout_rate":  0.3,
        "num_filters":   64,
        "lstm_units":    128,
        "batch_size":    32,
    }


if __name__ == "__main__":
    run_ga()