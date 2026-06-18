# %%
import math
import random

# %%
# -----------------------------------------------------------
# SPHERE FUNCTION  (De Jong's function 1)
# f(x) = sum(x_i^2),  -5.12 <= x_i <= 5.12
# Global minimum: f(x*) = 0,  x* = (0, ..., 0)
# -----------------------------------------------------------

def sphere_function(individual):
    """Sphere function – minimisation. Global optimum = 0 at origin."""
    return sum(x ** 2 for x in individual)

# %%
# -----------------------------------------------------------
# RASTRIGIN FUNCTION  (function 6 from lab sheet)
# f(x) = 10*n + sum(x_i^2 - 10*cos(2*pi*x_i)),  -5.12 <= x_i <= 5.12
# Global minimum: f(x*) = 0,  x* = (0, ..., 0)
# -----------------------------------------------------------

def rastrigin_function(individual):
    """Rastrigin function – minimisation. Highly multimodal."""
    n = len(individual)
    return 10 * n + sum(x ** 2 - 10 * math.cos(2 * math.pi * x) for x in individual)

# %%
# -----------------------------------------------------------
# INITIALISATION
# -----------------------------------------------------------

def initialize_population_continuous(pop_size, n_dim, lower, upper):
    """Creates a population of random real-valued vectors."""
    return [
        [random.uniform(lower, upper) for _ in range(n_dim)]
        for _ in range(pop_size)
    ]

# %%
# -----------------------------------------------------------
# SELECTION  –  Tournament (k = 3)
# -----------------------------------------------------------

def tournament_selection_continuous(scored_population, k=3):
    """
    Tournament selection: pick k random individuals, return the best.
    k=3 gives moderate selection pressure.
    """
    selection = random.sample(scored_population, k)
    selection.sort(key=lambda x: x[1])   # ascending – minimise
    return selection[0][0]

# %%
# -----------------------------------------------------------
# CROSSOVER
# -----------------------------------------------------------

def crossover_arithmetic(p1, p2, alpha=0.5):
    """
    Arithmetic (blend) crossover.
    offspring = alpha * p1 + (1 - alpha) * p2  and vice-versa.
    alpha is drawn randomly each call for extra diversity.
    """
    a = random.random()
    off1 = [a * g1 + (1 - a) * g2 for g1, g2 in zip(p1, p2)]
    off2 = [(1 - a) * g1 + a * g2 for g1, g2 in zip(p1, p2)]
    return off1, off2

def crossover_blx_alpha(p1, p2, alpha=0.5):
    """
    BLX-α crossover (Blend Crossover).
    Samples offspring genes uniformly from [min - α*d, max + α*d]
    where d = |p1_i - p2_i|.  Allows exploration beyond parent range.
    """
    off1, off2 = [], []
    for g1, g2 in zip(p1, p2):
        d = abs(g1 - g2)
        lo = min(g1, g2) - alpha * d
        hi = max(g1, g2) + alpha * d
        off1.append(random.uniform(lo, hi))
        off2.append(random.uniform(lo, hi))
    return off1, off2

# %%
# -----------------------------------------------------------
# MUTATION
# -----------------------------------------------------------

def mutate_gaussian(individual, mutation_rate, sigma, lower, upper):
    """
    Gaussian mutation: adds N(0, sigma) noise to each gene
    with probability mutation_rate.  Clamps values to [lower, upper].
    """
    return [
        max(lower, min(upper, gene + random.gauss(0, sigma)))
        if random.random() < mutation_rate else gene
        for gene in individual
    ]

def mutate_uniform(individual, mutation_rate, lower, upper):
    """
    Uniform mutation: resets a gene to a random value in [lower, upper]
    with probability mutation_rate.
    """
    return [
        random.uniform(lower, upper)
        if random.random() < mutation_rate else gene
        for gene in individual
    ]

# %%
# -----------------------------------------------------------
# MAIN EVOLUTIONARY ALGORITHM  (continuous)
# -----------------------------------------------------------

def evolutionary_algorithm_continuous(
    fitness_fn,
    n_dim,
    lower,
    upper,
    pop_size,
    generations,
    mut_rate,
    mut_type="gaussian",
    cross_type="arithmetic",
    sigma=0.5,
):
    """
    Generic EA for continuous minimisation.

    Parameters
    ----------
    fitness_fn   : callable – objective to minimise
    n_dim        : int      – number of dimensions
    lower/upper  : float    – search space bounds
    pop_size     : int      – population size
    generations  : int      – number of generations
    mut_rate     : float    – per-gene mutation probability
    mut_type     : str      – 'gaussian' or 'uniform'
    cross_type   : str      – 'arithmetic' or 'blx'
    sigma        : float    – std-dev for Gaussian mutation
    """

    population = initialize_population_continuous(pop_size, n_dim, lower, upper)
    best_overall_val = float('inf')
    best_ind = None

    for gen in range(generations):
        scored = [(ind, fitness_fn(ind)) for ind in population]
        scored.sort(key=lambda x: x[1])

        if scored[0][1] < best_overall_val:
            best_overall_val = scored[0][1]
            best_ind = scored[0][0][:]

        # Elitism: keep best individual
        new_gen = [scored[0][0][:]]

        while len(new_gen) < pop_size:
            p1 = tournament_selection_continuous(scored)
            p2 = tournament_selection_continuous(scored)

            if cross_type == "arithmetic":
                off1, off2 = crossover_arithmetic(p1, p2)
            else:
                off1, off2 = crossover_blx_alpha(p1, p2)

            if mut_type == "gaussian":
                off1 = mutate_gaussian(off1, mut_rate, sigma, lower, upper)
                off2 = mutate_gaussian(off2, mut_rate, sigma, lower, upper)
            else:
                off1 = mutate_uniform(off1, mut_rate, lower, upper)
                off2 = mutate_uniform(off2, mut_rate, lower, upper)

            new_gen.append(off1)
            if len(new_gen) < pop_size:
                new_gen.append(off2)

        population = new_gen

    return best_overall_val, best_ind

# %%
# -----------------------------------------------------------
# EXPERIMENT RUNNER
# -----------------------------------------------------------

def run_evolutionary_continuous(
    runs,
    functions,
    n_dim,
    pop_sizes,
    generations_list,
    mutation_rates,
    crossover_types,
    mutation_types,
):
    """
    Runs experiments for all parameter combinations and writes results to file.

    Parameters
    ----------
    runs           : int   – number of repetitions per configuration
    functions      : list  – list of (name, fn, lower, upper) tuples
    n_dim          : int   – problem dimensionality
    pop_sizes      : list  – population sizes to test
    generations_list: list – generation counts to test
    mutation_rates : list  – mutation probabilities to test
    crossover_types: list  – crossover operators to test
    mutation_types : list  – mutation operators to test
    """

    with open("evolutionary_continuous_results.txt", "w") as f:

        f.write(f"Evolutionary Algorithm – Continuous Optimisation Results\n")
        f.write(f"Number of runs per configuration: {runs}\n")
        f.write(f"Number of dimensions: {n_dim}\n\n")

        for fn_name, fitness_fn, lower, upper in functions:

            f.write(f"Function: {fn_name}  (bounds: [{lower}, {upper}])\n")
            f.write("=" * 60 + "\n")

            for pop_size in pop_sizes:
                for generations in generations_list:
                    for mut_rate in mutation_rates:
                        for cross_type in crossover_types:
                            for mut_type in mutation_types:

                                label = (
                                    f"Population={pop_size}, Generations={generations}, "
                                    f"Mutation Rate={mut_rate}, Crossover={cross_type}, "
                                    f"Mutation={mut_type}"
                                )
                                f.write(label + "\n")
                                f.write("-" * 60 + "\n")

                                values = []
                                for _ in range(runs):
                                    best_val, _ = evolutionary_algorithm_continuous(
                                        fitness_fn=fitness_fn,
                                        n_dim=n_dim,
                                        lower=lower,
                                        upper=upper,
                                        pop_size=pop_size,
                                        generations=generations,
                                        mut_rate=mut_rate,
                                        mut_type=mut_type,
                                        cross_type=cross_type,
                                    )
                                    values.append(best_val)

                                f.write(f"Best value:    {min(values):.6f}\n")
                                f.write(f"Worst value:   {max(values):.6f}\n")
                                f.write(f"Average value: {sum(values)/len(values):.6f}\n")
                                f.write("=" * 60 + "\n\n")

# %%
# -----------------------------------------------------------
# RUN
# -----------------------------------------------------------

run_evolutionary_continuous(
    runs=3,
    functions=[
        ("Sphere Function",   sphere_function,   -5.12, 5.12),
        ("Rastrigin Function", rastrigin_function, -5.12, 5.12),
    ],
    n_dim=10,
    pop_sizes=[50, 100],
    generations_list=[200, 500],
    mutation_rates=[0.1, 0.3],
    crossover_types=["arithmetic", "blx"],
    mutation_types=["gaussian", "uniform"],
)

print("Done! Results written to evolutionary_continuous_results.txt")
