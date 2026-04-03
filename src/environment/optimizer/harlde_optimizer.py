import numpy as np
from .learnable_optimizer import Learnable_Optimizer


class HARLDE_Optimizer(Learnable_Optimizer):
    """
    # Introduction
    HA-RLDE (Hybrid-Action RL-DE) is an adaptive Differential Evolution method
    based on hybrid-action-space reinforcement learning. It uses a PPO agent with
    a shared-backbone dual-head actor to jointly select a mutation strategy
    (discrete) and generate F/CR parameters (continuous) at each generation.
    # State Space
    A 12-dimensional lightweight feature vector capturing population diversity,
    convergence progress, and fitness distribution characteristics.
    # Action Space
    Hybrid: discrete branch selects among 5 DE mutation strategies; continuous
    branch produces F in [0.1, 1.0] and CR in [0, 1].
    # Mutation Strategies
    0 - DE/rand/1, 1 - DE/best/1, 2 - DE/current-to-best/1,
    3 - DE/rand/2, 4 - DE/current-to-rand/1
    """

    def __init__(self, config):
        super().__init__(config)
        config.NP = 100
        self.__config = config
        self.__NP = config.NP
        self.__maxFEs = config.maxFEs

        self.__X = None
        self.__cost = None
        self.__X_gbest = None
        self.__c_gbest = None
        self.__dim = None
        self.__gen = 0
        self.__stagnation = 0
        self.__prev_gbest = None
        self.__initial_gbest = None
        self.__improvement_rate = 0.0
        self.__success_rate = 0.0
        self.__prev_diversity = None
        self.__diversity_trend = 0.0

        self.fes = None
        self.cost = None
        self.log_index = None
        self.log_interval = config.log_interval

    def __str__(self):
        return "HARLDE_Optimizer"

    # ------------------------------------------------------------------ #
    #  Population initialisation                                          #
    # ------------------------------------------------------------------ #
    def init_population(self, problem):
        self.__dim = problem.dim
        self.__X = self.rng.uniform(problem.lb, problem.ub, (self.__NP, self.__dim))

        if problem.optimum is None:
            self.__cost = problem.eval(self.__X)
        else:
            self.__cost = problem.eval(self.__X) - problem.optimum

        self.fes = self.__NP
        self.__gen = 0
        self.__stagnation = 0

        best_idx = int(np.argmin(self.__cost))
        self.__X_gbest = self.__X[best_idx].copy()
        self.__c_gbest = float(self.__cost[best_idx])
        self.__prev_gbest = self.__c_gbest
        self.__initial_gbest = self.__c_gbest

        self.__improvement_rate = 0.0
        self.__success_rate = 0.0
        self.__prev_diversity = float(np.mean(np.var(self.__X, axis=0)))
        self.__diversity_trend = 0.0

        self.log_index = 1
        self.cost = [self.__c_gbest]

        if self.__config.full_meta_data:
            self.meta_X = [self.__X.copy()]
            self.meta_Cost = [self.__cost.copy()]

        return self.__get_state(problem)

    # ------------------------------------------------------------------ #
    #  12-D state feature vector                                          #
    # ------------------------------------------------------------------ #
    def __get_state(self, problem):
        cost = self.__cost
        X = self.__X
        NP = self.__NP

        gbest = self.__c_gbest
        gworst = float(np.max(cost))
        cost_range = gworst - gbest + 1e-8
        cost_mean = float(np.mean(cost))
        cost_std = float(np.std(cost))
        search_range = float(np.mean(problem.ub - problem.lb)) + 1e-8

        # 1. FEs progress ratio [0, 1]
        fes_ratio = self.fes / self.__maxFEs

        # 2. Normalised population variance [0, ~1]
        pop_var = float(np.mean(np.var(X, axis=0)))
        pop_var_norm = np.clip(pop_var / (search_range ** 2 + 1e-8), 0.0, 1.0)

        # 3. Mean pairwise distance (sub-sampled) [0, 1]
        k = min(20, NP)
        idx = self.rng.choice(NP, k, replace=False)
        sampled = X[idx]
        diffs = sampled[:, None, :] - sampled[None, :, :]
        dists = np.sqrt(np.sum(diffs ** 2, axis=-1))
        n_pairs = k * (k - 1) / 2.0
        mean_dist_raw = float(np.sum(np.triu(dists, k=1)) / (n_pairs + 1e-8))
        max_dist = np.sqrt(self.__dim) * search_range
        mean_dist = np.clip(mean_dist_raw / (max_dist + 1e-8), 0.0, 1.0)

        # 4. Improvement rate [-1, 1]
        improvement_rate = np.clip(self.__improvement_rate, -1.0, 1.0)

        # 5. Stagnation ratio [0, 1]
        stagnation_ratio = min(self.__stagnation / 100.0, 1.0)

        # 6. Normalised fitness mean [0, 1]
        fitness_mean_norm = np.clip((cost_mean - gbest) / cost_range, 0.0, 1.0)

        # 7. Normalised fitness std [0, 1]
        fitness_std_norm = np.clip(cost_std / cost_range, 0.0, 1.0)

        # 8. Fitness skewness (clipped & scaled to [-1, 1])
        if cost_std > 1e-12:
            skewness = float(np.mean(((cost - cost_mean) / cost_std) ** 3))
            skewness = np.clip(skewness, -3.0, 3.0) / 3.0
        else:
            skewness = 0.0

        # 9. Success rate of last generation [0, 1]
        success_rate = self.__success_rate

        # 10. Fraction of population close to gbest [0, 1]
        close_frac = float(np.mean((cost - gbest) < 0.1 * cost_range))

        # 11. Diversity trend [-1, 1]
        diversity_trend = np.clip(self.__diversity_trend, -1.0, 1.0)

        # 12. Relative progress from initial gbest [-1, 1]
        if abs(self.__initial_gbest) > 1e-12:
            relative_progress = np.clip(
                (self.__initial_gbest - gbest) / (abs(self.__initial_gbest) + 1e-8),
                -1.0, 1.0)
        else:
            relative_progress = 0.0

        state = np.array([
            fes_ratio, pop_var_norm, mean_dist, improvement_rate,
            stagnation_ratio, fitness_mean_norm, fitness_std_norm, skewness,
            success_rate, close_frac, diversity_trend, relative_progress,
        ], dtype=np.float64)

        return state

    # ------------------------------------------------------------------ #
    #  DE operators                                                       #
    # ------------------------------------------------------------------ #
    def _generate_random_indices(self, n_indices):
        NP = self.__NP
        result = np.zeros((n_indices, NP), dtype=int)
        for i in range(NP):
            pool = np.concatenate([np.arange(0, i), np.arange(i + 1, NP)])
            result[:, i] = self.rng.choice(pool, n_indices, replace=False)
        return result

    def _apply_mutation(self, strategy_idx, F):
        X = self.__X

        if strategy_idx == 0:                       # DE/rand/1
            r = self._generate_random_indices(3)
            return X[r[0]] + F * (X[r[1]] - X[r[2]])

        if strategy_idx == 1:                       # DE/best/1
            r = self._generate_random_indices(2)
            return self.__X_gbest[None, :] + F * (X[r[0]] - X[r[1]])

        if strategy_idx == 2:                       # DE/current-to-best/1
            r = self._generate_random_indices(2)
            return X + F * (self.__X_gbest[None, :] - X) + F * (X[r[0]] - X[r[1]])

        if strategy_idx == 3:                       # DE/rand/2
            r = self._generate_random_indices(5)
            return X[r[0]] + F * (X[r[1]] - X[r[2]]) + F * (X[r[3]] - X[r[4]])

        if strategy_idx == 4:                       # DE/current-to-rand/1
            r = self._generate_random_indices(3)
            return X + F * (X[r[0]] - X) + F * (X[r[1]] - X[r[2]])

        raise ValueError(f"Invalid strategy index: {strategy_idx}")

    def _binomial_crossover(self, target, mutant, CR):
        NP, dim = target.shape
        mask = self.rng.rand(NP, dim) < CR
        j_rand = self.rng.randint(0, dim, NP)
        mask[np.arange(NP), j_rand] = True
        return np.where(mask, mutant, target)

    # ------------------------------------------------------------------ #
    #  Main update (one generation per call)                              #
    # ------------------------------------------------------------------ #
    def update(self, action, problem):
        """
        # Args
        - action (array-like): [strategy_idx, F, CR]
        - problem: optimisation problem instance
        # Returns
        - (next_state, reward, is_done, info)
        """
        strategy_idx = int(np.clip(round(float(action[0])), 0, 4))
        F  = float(np.clip(action[1], 0.1, 1.0))
        CR = float(np.clip(action[2], 0.0, 1.0))

        prev_gbest = self.__c_gbest

        # --- mutation ---
        mutants = self._apply_mutation(strategy_idx, F)
        mutants = np.clip(mutants, problem.lb, problem.ub)

        # --- crossover ---
        trials = self._binomial_crossover(self.__X, mutants, CR)

        # --- evaluation ---
        if problem.optimum is None:
            trial_costs = problem.eval(trials)
        else:
            trial_costs = problem.eval(trials) - problem.optimum
        self.fes += self.__NP

        # --- greedy selection ---
        improved = trial_costs <= self.__cost
        self.__X = np.where(improved[:, None], trials, self.__X)
        self.__cost = np.where(improved, trial_costs, self.__cost)

        self.__success_rate = float(np.mean(improved))

        # --- update gbest ---
        min_idx = int(np.argmin(self.__cost))
        if self.__cost[min_idx] < self.__c_gbest:
            self.__c_gbest = float(self.__cost[min_idx])
            self.__X_gbest = self.__X[min_idx].copy()
            self.__stagnation = 0
        else:
            self.__stagnation += 1

        # --- update tracking statistics ---
        if abs(prev_gbest) > 1e-12:
            self.__improvement_rate = (prev_gbest - self.__c_gbest) / (abs(prev_gbest) + 1e-8)
        else:
            self.__improvement_rate = 0.0 if self.__c_gbest >= prev_gbest else 1.0

        curr_diversity = float(np.mean(np.var(self.__X, axis=0)))
        if self.__prev_diversity is not None and abs(self.__prev_diversity) > 1e-12:
            self.__diversity_trend = (curr_diversity - self.__prev_diversity) / (abs(self.__prev_diversity) + 1e-8)
        else:
            self.__diversity_trend = 0.0
        self.__prev_diversity = curr_diversity

        self.__gen += 1
        self.__prev_gbest = self.__c_gbest

        # --- reward: normalised improvement ---
        reward = (prev_gbest - self.__c_gbest) / (abs(prev_gbest) + 1e-8) if abs(prev_gbest) > 1e-12 else 0.0

        # --- logging ---
        if self.fes >= self.log_index * self.log_interval:
            self.log_index += 1
            self.cost.append(self.__c_gbest)

        if self.__config.full_meta_data:
            self.meta_X.append(self.__X.copy())
            self.meta_Cost.append(self.__cost.copy())

        # --- termination ---
        is_done = self.fes >= self.__maxFEs
        if is_done:
            if len(self.cost) >= self.__config.n_logpoint + 1:
                self.cost[-1] = self.__c_gbest
            else:
                while len(self.cost) < self.__config.n_logpoint + 1:
                    self.cost.append(self.__c_gbest)

        next_state = self.__get_state(problem)
        info = {}
        return next_state, reward, is_done, info
