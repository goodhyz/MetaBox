import numpy as np
from .learnable_optimizer import Learnable_Optimizer


class AMDE_Optimizer(Learnable_Optimizer):
    """
    # Introduction
    AMDE (Adaptive Multi-strategy DE with Transformer-based Ensemble Learning)
    is a DE framework that assigns per-individual configurations from a
    complete operator pool of 6 mutation strategies × 5 F levels × 5 CR levels
    = 150 discrete configurations.  A Transformer-based PPO agent with
    NeurELA automatic features selects the configuration for every individual
    at each generation.

    The optimizer works in [0, 1] normalised search space for cross-problem
    generalisability (following the RLDE-AFL convention).

    # Mutation Strategies
    0 - DE/rand/1,  1 - DE/best/1,  2 - DE/current-to-best/1,
    3 - DE/rand/2,  4 - DE/current-to-pbest/1,  5 - DE/current-to-rand/1

    # F Levels: [0.1, 0.3, 0.5, 0.7, 0.9]
    # CR Levels: [0.0, 0.25, 0.5, 0.75, 1.0]
    """

    N_STRATEGIES = 6
    F_LEVELS = np.array([0.1, 0.3, 0.5, 0.7, 0.9])
    CR_LEVELS = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    N_CONFIGS = 150                             # 6 × 5 × 5

    def __init__(self, config):
        super().__init__(config)
        config.NP = 100
        self.__config = config
        self.__NP = config.NP
        self.__maxFEs = config.maxFEs

        self.__X = None
        self.__cost = None
        self.__dim = None
        self.__gbest_val = None
        self.__gbest_vec = None
        self.__gbest_idx = None
        self.__init_gbest = None

        self.fes = None
        self.cost = None
        self.log_index = None
        self.log_interval = config.log_interval

    def __str__(self):
        return "AMDE_Optimizer"

    # ------------------------------------------------------------------ #
    #  State observation  (NeurELA-compatible format)                     #
    # ------------------------------------------------------------------ #
    def observe(self):
        """Return [NP, dim+2]:  x (normalised) | fitness | fes_ratio."""
        fes_ratio = self.fes / self.__maxFEs
        return np.column_stack((
            self.__X,
            self.__cost,
            np.full(self.__NP, fes_ratio),
        ))

    # ------------------------------------------------------------------ #
    #  Population initialisation                                          #
    # ------------------------------------------------------------------ #
    def init_population(self, problem):
        self.__dim = problem.dim
        self.__X = self.rng.uniform(0, 1, (self.__NP, self.__dim))

        X_real = self.__X * (problem.ub - problem.lb) + problem.lb
        self.__cost = self._eval(X_real, problem)
        self.fes = self.__NP

        self.__gbest_idx = int(np.argmin(self.__cost))
        self.__gbest_val = float(self.__cost[self.__gbest_idx])
        self.__gbest_vec = self.__X[self.__gbest_idx].copy()
        self.__init_gbest = self.__gbest_val

        self.log_index = 1
        self.cost = [self.__gbest_val]

        if self.__config.full_meta_data:
            self.meta_X = [X_real.copy()]
            self.meta_Cost = [self.__cost.copy()]

        return self.observe()

    # ------------------------------------------------------------------ #
    #  Evaluation helper                                                  #
    # ------------------------------------------------------------------ #
    def _eval(self, X_real, problem):
        if problem.optimum is None:
            return problem.eval(X_real)
        return problem.eval(X_real) - problem.optimum

    # ------------------------------------------------------------------ #
    #  Random-index generation (excluding self)                           #
    # ------------------------------------------------------------------ #
    def _rand_indices(self, indices, n_needed):
        n = len(indices)
        result = np.zeros((n, n_needed), dtype=int)
        for i, idx in enumerate(indices):
            pool = np.concatenate([np.arange(0, idx), np.arange(idx + 1, self.__NP)])
            result[i] = self.rng.choice(pool, n_needed, replace=False)
        return result

    # ------------------------------------------------------------------ #
    #  Per-strategy vectorised mutation                                   #
    # ------------------------------------------------------------------ #
    def _apply_strategy(self, strategy, indices, F_vals):
        X = self.__X
        F = F_vals[:, None]

        if strategy == 0:                                       # rand/1
            r = self._rand_indices(indices, 3)
            return X[r[:, 0]] + F * (X[r[:, 1]] - X[r[:, 2]])

        if strategy == 1:                                       # best/1
            r = self._rand_indices(indices, 2)
            return self.__gbest_vec[None, :] + F * (X[r[:, 0]] - X[r[:, 1]])

        if strategy == 2:                                       # current-to-best/1
            r = self._rand_indices(indices, 2)
            return (X[indices] + F * (self.__gbest_vec[None, :] - X[indices])
                    + F * (X[r[:, 0]] - X[r[:, 1]]))

        if strategy == 3:                                       # rand/2
            r = self._rand_indices(indices, 5)
            return (X[r[:, 0]] + F * (X[r[:, 1]] - X[r[:, 2]])
                    + F * (X[r[:, 3]] - X[r[:, 4]]))

        if strategy == 4:                                       # current-to-pbest/1
            p = max(2, int(0.1 * self.__NP))
            pbest_pool = np.argsort(self.__cost)[:p]
            pb = pbest_pool[self.rng.randint(0, p, len(indices))]
            r = self._rand_indices(indices, 2)
            return (X[indices] + F * (X[pb] - X[indices])
                    + F * (X[r[:, 0]] - X[r[:, 1]]))

        if strategy == 5:                                       # current-to-rand/1
            r = self._rand_indices(indices, 3)
            return (X[indices] + F * (X[r[:, 0]] - X[indices])
                    + F * (X[r[:, 1]] - X[r[:, 2]]))

        raise ValueError(f"Unknown strategy {strategy}")

    # ------------------------------------------------------------------ #
    #  Per-individual binomial crossover                                  #
    # ------------------------------------------------------------------ #
    @staticmethod
    def _binomial_crossover(target, mutant, CR, rng):
        NP, dim = target.shape
        mask = rng.rand(NP, dim) < CR[:, None]
        j_rand = rng.randint(0, dim, NP)
        mask[np.arange(NP), j_rand] = True
        return np.where(mask, mutant, target)

    # ------------------------------------------------------------------ #
    #  Main update  (one generation, per-individual actions)              #
    # ------------------------------------------------------------------ #
    def update(self, action, problem):
        """
        # Args
        - action (array-like): integer array of shape [NP], each in {0..149}
        - problem: optimisation problem instance
        # Returns
        - (next_state, reward, is_done, info)
        """
        action = np.asarray(action, dtype=int)
        action = np.clip(action, 0, self.N_CONFIGS - 1)

        strategies = action // 25
        f_indices  = (action % 25) // 5
        cr_indices = action % 5
        F_vals  = self.F_LEVELS[f_indices]
        CR_vals = self.CR_LEVELS[cr_indices]

        prev_gbest = self.__gbest_val

        # --- per-strategy mutation ---
        v = np.zeros_like(self.__X)
        for s in range(self.N_STRATEGIES):
            indices = np.where(strategies == s)[0]
            if len(indices) == 0:
                continue
            v[indices] = self._apply_strategy(s, indices, F_vals[indices])

        v = np.clip(v, 0.0, 1.0)

        # --- per-individual crossover ---
        u = self._binomial_crossover(self.__X, v, CR_vals, self.rng)

        # --- evaluate in original space ---
        U_real = u * (problem.ub - problem.lb) + problem.lb
        new_cost = self._eval(U_real, problem)
        self.fes += self.__NP

        # --- greedy selection ---
        improved = new_cost < self.__cost
        self.__X[improved] = u[improved]
        self.__cost[improved] = new_cost[improved]

        # --- update gbest ---
        min_idx = int(np.argmin(self.__cost))
        if self.__cost[min_idx] < self.__gbest_val:
            self.__gbest_val = float(self.__cost[min_idx])
            self.__gbest_vec = self.__X[min_idx].copy()
            self.__gbest_idx = min_idx

        # --- reward ---
        reward = (prev_gbest - self.__gbest_val) / (abs(self.__init_gbest) + 1e-8)

        # --- logging ---
        if self.fes >= self.log_index * self.log_interval:
            self.log_index += 1
            self.cost.append(self.__gbest_val)

        if self.__config.full_meta_data:
            X_real = self.__X * (problem.ub - problem.lb) + problem.lb
            self.meta_X.append(X_real.copy())
            self.meta_Cost.append(self.__cost.copy())

        # --- termination ---
        is_done = self.fes >= self.__maxFEs
        if is_done:
            if len(self.cost) >= self.__config.n_logpoint + 1:
                self.cost[-1] = self.__gbest_val
            else:
                while len(self.cost) < self.__config.n_logpoint + 1:
                    self.cost.append(self.__gbest_val)

        info = {}
        return self.observe(), reward, is_done, info
