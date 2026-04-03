import copy
import math
import os
from typing import Optional, Union, Literal, List

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical, Normal

from .networks import MLP
from ...rl.ppo import *


class HybridActor(nn.Module):
    """Shared-backbone dual-head actor for hybrid action space.

    Discrete head  -> Categorical over 5 DE mutation strategies.
    Continuous head -> Gaussian for F (in [0.1, 1.0]) and CR (in [0, 1]).
    """

    def __init__(self, config):
        super().__init__()
        state_dim = config.state_dim
        hidden_dim = config.hidden_dim
        n_strategies = config.n_strategies

        self.shared = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )

        self.discrete_head = nn.Linear(hidden_dim, n_strategies)
        self.cont_mu = nn.Linear(hidden_dim, 2)
        self.cont_log_sigma = nn.Linear(hidden_dim, 2)

        self._min_sigma = config.min_sigma
        self._max_sigma = config.max_sigma

    def forward(self, state, fixed_action=None, require_entropy=False):
        features = self.shared(state)

        # --- discrete branch ---
        logits = self.discrete_head(features)
        cat_dist = Categorical(logits=logits)

        # --- continuous branch ---
        raw_mu = self.cont_mu(features)
        F_mu  = 0.45 * (torch.tanh(raw_mu[..., 0:1]) + 1.0) + 0.1   # [0.1, 1.0]
        CR_mu = 0.50 * (torch.tanh(raw_mu[..., 1:2]) + 1.0)          # [0.0, 1.0]
        mu = torch.cat([F_mu, CR_mu], dim=-1)

        raw_sigma = self.cont_log_sigma(features)
        sigma = torch.sigmoid(raw_sigma) * (self._max_sigma - self._min_sigma) + self._min_sigma
        cont_dist = Normal(mu, sigma)

        if fixed_action is not None:
            disc_action = fixed_action[..., 0].long()
            cont_action = fixed_action[..., 1:]
        else:
            disc_action = cat_dist.sample()
            cont_sample = cont_dist.sample()
            F_val  = torch.clamp(cont_sample[..., 0:1], 0.1, 1.0)
            CR_val = torch.clamp(cont_sample[..., 1:2], 0.0, 1.0)
            cont_action = torch.cat([F_val, CR_val], dim=-1)

        log_prob = cat_dist.log_prob(disc_action) + cont_dist.log_prob(cont_action).sum(dim=-1)

        action = torch.cat([disc_action.float().unsqueeze(-1), cont_action], dim=-1)

        if require_entropy:
            entropy = cat_dist.entropy() + cont_dist.entropy().sum(dim=-1)
            return action, log_prob, entropy

        return action, log_prob


class HybridCritic(nn.Module):
    """State-value critic."""

    def __init__(self, config):
        super().__init__()
        self.value_net = nn.Sequential(
            nn.Linear(config.state_dim, config.hidden_dim),
            nn.ReLU(),
            nn.Linear(config.hidden_dim, config.hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(config.hidden_dim // 2, 1),
        )

    def forward(self, state):
        value = self.value_net(state)
        return value.detach().squeeze(-1), value.squeeze(-1)


class HARLDE(PPO_Agent):
    """
    # Introduction
    HA-RLDE (Hybrid-Action RL-DE) adaptively selects DE mutation strategies
    **and** generates F / CR parameters using a single PPO agent with a
    hybrid (discrete + continuous) action space.  The shared-backbone
    dual-head actor outputs a Categorical distribution over 5 strategies
    and a Gaussian distribution for (F, CR).
    # Training Algorithm
    PPO with clipped surrogate objective.  The log-probability of a hybrid
    action is the sum of the discrete and continuous log-probabilities.
    # Application Scenario
    Single-objective continuous optimisation problems (SOOP).
    # Args
    - config: Configuration namespace (see config.py).
    """

    def __init__(self, config):
        self.config = config

        # state / action dimensions
        self.config.state_dim = 12
        self.config.hidden_dim = 64
        self.config.n_strategies = 5

        # PPO hyper-parameters
        self.config.n_step = 5
        self.config.K_epochs = 3
        self.config.eps_clip = 0.2
        self.config.gamma = 0.99
        self.config.lr = 3e-4
        self.config.max_sigma = 0.5
        self.config.min_sigma = 0.01
        self.config.optimizer = 'Adam'
        self.config.max_grad_norm = 0.5

        actor = HybridActor(config)
        critic = HybridCritic(config)

        self.config.agent_save_dir = os.path.join(
            self.config.agent_save_dir,
            self.__str__(),
            self.config.train_name,
        )
        super().__init__(self.config, {'actor': actor, 'critic': critic}, self.config.lr)

    def __str__(self):
        return "HARLDE"

    # ------------------------------------------------------------------ #
    #  Training (custom loop for hybrid actions)                          #
    # ------------------------------------------------------------------ #
    def train_episode(self,
                      envs,
                      seeds: Optional[Union[int, List[int], np.ndarray]],
                      para_mode: Literal['dummy', 'subproc', 'ray', 'ray-subproc'] = 'dummy',
                      compute_resource=None,
                      tb_logger=None,
                      required_info=None):
        if compute_resource is None:
            compute_resource = {}
        if required_info is None:
            required_info = {}

        num_cpus = compute_resource.get('num_cpus', None)
        num_gpus = compute_resource.get('num_gpus',
                                        0 if self.config.device == 'cpu'
                                        else torch.cuda.device_count())
        env = ParallelEnv(envs, para_mode, num_cpus=num_cpus, num_gpus=num_gpus)
        env.seed(seeds)
        memory = Memory()

        gamma = self.gamma
        n_step = self.n_step
        K_epochs = self.K_epochs
        eps_clip = self.eps_clip

        state = env.reset()
        try:
            state = torch.Tensor(state).to(self.device)
        except Exception:
            pass

        t = 0
        _R = torch.zeros(len(env))
        _loss = []

        while not env.all_done():
            t_s = t
            entropy_buf = []
            bl_val_detached_buf = []
            bl_val_buf = []

            # ---------- collect n_step transitions ----------
            while t - t_s < n_step and not env.all_done():
                memory.states.append(state.clone())

                action, log_lh, entro_p = self.actor(state, require_entropy=True)
                memory.actions.append(action.clone())
                memory.logprobs.append(log_lh)
                entropy_buf.append(entro_p.detach().cpu())

                bvd, bv = self.critic(state)
                bl_val_detached_buf.append(bvd)
                bl_val_buf.append(bv)

                action_np = action.detach().cpu().numpy()
                state, rewards, is_end, info = env.step(action_np)
                memory.rewards.append(torch.Tensor(rewards).to(self.device))
                _R += rewards

                t += 1
                try:
                    state = torch.Tensor(state).to(self.device)
                except Exception:
                    pass

            t_time = t - t_s

            # ---------- PPO update ----------
            old_actions = torch.stack(memory.actions)
            old_states = torch.stack(memory.states).detach()
            old_logprobs = torch.stack(memory.logprobs).detach().view(-1)

            old_value = None
            for _k in range(K_epochs):
                if _k == 0:
                    logprobs = memory.logprobs
                    entropy = entropy_buf
                    bl_val_detached = bl_val_detached_buf
                    bl_val = bl_val_buf
                else:
                    logprobs = []
                    entropy = []
                    bl_val_detached = []
                    bl_val = []
                    for tt in range(t_time):
                        _, log_p, ent = self.actor(old_states[tt],
                                                   fixed_action=old_actions[tt],
                                                   require_entropy=True)
                        logprobs.append(log_p)
                        entropy.append(ent.detach().cpu())
                        bvd, bv = self.critic(old_states[tt])
                        bl_val_detached.append(bvd)
                        bl_val.append(bv)

                logprobs_t = torch.stack(logprobs).view(-1)
                entropy_t = torch.stack(entropy).view(-1)
                bl_val_detached_t = torch.stack(bl_val_detached).view(-1)
                bl_val_t = torch.stack(bl_val).view(-1)

                # compute returns
                Reward = []
                reward_reversed = memory.rewards[::-1]
                R = self.critic(state)[0]
                critic_output = R.clone()
                for r in range(len(reward_reversed)):
                    R = R * gamma + reward_reversed[r]
                    Reward.append(R)
                Reward = torch.stack(Reward[::-1], 0).view(-1)

                # PPO clipped objective
                ratios = torch.exp(logprobs_t - old_logprobs.detach())
                advantages = Reward - bl_val_detached_t
                surr1 = ratios * advantages
                surr2 = torch.clamp(ratios, 1 - eps_clip, 1 + eps_clip) * advantages
                reinforce_loss = -torch.min(surr1, surr2).mean()

                if old_value is None:
                    baseline_loss = ((bl_val_t - Reward) ** 2).mean()
                    old_value = bl_val_t.detach()
                else:
                    vpredclipped = old_value + torch.clamp(bl_val_t - old_value, -eps_clip, eps_clip)
                    v_max = torch.max(((bl_val_t - Reward) ** 2),
                                      ((vpredclipped - Reward) ** 2))
                    baseline_loss = v_max.mean()

                approx_kl = (.5 * (old_logprobs.detach() - logprobs_t) ** 2).mean().detach()
                approx_kl[torch.isinf(approx_kl)] = 0

                loss = baseline_loss + reinforce_loss

                self.optimizer.zero_grad()
                loss.backward()
                _loss.append(loss.item())
                grad_norms = clip_grad_norms(self.optimizer.param_groups, self.config.max_grad_norm)
                self.optimizer.step()

                self.learning_time += 1
                if (self.learning_time >= self.config.save_interval * self.cur_checkpoint
                        and self.config.end_mode == "step"):
                    save_class(self.config.agent_save_dir,
                               'checkpoint-' + str(self.cur_checkpoint), self)
                    self.cur_checkpoint += 1

                if not self.config.no_tb:
                    self.log_to_tb_train(
                        tb_logger, self.learning_time,
                        grad_norms,
                        reinforce_loss, baseline_loss,
                        _R, Reward, memory.rewards,
                        critic_output, logprobs_t, entropy_t, approx_kl)

                if self.learning_time >= self.config.max_learning_step:
                    memory.clear_memory()
                    _Rs = _R.detach().numpy().tolist()
                    return_info = {'return': _Rs, 'loss': _loss,
                                   'learn_steps': self.learning_time}
                    env_cost = np.array(env.get_env_attr('cost'))
                    return_info['normalizer'] = env_cost[:, 0]
                    return_info['gbest'] = env_cost[:, -1]
                    for key in required_info:
                        return_info[key] = env.get_env_attr(required_info[key])
                    env.close()
                    return True, return_info

            memory.clear_memory()

        _Rs = _R.detach().numpy().tolist()
        return_info = {'return': _Rs, 'loss': _loss,
                       'learn_steps': self.learning_time}
        env_cost = np.array(env.get_env_attr('cost'))
        return_info['normalizer'] = env_cost[:, 0]
        return_info['gbest'] = env_cost[:, -1]
        for key in required_info:
            return_info[key] = env.get_env_attr(required_info[key])
        env.close()
        return self.learning_time >= self.config.max_learning_step, return_info

    # ------------------------------------------------------------------ #
    #  Rollout (inference only)                                           #
    # ------------------------------------------------------------------ #
    def rollout_episode(self,
                        env,
                        seed=None,
                        required_info=None):
        if required_info is None:
            required_info = {}
        with torch.no_grad():
            if seed is not None:
                env.seed(seed)
            is_done = False
            state = env.reset()
            R = 0
            while not is_done:
                try:
                    state = torch.Tensor(state).to(self.device)
                except Exception:
                    state = [state]
                action = self.actor(state.unsqueeze(0))[0]
                action = action.detach().cpu().numpy()
                state, reward, is_done, info = env.step(action[0])
                R += reward

            env_cost = env.get_env_attr('cost')
            env_fes = env.get_env_attr('fes')
            results = {'cost': env_cost, 'fes': env_fes, 'return': R}

            if self.config.full_meta_data:
                meta_X = env.get_env_attr('meta_X')
                meta_Cost = env.get_env_attr('meta_Cost')
                results['metadata'] = {'X': meta_X, 'Cost': meta_Cost}

            for key in required_info:
                results[key] = getattr(env, required_info[key])
            return results
