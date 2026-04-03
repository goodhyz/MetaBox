import copy
import math
import os
from typing import Optional, Union, Literal, List

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

from .networks import MLP, MultiHeadEncoder, EmbeddingNet, PositionalEncoding
from .rldeafl import Feature_Extractor
from ...rl.ppo import *


# ------------------------------------------------------------------ #
#  Helper: nn.Sequential that forwards tuples transparently           #
# ------------------------------------------------------------------ #
class _SeqTuple(nn.Sequential):
    def forward(self, *inputs):
        for module in self._modules.values():
            if isinstance(inputs, tuple):
                inputs = module(*inputs)
            else:
                inputs = module(inputs)
        return inputs


# ------------------------------------------------------------------ #
#  Transformer Actor  (per-individual discrete action over 150 cfgs)  #
# ------------------------------------------------------------------ #
class TransformerActor(nn.Module):
    """Transformer encoder + discrete action head.

    Borrows from GLEET's multi-head attention encoder and applies it to
    the NeurELA feature space.  Each individual independently receives a
    Categorical action from {0 .. n_configs-1}.
    """

    def __init__(self, input_dim, n_configs, n_heads, n_layers):
        super().__init__()
        self.encoder = _SeqTuple(*(
            MultiHeadEncoder(n_heads, input_dim, input_dim * 2, 'layer')
            for _ in range(n_layers)
        ))
        self.action_head = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, n_configs),
        )

    def get_parameter_number(self):
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {'Total': total, 'Trainable': trainable}

    def forward(self, features, fixed_action=None, require_entropy=False):
        """
        Args:
            features: [bs, NP, input_dim]
            fixed_action: [bs, NP] long tensor  (for PPO re-evaluation)
        Returns:
            action      [bs, NP]
            log_prob    [bs]          (summed over population)
            entropy     [bs, NP]     (only when require_entropy)
        """
        encoded = self.encoder(features)          # [bs, NP, input_dim]
        logits = self.action_head(encoded)         # [bs, NP, n_configs]
        dist = Categorical(logits=logits)

        if fixed_action is not None:
            action = fixed_action.long()
        else:
            action = dist.sample()                 # [bs, NP]

        log_prob = dist.log_prob(action).sum(dim=1)  # [bs]

        if require_entropy:
            return action, log_prob, dist.entropy()
        return action, log_prob


# ------------------------------------------------------------------ #
#  Critic  (mean-pool over population → scalar value)                 #
# ------------------------------------------------------------------ #
class AMDECritic(nn.Module):

    def __init__(self, input_dim):
        super().__init__()
        net_config = [
            {'in': input_dim, 'out': 32, 'drop_out': 0, 'activation': 'ReLU'},
            {'in': 32, 'out': 16, 'drop_out': 0, 'activation': 'ReLU'},
            {'in': 16, 'out': 1,  'drop_out': 0, 'activation': 'None'},
        ]
        self.value_head = MLP(net_config)

    def forward(self, features):
        """features: [bs, NP, dim] → value: [bs]"""
        pooled = features.mean(dim=1)                       # [bs, dim]
        value = self.value_head(pooled).squeeze(-1)         # [bs]
        return value.detach(), value


# ------------------------------------------------------------------ #
#  AMDE  PPO Agent                                                    #
# ------------------------------------------------------------------ #
class AMDE(PPO_Agent):
    """
    # Introduction
    AMDE (Adaptive Multi-strategy DE with Transformer-based Ensemble Learning)
    integrates four key ideas:

    1. **NeurELA automatic features** (from RLDE-AFL): a learnable attention-
       based feature extractor replaces hand-crafted state features, enabling
       end-to-end optimisation of feature extraction and policy.
    2. **Transformer strategy network** (from GLEET): multi-head self-attention
       encodes inter-individual relationships for per-individual adaptive
       configuration.
    3. **Complete configuration space** (150 discrete configs): 6 mutation
       strategies × 5 F levels × 5 CR levels, giving every individual its
       own (strategy, F, CR) tuple each generation.
    4. **KAN surrogate acceleration** (from Surr-RLDE): training can be run
       against KAN surrogate problems (e.g. ``bbob-surrogate-10D``) for
       faster policy learning.

    Training uses PPO with a clipped surrogate objective.

    # Application Scenario
    Single-objective continuous optimisation problems (SOOP).
    # Args
    - config: Configuration namespace (see config.py).
    """

    def __init__(self, config):
        self.config = config

        # --- feature extractor ---
        self.config.fe_hidden_dim = 64
        self.config.fe_n_layers = 1

        # --- PPO ---
        self.config.optimizer = 'Adam'
        self.config.lr = 1e-4
        self.config.gamma = 0.99
        self.config.n_step = 10
        self.config.K_epochs = 3
        self.config.eps_clip = 0.2
        self.config.max_grad_norm = 0.5

        # --- architecture ---
        self.config.n_configs = 150
        self.config.encoder_head_num = 4
        self.config.n_encode_layers = 2

        fe_out = self.config.fe_hidden_dim + 16          # NeurELA output width

        fe = Feature_Extractor(
            hidden_dim=self.config.fe_hidden_dim,
            n_layers=self.config.fe_n_layers,
            device=self.config.device,
        )
        actor = TransformerActor(
            input_dim=fe_out,
            n_configs=self.config.n_configs,
            n_heads=self.config.encoder_head_num,
            n_layers=self.config.n_encode_layers,
        )
        critic = AMDECritic(input_dim=fe_out)

        self.config.agent_save_dir = os.path.join(
            self.config.agent_save_dir,
            self.__str__(),
            self.config.train_name,
        )
        super().__init__(
            self.config,
            {'actor': actor, 'critic': critic, 'fe': fe},
            self.config.lr,
        )

    def __str__(self):
        return "AMDE"

    # ------------------------------------------------------------------ #
    #  Training  (follows RLDE-AFL pattern: fe → actor/critic → PPO)     #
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

        torch.set_grad_enabled(True)
        self.fe.set_on_train()
        self.actor.train()
        self.critic.train()

        env.seed(seeds)
        memory = Memory()

        gamma    = self.gamma
        n_step   = self.n_step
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
            bl_val_d_buf = []
            bl_val_buf = []

            # ---------- collect n_step transitions ----------
            while t - t_s < n_step and not env.all_done():
                memory.states.append(state.clone())

                feature = self.fe(state).to(self.device)      # [bs, NP, F]

                action, log_lh, ent = self.actor(feature, require_entropy=True)
                memory.actions.append(action.clone())
                memory.logprobs.append(log_lh)
                entropy_buf.append(ent.detach().cpu())

                bvd, bv = self.critic(feature)
                bl_val_d_buf.append(bvd)
                bl_val_buf.append(bv)

                action_np = action.cpu().numpy()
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
            old_actions   = torch.stack(memory.actions)
            old_states    = torch.stack(memory.states).detach()
            old_logprobs  = torch.stack(memory.logprobs).detach().view(-1)

            old_value = None
            for _k in range(K_epochs):
                if _k == 0:
                    logprobs     = memory.logprobs
                    entropy      = entropy_buf
                    bl_val_d     = bl_val_d_buf
                    bl_val       = bl_val_buf
                else:
                    logprobs = []
                    entropy  = []
                    bl_val_d = []
                    bl_val   = []
                    for tt in range(t_time):
                        feat = self.fe(old_states[tt])
                        _, lp, ent = self.actor(feat,
                                                fixed_action=old_actions[tt],
                                                require_entropy=True)
                        logprobs.append(lp)
                        entropy.append(ent.detach().cpu())
                        d, v = self.critic(feat)
                        bl_val_d.append(d)
                        bl_val.append(v)

                logprobs_t = torch.stack(logprobs).view(-1)
                entropy_t  = torch.stack(entropy).view(-1)
                bl_d_t     = torch.stack(bl_val_d).view(-1)
                bl_t       = torch.stack(bl_val).view(-1)

                # bootstrap returns
                Reward = []
                rev = memory.rewards[::-1]
                feat_cur = self.fe(state)
                R = self.critic(feat_cur)[0]
                critic_output = R.clone()
                for r in range(len(rev)):
                    R = R * gamma + rev[r]
                    Reward.append(R)
                Reward = torch.stack(Reward[::-1], 0).view(-1)

                ratios = torch.exp(logprobs_t - old_logprobs.detach())
                advantages = Reward - bl_d_t
                surr1 = ratios * advantages
                surr2 = torch.clamp(ratios, 1 - eps_clip, 1 + eps_clip) * advantages
                reinforce_loss = -torch.min(surr1, surr2).mean()

                if old_value is None:
                    baseline_loss = ((bl_t - Reward) ** 2).mean()
                    old_value = bl_t.detach()
                else:
                    clipped = old_value + torch.clamp(bl_t - old_value, -eps_clip, eps_clip)
                    baseline_loss = torch.max(((bl_t - Reward) ** 2),
                                              ((clipped - Reward) ** 2)).mean()

                approx_kl = (.5 * (old_logprobs.detach() - logprobs_t) ** 2).mean().detach()
                approx_kl[torch.isinf(approx_kl)] = 0

                loss = reinforce_loss + baseline_loss
                self.optimizer.zero_grad()
                loss.backward()
                _loss.append(loss.item())
                grad_norms = clip_grad_norms(self.optimizer.param_groups,
                                             self.config.max_grad_norm)
                self.optimizer.step()

                self.learning_time += 1
                if (self.learning_time >= self.config.save_interval * self.cur_checkpoint
                        and self.config.end_mode == 'step'):
                    save_class(self.config.agent_save_dir,
                               'checkpoint-' + str(self.cur_checkpoint), self)
                    self.cur_checkpoint += 1

                if not self.config.no_tb:
                    self.log_to_tb_train(
                        tb_logger, self.learning_time, grad_norms,
                        reinforce_loss, baseline_loss,
                        _R, Reward, memory.rewards,
                        critic_output, logprobs_t, entropy_t, approx_kl)

                if self.learning_time >= self.config.max_learning_step:
                    memory.clear_memory()
                    return self._make_return(True, _R, _loss, env, required_info)

            memory.clear_memory()

        ended = self.learning_time >= self.config.max_learning_step
        return self._make_return(ended, _R, _loss, env, required_info)

    # ------------------------------------------------------------------ #
    #  Rollout  (inference, no gradient)                                  #
    # ------------------------------------------------------------------ #
    def rollout_episode(self, env, seed=None, required_info=None):
        if required_info is None:
            required_info = {}
        self.fe.set_off_train()
        self.actor.eval()
        self.critic.eval()
        with torch.no_grad():
            env.seed(seed)
            is_done = False
            state = env.reset()
            R = 0
            while not is_done:
                try:
                    state = torch.Tensor(state).to(self.device)
                except Exception:
                    pass
                feature = self.fe(state[None, :]).to(self.device)
                action = self.actor(feature)[0].detach().cpu().numpy()
                state, reward, is_done, info = env.step(action[0])
                R += reward

            env_cost = env.get_env_attr('cost')
            env_fes  = env.get_env_attr('fes')
            results  = {'cost': env_cost, 'fes': env_fes, 'return': R}

            if self.config.full_meta_data:
                results['metadata'] = {
                    'X':    env.get_env_attr('meta_X'),
                    'Cost': env.get_env_attr('meta_Cost'),
                }

            for key in required_info:
                results[key] = env.get_env_attr(required_info[key])
            return results

    # ------------------------------------------------------------------ #
    #  Shared return-info builder                                        #
    # ------------------------------------------------------------------ #
    def _make_return(self, ended, _R, _loss, env, required_info):
        _Rs = _R.detach().numpy().tolist()
        ret = {'return': _Rs, 'loss': _loss,
               'learn_steps': self.learning_time}
        env_cost = np.array(env.get_env_attr('cost'))
        ret['normalizer'] = env_cost[:, 0]
        ret['gbest']      = env_cost[:, -1]
        for key in required_info:
            ret[key] = env.get_env_attr(required_info[key])
        env.close()
        return ended, ret
