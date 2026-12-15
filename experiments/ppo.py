# Implementacion de PPO desde '
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

# Actor critic
def layer_init(layer, gain=np.sqrt(2), bias=0.0):
    nn.init.orthogonal_(layer.weight, gain)
    nn.init.constant_(layer.bias, bias)
    return layer


class ActorCritic(nn.Module):
    #Red con dos "cabezas" independientes: política (actor) y valor (crítico).
    def __init__(self, grid_size, n_actions, arch="mlp", hidden=256):
        super().__init__()
        self.arch = arch

        # Extractor de características 
        if arch == "cnn":
            self.encoder = nn.Sequential(
                # tablero-> 16 mapas de características 3×3
                layer_init(nn.Conv2d(1, 16, kernel_size=3, padding=1)), nn.ReLU(),
                nn.MaxPool2d(2),                 # reduce la resolución a la mitad
                nn.AdaptiveAvgPool2d((5, 5)),    # tamaño fijo sin importar N
                nn.Flatten())                  
            feat = 16 * 5 * 5
        elif arch == "mlp":
            self.encoder = nn.Flatten()          # N×N -> vector de N*N
            feat = grid_size ** 2
        else:
            raise ValueError(f"arch desconocida: {arch}")

        # Cabezas densas 
        def head(out, gain):
            return nn.Sequential(
                layer_init(nn.Linear(feat, hidden)), nn.Tanh(),
                layer_init(nn.Linear(hidden, hidden)), nn.Tanh(),
                layer_init(nn.Linear(hidden, out), gain=gain))

        self.pi = head(n_actions, 0.01)   # actor: devuelve logits de cada acción
        self.vf = head(1, 1.0)            # crítico: devuelve V(s)

    def _features(self, obs):
        #Convierte la observación (B, N, N) en un vector de características
        if self.arch == "cnn":
            obs = obs.unsqueeze(1)        # (B, N, N) -> (B, 1, N, N)
        return self.encoder(obs)

    def value(self, obs):
        # Estimación V(s) del crítico para un lote de estados
        return self.vf(self._features(obs)).squeeze(-1)

    def act(self, obs, deterministic=False):
        #Elige una acción y devuelve (acción, log π(a|s), V(s)).

        f = self._features(obs)
        logits = self.pi(f)
        dist = Categorical(logits=logits)     # softmax interno sobre los logits
        action = logits.argmax(-1) if deterministic else dist.sample()
        return action, dist.log_prob(action), self.vf(f).squeeze(-1)

    def evaluate_actions(self, obs, actions):
        #Re-evalúa acciones ya tomadas bajo la política actual.

        f = self._features(obs)
        dist = Categorical(logits=self.pi(f))
        return dist.log_prob(actions), dist.entropy(), self.vf(f).squeeze(-1)

# BUFFER DE ROLLOUTS + GAE
class RolloutBuffer:
    #Almacena la experiencia de n_steps pasos en n_envs entornos paralelos.

    def __init__(self, n_steps, n_envs, obs_shape, device, gamma, gae_lambda):
        self.n_steps, self.n_envs = n_steps, n_envs
        self.device, self.gamma, self.gae_lambda = device, gamma, gae_lambda
        self.obs = torch.zeros((n_steps, n_envs, *obs_shape), device=device)
        self.actions = torch.zeros((n_steps, n_envs), dtype=torch.long, device=device)
        self.logp = torch.zeros((n_steps, n_envs), device=device)     # log π_viejo(a|s)
        self.rewards = torch.zeros((n_steps, n_envs), device=device)
        self.dones = torch.zeros((n_steps, n_envs), device=device)    # 1 si el episodio terminó
        self.values = torch.zeros((n_steps, n_envs), device=device)   # V_viejo(s)
        self.advantages = torch.zeros((n_steps, n_envs), device=device)
        self.returns = torch.zeros((n_steps, n_envs), device=device)  # objetivo del crítico
        self.pos = 0

    def reset(self):
        self.pos = 0

    @property
    def full(self):
        return self.pos == self.n_steps

    def add(self, obs, actions, logp, rewards, dones, values):
        #Guarda un paso de tiempo para todos los entornos
        i, dev = self.pos, self.device
        self.obs[i] = torch.as_tensor(obs, dtype=torch.float32, device=dev)
        self.actions[i] = actions
        self.logp[i] = logp
        self.rewards[i] = torch.as_tensor(rewards, dtype=torch.float32, device=dev)
        self.dones[i] = torch.as_tensor(dones, dtype=torch.float32, device=dev)
        self.values[i] = values
        self.pos += 1

    def compute_gae(self, last_value):
        #Calcula las ventajas con GAE(λ) (Generalized Advantage Estimation)
        last_gae = torch.zeros(self.n_envs, device=self.device)
        for t in reversed(range(self.n_steps)):        # de atrás hacia adelante
            next_v = last_value if t == self.n_steps - 1 else self.values[t + 1]
            non_terminal = 1.0 - self.dones[t]
            delta = self.rewards[t] + self.gamma * next_v * non_terminal - self.values[t]
            last_gae = delta + self.gamma * self.gae_lambda * non_terminal * last_gae
            self.advantages[t] = last_gae
        # crítico: retorno = ventaja + valor estimado
        self.returns = self.advantages + self.values

    def minibatches(self, batch_size, rng):
        #Genera minibatches aleatorios a partir de todo el rollout.

        total = self.n_steps * self.n_envs
        flat = lambda x: x.reshape(total, *x.shape[2:])
        obs, act, logp = flat(self.obs), flat(self.actions), flat(self.logp)
        adv, ret = flat(self.advantages), flat(self.returns)
        idx = np.arange(total)
        rng.shuffle(idx)
        for s in range(0, total, batch_size):
            mb = torch.as_tensor(idx[s:s + batch_size], device=self.device)
            yield obs[mb], act[mb], logp[mb], adv[mb], ret[mb]


# Agente PPO

@dataclass
class PPOConfig:
    #Hiperparámetros del agente 
    grid_size: int = 10          
    arch: str = "mlp"            # extractor: mlp o cnn
    n_envs: int = 8              # entornos en paralelo
    n_steps: int = 256           # pasos por entorno en cada rollout
    batch_size: int = 256        # tamaño de minibatch en la optimización
    n_epochs: int = 10           # pasadas sobre el rollout en cada actualización
    lr: float = 3e-4             # tasa de aprendizaje (Adam)
    gamma: float = 0.99          # factor de descuento γ
    gae_lambda: float = 0.95     # parámetro λ de GAE
    clip_range: float = 0.2      # ε del recorte de PPO
    ent_coef: float = 0.01       # peso del bonus de entropía 
    vf_coef: float = 0.5         # peso de la pérdida del crítico
    max_grad_norm: float = 0.5   # recorte de la norma del gradiente
    target_kl: float | None = None  
    anneal_lr: bool = True           # decaimiento lineal del learning rate
    seed: int = 42
    device: str = "auto"

    @property
    def n_actions(self):
        return self.grid_size ** 2 + 1   


class PPOAgent:
    def __init__(self, cfg: PPOConfig):
        self.cfg = cfg
        # Usa GPU si hay una disponible, si no CPU.
        self.device = torch.device(
            ("cuda" if torch.cuda.is_available() else "cpu")
            if cfg.device == "auto" else cfg.device)
        torch.manual_seed(cfg.seed)                 # reproducibilidad de la red
        self.rng = np.random.default_rng(cfg.seed)  # para barajar minibatches
        self.net = ActorCritic(cfg.grid_size, cfg.n_actions, cfg.arch).to(self.device)
        # eps=1e-5 (en vez de 1e-8) es la elección habitual en implementaciones de PPO.
        self.opt = torch.optim.Adam(self.net.parameters(), lr=cfg.lr, eps=1e-5)

    def new_buffer(self):
        #Crea un buffer de rollouts 
        c = self.cfg
        return RolloutBuffer(c.n_steps, c.n_envs, (c.grid_size, c.grid_size),
                             self.device, c.gamma, c.gae_lambda)

    def set_lr_fraction(self, frac):
        #Escala el learning rate a lr * frac.

        for g in self.opt.param_groups:
            g["lr"] = self.cfg.lr * frac

    def _tensor(self, obs):
        return torch.as_tensor(np.asarray(obs, dtype=np.float32), device=self.device)

    def act(self, obs):
        #Muestrea acciones para un lote de observaciones 

        with torch.no_grad():
            return self.net.act(self._tensor(obs))

    def value(self, obs):
        with torch.no_grad():
            return self.net.value(self._tensor(obs))

    def predict(self, obs, deterministic=True):
        with torch.no_grad():
            a, _, _ = self.net.act(self._tensor(obs).unsqueeze(0), deterministic)
        return int(a.item())

    # Actualización PPO (núcleo del algoritmo)
    def update(self, buf: RolloutBuffer):
        #Optimiza actor y crítico con el rollout almacenado.

        c = self.cfg
        pg_l = v_l = ent_l = kl_l = clip_l = 0.0     # acumuladores de métricas
        n_mb = 0
        for _ in range(c.n_epochs):                  # varias pasadas sobre los mismos datos
            approx_kl = torch.tensor(0.0)
            for obs, act, old_logp, adv, ret in buf.minibatches(c.batch_size, self.rng):
                # Re-evaluar las acciones con la política actual
                new_logp, entropy, new_v = self.net.evaluate_actions(obs, act)

                # Cociente de probabilidades r_t = exp(log π_nueva - log π_vieja)
                log_ratio = new_logp - old_logp
                ratio = log_ratio.exp()

                # Diagnósticos (no afectan al gradiente):
                #   approx_kl : qué tanto se aleja la política nueva de la vieja
                #   clipfrac  : fracción de muestras donde actuó el recorte
                with torch.no_grad():
                    approx_kl = ((ratio - 1) - log_ratio).mean()
                    clipfrac = ((ratio - 1).abs() > c.clip_range).float().mean()

                # Normalizar ventajas (media 0, desv. 1) reduce la varianza del
                # gradiente y hace el aprendizaje independiente de la escala
                # de las recompensas.
                if adv.numel() > 1:
                    adv = (adv - adv.mean()) / (adv.std() + 1e-8)

                # Pérdida de política con recorte (versión negada para minimizar)
                pg_loss = torch.max(
                    -adv * ratio,
                    -adv * torch.clamp(ratio, 1 - c.clip_range, 1 + c.clip_range)).mean()

                # Pérdida del crítico: error cuadrático contra el retorno objetivo
                v_loss = 0.5 * ((new_v - ret) ** 2).mean()

                # Entropía media de la política (se resta: queremos maximizarla)
                ent = entropy.mean()

                loss = pg_loss - c.ent_coef * ent + c.vf_coef * v_loss

                # Paso de optimización con recorte de la norma del gradiente
                self.opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), c.max_grad_norm)
                self.opt.step()

                pg_l += pg_loss.item(); v_l += v_loss.item(); ent_l += ent.item()
                kl_l += approx_kl.item(); clip_l += clipfrac.item(); n_mb += 1

            # Si la política ya se alejó demasiado de la vieja, se dejan de usar épocas restantes.
            if c.target_kl is not None and approx_kl.item() > c.target_kl:
                break

        # Se devuelven los promedios de las métricas 
        return {"pg_loss": pg_l / n_mb, "v_loss": v_l / n_mb, "entropy": ent_l / n_mb,
                "approx_kl": kl_l / n_mb, "clip_frac": clip_l / n_mb}

    # Guardado y carga
    def save(self, path):
        """Guarda pesos + configuración, para poder reconstruir el agente después."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"config": asdict(self.cfg), "state_dict": self.net.state_dict()}, path)

    @classmethod
    def load(cls, path, device="auto"):
        """Reconstruye un agente desde un checkpoint (queda en modo evaluación)."""
        ckpt = torch.load(path, map_location="cpu")
        cfg = PPOConfig(**ckpt["config"])
        cfg.device = device
        agent = cls(cfg)
        agent.net.load_state_dict(ckpt["state_dict"])
        agent.net.eval()
        return agent