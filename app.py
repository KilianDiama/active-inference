import numpy as np
from scipy.special import softmax, digamma
from typing import Optional

class OmniInferenceEngineV15:
    """
    Ultimate Active Inference Engine (v15)
    - Full Epistemic Value Calculation (Information Gain)
    - Expected Free Energy (G) Decomposition
    - Enhanced Dirichlet Stability & Decay
    """
    def __init__(self, n_states: int, n_actions: int, n_obs: int, horizon: int = 5):
        self.ns, self.na, self.no = n_states, n_actions, n_obs
        self.horizon = horizon
        self.eps = 1e-16

        # --- Dirichlet Hyperparameters (Priors sur le modèle) ---
        self.pA = np.ones((n_obs, n_states)) * 1.0  
        self.pB = np.tile(np.eye(n_states)[:, :, np.newaxis], (1, 1, n_actions)) * 2.0
        self.pD = np.ones(n_states) * 1.0

        # --- Preferences (C-vector en log-espace pour stabilité) ---
        self.lnC = np.zeros(n_obs) 

        # --- Belief States ---
        self.qs = np.full(n_states, 1.0 / n_states)
        self.qs_prev = self.qs.copy()
        self.gamma = 1.0  # Precision (Inverse de la température)
        
        self._update_models()

    def _update_models(self):
        """Calcul des log-vraisemblances via Digamma (Approche Variationnelle)."""
        # On utilise digamma pour capturer l'incertitude sur les paramètres
        self.lnA = digamma(self.pA + self.eps) - digamma(self.pA.sum(axis=0) + self.eps)
        self.lnB = digamma(self.pB + self.eps) - digamma(self.pB.sum(axis=0) + self.eps)
        self.lnD = digamma(self.pD + self.eps) - digamma(self.pD.sum() + self.eps)

        self.A = self.pA / (self.pA.sum(axis=0) + self.eps)
        self.B = self.pB / (self.pB.sum(axis=0) + self.eps)
        
        # Ambiguïté : H(A) = -E[lnA]
        self.H_A = -np.sum(self.A * self.lnA, axis=0)

    def infer_states(self, obs: int, last_action: Optional[int] = None, iters: int = 16):
        """Perception : Inférence de l'état caché (Minimisation de la Free Energy)."""
        ln_prior = self.lnD if last_action is None else \
                   np.log(self.B[:, :, last_action] @ self.qs_prev + self.eps)
        
        ln_likelihood = self.lnA[obs, :]

        # Fixed-point iteration (Variational Laplace)
        for _ in range(iters):
            self.qs = softmax(ln_likelihood + ln_prior)
        
        return self.qs

    def act(self, n_policies: int = 512) -> int:
        """Sélection de l'action par minimisation de G (Expected Free Energy)."""
        # 1. Échantillonnage de politiques (Deep Search)
        policies = np.random.randint(0, self.na, size=(self.horizon, n_policies))
        
        curr_qs = np.tile(self.qs[:, np.newaxis], (1, n_policies))
        G = np.zeros(n_policies)

        for t in range(self.horizon):
            actions_at_t = policies[t, :]
            
            # Transition Forward : P(s_t | s_{t-1}, pi)
            curr_qs = np.einsum('ijk,jk->ik', self.B[:, :, actions_at_t], curr_qs)
            
            # Prédiction des observations : P(o_t | s_t)
            qo_next = self.A @ curr_qs
            
            # --- CALCUL DE G (THE 10/10 FORMULA) ---
            # 1. Pragmatic Value (Risque / KL Divergence avec les préférences C)
            # On veut que qo_next soit proche de la distribution cible C
            risk = np.sum(qo_next * (np.log(qo_next + self.eps) - self.lnC[:, np.newaxis]), axis=0)
            
            # 2. Epistemic Value (Information Gain / Réduction d'ambiguïté)
            # On veut visiter des états où le modèle A est précis
            ambiguity = np.sum(curr_qs * self.H_A[:, np.newaxis], axis=0)
            
            # 3. Novelty (Exploration des transitions)
            # Optionnel : favoriser les états avec une haute variance dans pB
            
            G += (risk + ambiguity)

        # Action Precision (Gamma) : Plus on est sûr de notre état, plus on est "déterministe"
        entropy_qs = -np.sum(self.qs * np.log(self.qs + self.eps))
        self.gamma = 1.0 / (entropy_qs + 0.01)

        # Calcul des probabilités de politiques (Softmax sur -G)
        p_pi = softmax(-self.gamma * G)
        
        # Sélection stochastique de la meilleure politique
        best_policy_idx = np.random.choice(n_policies, p=p_pi)
        return int(policies[0, best_policy_idx])

    def learn(self, obs: int, action: int, lr: float = 0.98):
        """Apprentissage Bayesien avec plasticité."""
        # Mise à jour des pseudo-counts (Dirichlet)
        self.pA[obs, :] += self.qs
        self.pB[:, :, action] += np.outer(self.qs, self.qs_prev)
        self.pD += self.qs
        
        # Mécanisme de "Forgetting" pour l'adaptation continue
        self.pA *= lr
        self.pB *= lr

        self.qs_prev = self.qs.copy()
        self._update_models()
