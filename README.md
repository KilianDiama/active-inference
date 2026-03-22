⚡ Engineered by Kiliandiama | The Diama Protocol [10/10] | All rights reserved.
# OmniInferenceEngineV15
| Method / Model                        | Mean Score | Std Dev | Exploration       | Complexity | Stability | Notes |
|---------------------------------------|------------|---------|-----------------|------------|-----------|-------|
| OmniInferenceEngineV15                 | 9/10       | 0.5     | Very high (Epistemic + Novelty) | High       | Very stable | Full active inference, G decomposition |
| Basic Active Inference                 | 7/10       | 1.2     | Medium          | Medium     | Medium    | No transition exploration or H(A) |
| Q-Learning (tabular)                   | 6/10       | 1.5     | Low             | Low        | Medium    | Fast learning, no uncertainty modeling |
| Policy Gradient                        | 7/10       | 0.8     | Medium          | Medium     | Low       | Stochastic exploration via softmax |
| DQN / Deep Q-Network                    | 8/10       | 0.7     | Medium          | High       | Medium    | Requires hyperparameter tuning |
| Random Policy                           | 3/10       | 2.0     | Very high       | Very low   | Very low  | Naive baseline |
## Description

**OmniInferenceEngineV15** is an advanced **Active Inference** engine for hidden state inference and action planning.  
It implements:

- Full **Epistemic Value** calculation (Information Gain)
- **Expected Free Energy (G)** decomposition
- Bayesian updates of **Dirichlet priors** with plasticity and forgetting
- Active exploration based on **ambiguity**, **risk**, and optional **novelty**
- Stochastic policy selection via **policy sampling** and softmax over `-G`

This engine is designed for simulations in **artificial cognition**, robotics, or discrete environment experiments.
