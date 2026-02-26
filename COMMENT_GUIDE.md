# Comment placeholders guide

All existing comments were removed. Lines starting with `# COMMENT:` are placeholders. Replace each with a real comment (or docstring) as suggested below. Search for `# COMMENT:` in the repo to find them.

---

## data_collector.py

| Line | Type | What to add |
|------|------|-------------|
| 1 | Module | Docstring: purpose (BC data collection for LunarLanderContinuous), expert types (heuristic/random/ppo), and that it saves observations/actions as .npy. |
| 17 | Function | Docstring for `get_expert_action`: heuristic expert that lands by firing main/lateral engines; args (obs shape 8, env), return (action shape 2, range [-1,1]). |
| 44 | Function | Docstring for `collect_expert_data`: run env for num_steps, collect (obs, action) pairs; expert_type in heuristic\|random\|ppo; returns (observations (N,8), actions (N,2)). |
| 49 | Inline | Optional: "Load PPO policy once when expert_type is 'ppo'; requires stable_baselines3." |
| 94 | Function | Docstring for `save_expert_data`: save observations and actions as .npy in save_dir, plus meta.txt with shapes/dtypes. |
| 115 | Inline | Optional: "expert_type: heuristic \| random \| ppo (use ppo after training expert with train_expert.py)." |

---

## train_expert.py

| Line | Type | What to add |
|------|------|-------------|
| 1 | Module | Docstring: train PPO as expert for imitation learning; then use data_collector to record (state, action) and train BC. |
| 6 | Inline | Optional: "Device for PPO training; use 'cpu' to force CPU, omit to auto-detect." |
| 11 | Inline | Optional: "Same env as BC: LunarLander continuous (obs dim 8, action dim 2)." |
| 13 | Inline | Optional: "MLP policy; verbose=1 for training logs." |
| 15 | Inline | Optional: "Train for 100k steps; save to ppo_lunar_expert.zip for data_collector." |

---

## model.py

| Line | Type | What to add |
|------|------|-------------|
| 1 | Module | Docstring: MLP for behavioral cloning, input dim 8 (Lunar Lander state), output dim 2 (action). |
| 8 | Class | Docstring for MLP: two hidden layers of 64 units, ReLU; input 8, output 2. |
| 12 | Inline | Optional: "Architecture: 8 -> 64 -> 64 -> 64 -> 2, ReLU after each hidden layer." |
| 22 | Inline | Optional: "Forward: x [B,8] -> fc1 -> relu -> fc2 -> relu -> fc3 -> relu -> fc4 -> [B,2]." |

---

## train.py

| Line | Type | What to add |
|------|------|-------------|
| 1 | Module | Docstring: train BC MLP to imitate expert actions (MSE); resume from bc_model.pth if present. |
| 12 | Inline | Optional: "Fraction of data used for validation; rest is training (e.g. 0.2 = 80% train, 20% val)." |
| 33 | Inline | Optional: "Reduce learning rate by 0.5 when validation loss does not improve for 10 epochs." |
| 49 | Inline | Optional: "Standard training step: zero gradients, backward from loss, optimizer step." |
| 56 | Inline | Optional: "Validation pass without gradients; MSE on held-out data." |

---

## evaluate.py

| Line | Type | What to add |
|------|------|-------------|
| 1 | Module | Docstring: evaluate trained BC policy in LunarLander continuous with human rendering. |
| 20 | Inline | Optional: "Inference without building autograd graph; saves memory and avoids gradient computation." |
| 27 | Inline | Optional: "Keep render window open until user presses Enter." |

---

## dataset.py

| Line | Type | What to add |
|------|------|-------------|
| 1 | Module | Docstring: PyTorch Dataset for expert (state, action) pairs loaded from expert_data/*.npy. |
| 9 | Class | Docstring for ExpertDataset: loads observations.npy and actions.npy; __getitem__(i) returns (state_i, action_i) as float32 tensors. |
| 12 | Inline | Optional: "Load observations (N,8) and actions (N,2) from data_dir as float32 tensors." |
| 22 | Inline | Optional: "Return single (state, action) pair; DataLoader batches these. state (8,), action (2,)." |

---

## testing.py

| Line | Type | What to add |
|------|------|-------------|
| 5 | Inline | Optional: "Smoke test: ExpertDataset loads default expert_data, sample has obs (8,) and action (2,)." |

---

**Summary:** "Add docstring" = replace the `# COMMENT: ...` line with a proper `"""..."""` docstring above the function/class/module. "Optional" = you can keep a short inline comment or remove the line if you prefer no comment.
