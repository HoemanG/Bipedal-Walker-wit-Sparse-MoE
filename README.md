# BipedalWalker Sparse MoE (TD3)

This repository contains the implementation of a Reinforcement Learning agent solving the `BipedalWalker-v3` environment. It features a standard TD3 baseline as well as a novel Mixture of Experts (MoE) augmented TD3 architecture.

## Requirements

Ensure you have the following dependencies installed:

- **Python** $\ge$ 3.8
- **PyTorch**
- **Tianshou** `== 0.5.2` *(Crucial for compatibility with the specific API used in this project)*
- **Gymnasium** `[box2d]`
- **NumPy**
- **Matplotlib** (for generating reports and plotting)

You can install the core dependencies via pip:
```bash
pip install torch tianshou==0.5.2 gymnasium[box2d] numpy matplotlib
```

## How to Run & Training Sequence

### 1. Training Standard TD3 (Baseline)
To train the baseline TD3 model, run the baseline script. This provides a performance benchmark before testing the MoE architecture.
```bash
python tianshou_TD3.py
```

### 2. Training MoE-TD3
To train the Mixture of Experts (MoE) enhanced TD3 model, run:
```bash
python tianshou_MoETD3.py
```
This script initializes the custom `MoE_ActorNet` and begins training. Model checkpoints will be saved periodically during training.

### 3. Testing and Evaluation
Once the model is trained, you can evaluate its performance and visualize the agent's behavior:
```bash
python test_MoETD3.py
```
*(You may also use `test_env.py` to quickly verify environment installation and test random actions).*

### Changing Model Directories
By default, models are saved into the `Models/` directory, and evaluation reports (plots, logs) are generated in the `Reports/` directory.

If you need to change where models are saved or loaded from:
- **In Training Scripts (`tianshou_MoETD3.py`, `tianshou_TD3.py`)**: Locate the `log_path` or `model_save_path` variables (usually near the top or inside the `if __name__ == '__main__':` block) and update them to your desired directory.
- **In Testing Scripts (`test_MoETD3.py`)**: Ensure you update the checkpoint loading path (e.g., `policy.load_state_dict(torch.load("Models/..."))`) to match the new directory where your models are saved.

---

## Network Architecture

![](images/MOETD3_Net.png)

---

## Reports and Problem Dealing

### Reports
During and after training, the system generates performance data.
- **Logs**: Training progress is typically logged to the console or TensorBoard. 
- **Plots/Visualizations**: Evaluation scripts (like `test_MoETD3.py`) might save expert utilization histograms or reward graphs to the `Reports/` directory. Check this folder to analyze how often different experts are being selected and monitor agent efficiency.

![](Reports/Graphs/rewards.png)
![](Reports/Graphs/expert_probabilities.png)

### Common Problems and Dealing with them

1. **Poor MoE Convergence (Mode Collapse)**
   - *Symptom*: The gating network only selects one expert throughout the entire episode, ignoring the others.
   - *Solution*: Ensure the balance loss penalty (Load Balancing Loss) is actively being added to the overall actor loss. Check the coefficient scaling the balance loss in `tianshou_MoETD3.py`.

2. **Tianshou Version Mismatch Error**
   - *Symptom*: Errors related to `Collector`, `VectorEnv`, or `Policy` arguments.
   - *Solution*: The API for Tianshou changes significantly between versions. Double-check that your environment strictly uses **Tianshou 0.5.2`.

3. **Box2D Environment Errors**
   - *Symptom*: Swig or building wheels errors when installing gymnasium.
   - *Solution*: You must install SWIG on your system. For Windows, download the SWIG executable and add it to your PATH. For Linux, use `sudo apt-get install swig`.

4. **CUDA out of memory / Device Mismatch**
   - *Symptom*: PyTorch throws a RuntimeError regarding device placement.
   - *Solution*: Ensure both the network models and the data tensors are pushed to the same device (e.g., `.to('cuda')` vs `.to('cpu')`). Lower the replay buffer size or batch size if memory is an issue.
