# Gradient Descent Workshop: Foundations of Neural Networks

## Team Members

| Name | Student ID |
|------|------------|
| _Nnamdi_ | _9085175_ |
| _Davisen_ | _8899632_ |
| _Carlos_ | _9118309_ |
| _Rangeetha_ | _9081357_ |

------------------------------------------------------------------------

## Workshop Description

This workshop introduces **gradient descent**, the optimization algorithm
used to train neural networks. A model learns by repeatedly measuring how
wrong its predictions are (the **loss**), computing the **gradient** of that
loss with respect to its parameters, and stepping the parameters in the
**negative gradient** direction:

$$
\theta_{t+1} = \theta_t - \eta \nabla_{\theta}\mathcal{L}(\theta_t)
$$

where $\eta$ is the learning rate.

The notebook `GradientDescent_Workshop.ipynb` covers:

1. **Mathematical foundations**: loss functions, gradients, the update
   rule, and backpropagation through multi-layer networks.
2. **PyTorch (guided)**: autograd, manual training loops, `nn.Module`,
   `torch.optim.SGD`, and a small multi-layer network.
3. **TensorFlow and Keras (challenges)**: the same algorithm written with
   `tf.GradientTape`, Keras `fit()`, and a Keras custom training loop.
4. **Reflection**: conceptual, practical, and framework-comparison questions.

------------------------------------------------------------------------

## Summary of Work Completed

### Challenge A: Manual gradient descent in PyTorch
- Trained a one-weight model $\hat{y} = wx$ on data from $y = 2x$.
- Completed the five TODOs: forward pass, MSE loss, `loss.backward()`,
  the update inside `torch.no_grad()`, and resetting gradients with
  `w.grad.zero_()`.
- **Result:** learned $w \approx 2.0000$, final loss $\approx 9 \times 10^{-13}$.

### Challenge B: Gradient descent in TensorFlow (`tf.GradientTape`)
- Trained $\hat{y} = xW + b$ on data from $y = 2x + 1$.
- Recorded the forward pass and loss on a `GradientTape`, got the gradients
  with `tape.gradient`, and updated the variables with `assign_sub`.
- **Result:** loss dropped from 5.24 to about 0.02 in 300 epochs
  ($W \approx 2.10$, $b \approx 0.70$). The bias converges slowly with
  learning rate 0.01; more epochs or a larger learning rate bring it to 1.

### Challenge C1: Keras high-level API
- Built a single `Dense(1)` model, compiled it with `SGD(learning_rate=0.01)`
  and MSE loss, and trained it with `model.fit()`. Plotted the loss curve
  from the `history` object.
- **Result:** final loss about 0.005 ($w \approx 2.06$, $b \approx 0.82$).

### Challenge C2: Keras custom training loop
- Trained a 1 → 8 (ReLU) → 1 network with our own loop: forward pass,
  loss, `tape.gradient` over `model.trainable_weights`, and
  `optimizer.apply_gradients`.
- **Result:** loss dropped from 65.0 to about 0.004 in 200 epochs.

### Reflection Challenge (Section 17)
We answered all 15 questions in four sections:
- **A. Conceptual understanding**: why the gradient points uphill, why we
  subtract it, what the learning rate does, why training is iterative, and
  why deep networks need backpropagation.
- **B. Practical understanding**: vanishing gradients (including the
  "dead" ReLU unit with zero gradient seen in Section 12), learning rates
  that are too large, mini-batches, and resetting gradients in PyTorch.
- **C. Framework comparison**: `backward()` vs `step()` in PyTorch,
  the role of `GradientTape`, and what Keras `fit()` gives and hides.
- **D. Synthesis**: gradient descent explained without equations, and
  again through local linear approximation (first-order Taylor expansion).

### Other changes
- Added inline comments to every challenge cell.
- Fixed a typo in Section 1: the learning rate is $\eta$, not $\theta$.
- Added team member names at the top of the notebook.

### Key takeaway
PyTorch, TensorFlow, and Keras all use the same steps: forward pass, loss,
gradients, update. They differ in API design and in how much of the
training loop they hide from you, not in the mathematics.

------------------------------------------------------------------------

## How to Run

1. Create and activate a virtual environment:

   ```bash
   python -m venv .venv
   ```

   ```bash
   source .venv/bin/activate        # Windows: .venv\Scripts\activate
   ```

2. Install the dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Open `GradientDescent_Workshop.ipynb` in Jupyter or VS Code, select the
   `.venv` kernel, and run all cells.

Tested with Python 3.13, PyTorch 2.15, TensorFlow 2.21 (Keras 3.15), CPU only.

### Installing PyTorch with GPU support (optional)

The CPU version is enough for this workshop. For an NVIDIA GPU, check your
CUDA version first:

```bash
nvidia-smi
```

Then install the matching build, for example CUDA 12.1:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu121
```

Verify the installation:

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

------------------------------------------------------------------------

## References

- PyTorch Documentation: https://docs.pytorch.org
- TensorFlow Documentation: https://www.tensorflow.org
- TensorFlow Guide, *Writing a training loop from scratch*:
  https://www.tensorflow.org/guide/keras/writing_a_training_loop_from_scratch
- CS231n (Stanford): http://cs231n.stanford.edu
- Goodfellow, Bengio and Courville, *Deep Learning* (MIT Press, 2016)
