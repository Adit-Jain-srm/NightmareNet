# ART Integration Tutorial

This guide shows how to use IBM's [Adversarial Robustness Toolbox (ART)](https://github.com/Trusted-AI/adversarial-robustness-toolbox) with NightmareNet to evaluate model robustness using standardized adversarial attacks.

## Installation

Use Python 3.12 (the recommended development version) and install from source
so the walkthrough uses the adapter in this repository. From a terminal:

```bash
git clone https://github.com/Adit-Jain-srm/NightmareNet.git
cd NightmareNet
python -m venv .venv
```

Activate the environment on Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Or on macOS/Linux:

```bash
source .venv/bin/activate
```

Then install the repository with its optional ART extra:

```bash
python -m pip install --upgrade pip
python -m pip install -e ".[art]"
```

## Quick Start: a complete local CPU example

The following walkthrough is self-contained: it creates a tiny deterministic
classifier, generates local synthetic inputs, wraps the model, and runs a
single FGSM attack. It does not download a model or dataset.

### 1. Check the installation

After completing the source installation above, verify the imports:

```bash
python -c "import art; from nightmarenet.evaluation.art_adapter import NightmareNetARTClassifier"
```

### 2. Save and run the example

Save this as `art_smoke_test.py`, then run `python art_smoke_test.py`:

```python
import numpy as np
import torch

from nightmarenet.evaluation.art_adapter import (
    NightmareNetARTClassifier,
    run_art_attack,
)

torch.manual_seed(7)
np.random.seed(7)

# A small CPU-only model: 3 channels, 4x4 inputs, and 3 output classes.
model = torch.nn.Sequential(
    torch.nn.Flatten(),
    torch.nn.Linear(3 * 4 * 4, 3),
)
model.eval()

# Synthetic inputs are local and deterministic. Using the model's clean
# predictions as labels gives the attack correctly-classified samples to test.
x_test = np.random.rand(8, 3, 4, 4).astype(np.float32)
with torch.no_grad():
    y_test = model(torch.from_numpy(x_test)).argmax(dim=1).numpy()

wrapper = NightmareNetARTClassifier(
    model=model,
    nb_classes=3,
    input_shape=(3, 4, 4),
    clip_values=(0.0, 1.0),
    device_type="cpu",
)

result = run_art_attack(
    wrapper.classifier,
    attack_name="fgsm",
    x=x_test,
    y=y_test,
    eps=0.05,
)

print({
    "attack": result.attack_name,
    "success_rate": result.success_rate,
    "mean_perturbation": result.mean_perturbation,
    "query_count": result.query_count,
    "input_shape": result.adversarial_examples.shape,
})
```

Expected output has this shape (the floating-point values can vary slightly by
PyTorch/ART version):

```text
{'attack': 'fgsm', 'success_rate': <number between 0.0 and 1.0>,
 'mean_perturbation': <non-negative number>, 'query_count': 8,
 'input_shape': (8, 3, 4, 4)}
```

`success_rate` is the fraction of clean-correct samples whose prediction
changes under the attack. `mean_perturbation` is the average L2 distance
between the clean and adversarial inputs. With eight samples and FGSM's
default one-step query estimate, `query_count` is `8`.

If the model misclassifies every clean sample, there are no clean-correct
samples to attack and the adapter reports `success_rate=0.0`. That value only
means the attack had no correctly-classified inputs to work with; it is not
evidence that the attack failed or that the model is robust.

### 3. Run a single attack on your own model

Once the local example works, replace `model`, `x_test`, and `y_test` with
your own `torch.nn.Module` and NumPy arrays. Inputs must have shape
`(N, *input_shape)` and labels may be integer IDs with shape `(N,)` or one-hot
arrays with shape `(N, C)`.

Also update the wrapper settings so they match the replacement model and data:

- **`nb_classes`** — the number of output classes the model predicts.
- **`input_shape`** — the per-sample shape `(C, H, W)` (without the batch
  dimension) the model expects.
- **`clip_values`** — the `(min, max)` range of valid input values. ART clips
  adversarial examples to these bounds, so they must cover your data's actual
  range. For example, use `(-1.0, 1.0)` for inputs normalized to `[-1, 1]`
  instead of the `(0.0, 1.0)` used by the synthetic example. A bound that is too
  narrow clips valid inputs, so the attack no longer follows the gradient sign
  and the reported `success_rate` reflects the clip bounds rather than the
  model's true robustness.

### 4. Run a Full Benchmark (PGD + FGSM + C&W)

```python
from nightmarenet.evaluation.art_adapter import run_art_benchmark

results = run_art_benchmark(
    wrapper.classifier,
    x=x_test,
    y=y_test,
    attacks=["pgd", "fgsm", "cw"],
    eps=0.3,
)

for r in results:
    print(f"{r.attack_name:>6s} | success={r.success_rate:.1%} | L2={r.mean_perturbation:.4f}")
```

## Supported Attacks

| Key    | ART Class                    | Description                                      |
|--------|------------------------------|--------------------------------------------------|
| `pgd`  | `ProjectedGradientDescent`   | Iterative projected gradient descent (Madry et al.) |
| `fgsm` | `FastGradientMethod`         | Single-step fast gradient sign method (Goodfellow et al.) |
| `cw`   | `CarliniL2Method`            | Carlini & Wagner L2 attack                       |

## Metrics

Each `ARTAttackResult` contains:

- **`success_rate`** — Fraction of correctly-classified samples where the attack changed the prediction.
- **`mean_perturbation`** / **`median_perturbation`** — L2 norm of the adversarial perturbation.
- **`query_count`** — Estimated number of forward-pass queries made by the attack.
- **`elapsed_seconds`** — Wall-clock time for the attack.

## Graceful Degradation

If ART is not installed, importing the adapter raises a helpful error:

```python
>>> from nightmarenet.evaluation.art_adapter import NightmareNetARTClassifier
>>> NightmareNetARTClassifier(model=m, nb_classes=10, input_shape=(3,32,32))
ImportError: The Adversarial Robustness Toolbox (ART) is not installed.
Install it with:  pip install 'nightmarenet[art]'
```
