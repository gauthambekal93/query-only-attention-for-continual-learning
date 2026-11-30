# Query-Only Attention for Continual Learning

Code for experiments on **query-only attention**, a simplified attention mechanism that mitigates loss of plasticity in fully online, task-agnostic continual learning (no epochs, no task boundaries or task IDs, thousands of tasks).

## Method

A query `q` is compared against every example `(s, y_s)` in a small FIFO support buffer. A shared MLP scores each pair from `[q + s, |q - s|, y_s]`, and the prediction is the label-weighted sum of these scores over the buffer. Only the query is processed by the network; the support set acts as the keys and values.

Reference implementation: [`algorithms/query_based_cl/fifo_buffer/permuted_mnist/code_v3/neural_networks.py`](algorithms/query_based_cl/fifo_buffer/permuted_mnist/code_v3/neural_networks.py).

## Experiments

| Benchmark | Location (query-only attention) |
|---|---|
| Permuted MNIST | `algorithms/query_based_cl/fifo_buffer/permuted_mnist` |
| Slowly changing regression | `algorithms/query_based_cl/fifo_buffer/slowly_changing_regression` |
| CIFAR-100 | `algorithms/query_based_cl/fifo_buffer/cifar_100_augmentation` |
| Tiny ImageNet | `algorithms/query_based_cl/fifo_buffer/tiny_imagenet_augmentation` |
| ImageNet-1k | `algorithms/query_based_cl/fifo_buffer/imagenet_1k_augmentation` |

Metrics: prequential accuracy, forward accuracy, and effective rank.

## Baselines

Vanilla backprop (`bp`), Continual Backprop (`cbp`), EWC (`ewc`), regenerative regularization, Concat-ReLU, experience replay, dark experience replay, MAML, full attention, matching / prototypical / relation networks, and a random-feature baseline. Each lives in its own folder under `algorithms/`.

## Repository layout

```
algorithms/          one folder per method, then per benchmark (code_v*)
common/codes/        shared networks and continual-backprop utilities
data_generation/     dataset preparation scripts
comparisons/         scripts that aggregate results and draw the figures
comparisons/graphs/  result figures
```

## Setup

```
pip install -r requirements.txt
```

## Running an experiment

Each experiment folder contains a `configuration*.json` and an entry-point script. For example, permuted MNIST:

```
python algorithms/query_based_cl/fifo_buffer/permuted_mnist/code_v3/expr_permuted_mnist.py
```

The script reads `configuration-2.json` in the same folder (task count, buffer size, learning rate, output directory). MNIST is downloaded automatically through `torchvision`. Results are written under `results/`; `datasets/` and `results/` are git-ignored.

## Reproducing the figures

After running experiments, the scripts in `comparisons/` read the saved results from `results/` and plot prequential accuracy, forward accuracy and effective rank for all methods.

## Acknowledgements

The continual backprop (`cbp`) and related baseline code is adapted from the loss-of-plasticity codebase accompanying Dohare et al., *Loss of plasticity in deep continual learning*, Nature 2024.

## License

MIT. See [LICENSE](LICENSE).
