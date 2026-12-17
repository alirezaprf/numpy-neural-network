# Why one update per batch matters

Suppose a single linear neuron starts at zero weight and zero bias. Give it two inputs, 1 and 3, each with a target of 1. The loss is the squared difference. At those starting parameters the weight gradients are −2 and −6. The mean is −4, so a learning rate of 0.1 should produce **weight 0.4 and bias 0.2**.

Updating after the first example changes the model used for the second gradient. Applying the accumulated gradient again also gives the first example extra influence. The December loop did both. The January revision accumulates all the gradients first. [The regression test](../test_network.py) checks these exact numbers.

## Backpropagation with column vectors

| Layer | Weight shape | Bias shape | Parameters |
| --- | --- | --- | ---: |
| Input to hidden | 16 × 784 | 16 × 1 | 12,560 |
| Hidden to hidden | 16 × 16 | 16 × 1 | 272 |
| Hidden to output | 10 × 16 | 10 × 1 | 170 |

For one image, the network minimizes the sum of ten squared differences. The reported epoch loss averages that sum across training images. The output derivative is `2 × (scores − target)`.

For sigmoid output `a`, propagate the incoming gradient elementwise through `a × (1 − a)`. For a dense layer with input `x`, weights `W` and incoming column `δ`, compute three quantities.

| Quantity | Expression | Destination |
| --- | --- | --- |
| Input gradient | `Wᵀ @ δ` | Previous layer |
| Weight gradient | `δ @ xᵀ` | Batch accumulator |
| Bias gradient | `δ` | Batch accumulator |

```mermaid
flowchart TD
    Start["Zero the accumulators"] --> Forward["Forward pass on one image"]
    Forward --> Backward["Reverse the layers and add gradients"]
    Backward --> More{"Another image in this batch?"}
    More -->|Yes| Forward
    More -->|No| Step["Divide by actual batch length and update once"]
    Step --> Next{"Another batch?"}
    Next -->|Yes| Start
    Next -->|No| Done["Report mean training loss"]
```

## What the tests catch

The gradient test perturbs each weight, bias and input of a small two-layer model by ±0.00001. It compares the central difference to the corresponding derivative from backpropagation. This catches transposed matrices and omitted sigmoid derivatives even when the loss happens to fall.

The last batch is a separate edge case. Three examples at batch size two must result in one update averaged over two examples and another averaged over one. The standalone loop handles that remainder and surfaces update errors that the notebook's broad exception handlers could hide.

## Deliberate constraints

The runner retains the original single shuffle before training, standard normal initialization, sigmoid output and squared error. It processes one column at a time. That makes every step inspectable and keeps the notebook comparison meaningful. It also makes the implementation slower than a vectorized batch operation.

[Return to the experiment](../README.md)
