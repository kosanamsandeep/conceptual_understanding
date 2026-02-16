# CNN, Convolution, and Pooling (Interview Scenario)

## Wall and portraits scenario
Imagine a wall image with multiple portraits.  
Question: how does CNN detect portraits regardless of their position?

Answer:
1. Small filters (kernels) scan the image patch by patch.
2. Each filter learns a pattern (edge, corner, face part, texture).
3. The same filter is reused across the full image (weight sharing).
4. Pooling compresses feature maps while keeping strongest evidence.

So, a "portrait-like" pattern can be detected in many positions with the same filter.

## What values are multiplied in convolution?

Input image is a tensor:
- grayscale: `H x W`
- RGB: `H x W x 3`

Pixel values are often:
- raw integers `0..255`, or
- normalized floats like `0..1` or standardized values.

Convolution multiplies:
- local input patch values
- filter weights (learned parameters, can be negative/positive floats)

### RGB convolution math
For output channel `m` at location `(i,j)`:

`Y[i,j,m] = sum_{c in {R,G,B}} sum_u sum_v X[i+u, j+v, c] * K[u,v,c,m] + b_m`

Then nonlinearity:
`Z = ReLU(Y)` where `ReLU(x)=max(0,x)`

## Why convolution is required
1. Local pattern capture: edges, curves, textures.
2. Parameter efficiency: same filter reused everywhere.
3. Translation handling: same object can be recognized at different positions.

## What is pooling?
Pooling downsamples feature maps by summarizing local regions.

Why required:
1. Reduces spatial size -> lower compute/memory.
2. Adds robustness to small shifts/noise.
3. Helps focus on strongest activations.

## Max pooling
For window `W(i,j)`:
`P[i,j] = max_{(u,v) in W(i,j)} Z[u,v]`

Interpretation:
- keep strongest signal in each local region.

## Other pooling techniques (commonly used)

1. Average pooling
- `P[i,j] = mean_{(u,v) in W(i,j)} Z[u,v]`
- smoother than max pooling.

2. Sum pooling
- local sum instead of max/mean.

3. Min pooling
- local minimum; less common.

4. Global max pooling
- one max per channel across entire feature map.

5. Global average pooling (GAP)
- one mean per channel; common before classifier head.

6. Lp pooling
- generalized norm pooling:
`P = (sum |x|^p)^(1/p)` within window.

7. Stochastic pooling
- sample activation in a window proportional to activation magnitude.

8. Fractional max pooling
- non-integer downsampling ratio.

9. Adaptive pooling
- output size is fixed (e.g., `7x7`) regardless of input size.

10. Spatial pyramid pooling (SPP)
- pool at multiple grid scales and concatenate.

11. ROI pooling / ROI Align (detection models)
- pooling over proposal regions (objects).

12. Mixed/Gated pooling
- learned combination of max and average pooling.

## End-to-end flow for wall portraits

```text
input RGB image (wall + portraits)
-> Conv filters detect edges/textures/parts
-> ReLU
-> Pooling shrinks maps, keeps salient signals
-> deeper Conv blocks combine parts into object-level features
-> classifier head predicts portrait/no-portrait or class labels
```

## Minimal pseudocode

```text
X = image_tensor
Y1 = conv2d(X, K1) + b1
Z1 = relu(Y1)
P1 = max_pool(Z1, k=2, s=2)
Y2 = conv2d(P1, K2) + b2
Z2 = relu(Y2)
G  = global_avg_pool(Z2)
logits = linear(G)
```
