---
name: nfm-d
description: Conventions, loss, grid-posterior read-out, required checks and known limits of the conditional Normalizing Flow Map (NFM-D, arXiv:2610.22711) that turns CNN features into a posterior over (theta, eps, w0/w1). Use when writing, changing, reviewing or debugging the flow, its loss, sampling, likelihoods, uncertainties or calibration, or when comparing it with another output head.
---

# Conditional NFM-D head

Code: `models/spline.py` (monotone function of one value, Durkan et al., arXiv:1906.04032), `models/flow.py` (invertible map), `models/nfm.py` (loss, density, grid posterior), `models/classifier.py` (control).

The code calls the paper's time t the noise level: t = 0 is data, t = 1 is noise. Labels count grid steps (`data/labels.py`), so neighbouring grid points are 1 apart in every dimension.

## Why NFM-D here

The truth lies on 86 grid points, so the posterior is a sum of spikes. A flow trained by maximum likelihood can raise its likelihood there without limit and breaks down. NFM-D trains on noised labels, and its loss is bounded below (Prop. 5).

## Loss (single time, Algorithm 2)

    t = max_noise_level * rand(B, 1)
    y_t = (1 - t) * y + t * randn_like(y)
    z, logdet = flow.encode(y_t, context(h, t))         # data to noise
    loss = (0.5 * z**2 + 0.5 * log(2 pi)).sum(-1) - logdet, per dimension

The floor is log(max_noise_level) + 0.419, which is -0.785 for 0.3 (the normalisation constant is included). A lower loss means that the log-determinant is wrong.

## Read-out

`log_posterior` evaluates log p_t((1 - t) * y_k | h) at t = `readout_noise_level` for the 86 labels y_k and takes the softmax. This level sets how sharp the posterior can be: at t = 0.2 the noise is a quarter of the distance between neighbours, so probability leaks to them.

| `readout_noise_level` | 0.02 | 0.05 | 0.1 | 0.2 | 0.3 |
|---|---|---|---|---|---|
| nll on 12,000 fresh maps | < 0.00001 | 0.00001 | 0.00004 | 0.0017 | 0.21 |

The most probable grid point is correct for every map at each of these values, so the level changes the stated uncertainty and not the answer.

## Evidence for the choices

Toy problem on the 86 labels with a known posterior (best possible top-1 accuracy 0.299; 6 blocks, width 128, 4000 steps; labels scaled to [-1, 1], read-out at t = 0.1):

| Training | Flow | KL to the exact posterior | Top-1 |
|---|---|---|---|
| maximum likelihood | affine | 67 | 0.084 |
| NFM-D, noise up to 0.15 | affine | 0.058 | 0.287 |
| NFM-D, noise up to 0.15 | affine, 12 blocks, width 256 | 0.051 | 0.279 |
| NFM-D, noise up to 0.15 | rational-quadratic spline | 0.014 | 0.296 |
| NFM-D, noise up to 0.5 | rational-quadratic spline | 0.016 | 0.298 |

- Autoregressive spline blocks replace the paper's iTARFlow, a transformer for long sequences. The paper allows any invertible network (App. D.1).
- Single-time loss only: the two-time loss adds few-step sampling, which 3 dimensions do not need.
- Not NFM-R: it needs Jacobian-vector products, can lose numerical invertibility (App. D.3.3) and gave worse likelihoods (Table 10).
- The flow runs in float32, outside the bf16 autocast of the encoder.

## Known limits

- On the scored task the softmax classifier is as good and converges sooner. Compare with it before claiming that the flow helps.
- The read-out covers the 86 grid points only and gives no value between them.

## Checks after any change to the flow

`uv run pytest tests/test_flow.py tests/test_nfm.py` covers invertibility, the log-determinant and the toy posterior. In the Jacobian test keep the random weights at a standard deviation of at most 0.1: larger ones make the Jacobian ill-conditioned, and the comparison then fails for a correct flow.

## Reference code

https://github.com/francescoshox/NormalizingFlowMaps (JAX, MIT): the loss is in `nfm/objectives/nfmd.py`, where `s` is the paper's t and the target time is 1. Do not copy from the PyTorch branch `boltzmann-generators`: its flow files carry Apple and NVIDIA licences.
