"""Check tensor shapes and segmentation gradients using synthetic volumes.

This is a software check, not a reproduction of the paper's experiments.
"""
import argparse
import json
import torch
import torch.nn.functional as F
from VolPRISM import VolPRISM, _build_radial_band_masks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='cpu', choices=['cpu', 'cuda'])
    parser.add_argument('--full-size', action='store_true', help='Use default channels/depths instead of a small smoke-test model.')
    args = parser.parse_args()
    torch.manual_seed(0)
    torch.set_num_threads(2)
    device = torch.device(args.device)
    options = {} if args.full_size else dict(depths=(1, 1, 1, 1), feat_size=(8, 16, 32, 64), hidden_size=128)
    model = VolPRISM(in_chans=1, out_chans=3, return_boundary=True, **options).to(device)
    model.train()
    x = torch.randn(1, 1, 32, 32, 32, device=device)
    logits, boundary = model(x)
    assert tuple(logits.shape) == (1, 3, 32, 32, 32)
    assert tuple(boundary.shape) == (1, 1, 32, 32, 32)
    assert torch.isfinite(logits).all() and torch.isfinite(boundary).all()
    assert ((boundary >= 0) & (boundary <= 1)).all()
    target = torch.randint(3, (1, 32, 32, 32), device=device)
    # Deliberately use segmentation loss alone; no boundary target/loss.
    loss = F.cross_entropy(logits, target)
    loss.backward()
    names = ['cssm.mlp.2.weight', 'sbf0.band_weights', 'boundary_refine.boundary_head.0.weight']
    parameters = dict(model.named_parameters())
    gradients = {}
    for name in names:
        grad = parameters[name].grad
        assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum() > 0, name
        gradients[name] = float(grad.abs().sum().detach().cpu())
    masks = _build_radial_band_masks(5, 6, 7, 3, device, torch.float32)
    assert torch.equal(torch.stack(masks).sum(0), torch.ones_like(masks[0]))
    model.eval()
    model.return_boundary = False
    with torch.no_grad():
        output = model(x)
    assert isinstance(output, torch.Tensor) and output.shape == logits.shape
    print(json.dumps(dict(device=str(device), full_size=args.full_size, output_shape=list(output.shape),
                          boundary_shape=list(boundary.shape), loss=float(loss.detach().cpu()),
                          segmentation_gradient_l1=gradients, status='passed'), indent=2))


if __name__ == '__main__':
    main()
