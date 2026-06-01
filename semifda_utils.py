import os
import json
import copy
import torch
import torch.nn as nn


def atomic_torch_save(state, path):
    tmp = path + ".tmp"
    torch.save(state, tmp)
    with open(tmp, "rb") as f:
        os.fsync(f.fileno())
    os.replace(tmp, path)


def append_jsonl(path, row):
    with open(path, "a") as f:
        f.write(json.dumps(row) + "\n")
        f.flush()
        os.fsync(f.fileno())


def forward_features_resnet18(model, x):
    """
    Extract penultimate features from torchvision ResNet-18.
    Assumes CIFAR stem tweak may already be applied outside.
    """
    x = model.conv1(x)
    x = model.bn1(x)
    x = model.relu(x)
    x = model.maxpool(x)

    x = model.layer1(x)
    x = model.layer2(x)
    x = model.layer3(x)
    x = model.layer4(x)

    x = model.avgpool(x)
    x = torch.flatten(x, 1)
    return x


def covariance_matrix(features):
    """
    features: [B, D]
    returns: [D, D]
    """
    if features.dim() != 2:
        raise ValueError(f"Expected 2D features, got shape={tuple(features.shape)}")

    n = features.size(0)
    centered = features - features.mean(dim=0, keepdim=True)

    if n <= 1:
        d = features.size(1)
        return torch.zeros((d, d), device=features.device, dtype=features.dtype)

    cov = centered.t().matmul(centered) / float(n - 1)
    return cov


@torch.no_grad()
def compute_server_covariance(model, loader, device, max_samples=None):
    """
    Compute covariance of encoder features on labeled server/source data.
    """
    model.eval()
    feats_all = []
    seen = 0

    for inputs, _targets in loader:
        inputs = inputs.to(device, non_blocking=True)
        feats = forward_features_resnet18(model, inputs)
        feats_all.append(feats.detach().cpu())
        seen += feats.size(0)

        if max_samples is not None and seen >= max_samples:
            break

    if len(feats_all) == 0:
        raise RuntimeError("No features collected for server covariance.")

    feats_all = torch.cat(feats_all, dim=0)
    if max_samples is not None:
        feats_all = feats_all[:max_samples]

    cov = covariance_matrix(feats_all)
    return cov.to(device)


def covariance_alignment_loss(model, inputs, server_cov):
    feats = forward_features_resnet18(model, inputs)
    batch_cov = covariance_matrix(feats)
    loss = ((batch_cov - server_cov) ** 2).sum()
    return loss


def freeze_head_train_encoder(model):
    """
    Train encoder only, keep classifier head frozen.
    For torchvision ResNet-18, head is model.fc
    """
    for p in model.parameters():
        p.requires_grad = False

    for name, p in model.named_parameters():
        if not name.startswith("fc."):
            p.requires_grad = True


def encoder_fedavg(global_state, client_states, client_sizes):
    """
    Aggregate encoder params only.
    Keep classifier head (fc.*) frozen from global state.
    """
    new_state = copy.deepcopy(global_state)
    total = float(sum(client_sizes))

    for k in new_state.keys():
        if k.startswith("fc."):
            continue

        new_state[k] = sum(
            (client_states[i][k].float() * (client_sizes[i] / total))
            for i in range(len(client_states))
        ).type_as(new_state[k])

    return new_state
