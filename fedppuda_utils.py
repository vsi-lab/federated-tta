import copy
import torch
import torch.nn as nn
import torch.nn.functional as F


def is_bn_affine_name(name: str) -> bool:
    return (".bn" in name and (name.endswith(".weight") or name.endswith(".bias"))) or \
           (name.startswith("bn") and (name.endswith(".weight") or name.endswith(".bias")))


def freeze_all_but_bn_affine(model):
    for p in model.parameters():
        p.requires_grad = False

    for module in model.modules():
        if isinstance(module, (nn.BatchNorm2d, nn.BatchNorm1d)):
            if module.weight is not None:
                module.weight.requires_grad = True
            if module.bias is not None:
                module.bias.requires_grad = True


def collect_trainable_params(model):
    return [p for p in model.parameters() if p.requires_grad]


def pseudo_label_loss(logits, confidence_thresh=0.9):
    """
    Confidence-filtered pseudo-label CE loss.
    Returns:
      loss, num_selected
    """
    probs = torch.softmax(logits, dim=1)
    conf, pseudo = probs.max(dim=1)
    mask = conf.ge(confidence_thresh)

    if mask.sum().item() == 0:
        return None, 0

    loss = F.cross_entropy(logits[mask], pseudo[mask])
    return loss, int(mask.sum().item())


def entropy_loss(logits):
    probs = torch.softmax(logits, dim=1)
    ent = -(probs * torch.log(probs + 1e-12)).sum(dim=1).mean()
    return ent


def local_fedppuda_train(
    model,
    loader,
    device,
    local_epochs=1,
    lr=1e-3,
    confidence_thresh=0.9,
    entropy_weight=0.01,
):
    """
    Lightweight PP-UDA style local adaptation:
    - local-only unlabeled target batches
    - pseudo-label CE with confidence filtering
    - small entropy regularization
    - BN affine update only
    """
    model = copy.deepcopy(model)
    freeze_all_but_bn_affine(model)

    params = collect_trainable_params(model)
    if len(params) == 0:
        return model, {
            "avg_loss": 0.0,
            "avg_pseudo_selected": 0.0,
            "num_steps": 0,
        }

    optimizer = torch.optim.SGD(params, lr=lr, momentum=0.9)

    model.train()

    total_loss = 0.0
    total_steps = 0
    total_selected = 0

    for _ in range(local_epochs):
        for inputs, _targets in loader:
            inputs = inputs.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            logits = model(inputs)

            pl_loss, num_selected = pseudo_label_loss(
                logits, confidence_thresh=confidence_thresh
            )
            ent = entropy_loss(logits)

            if pl_loss is None:
                loss = entropy_weight * ent
            else:
                loss = pl_loss + entropy_weight * ent

            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            total_steps += 1
            total_selected += num_selected

    stats = {
        "avg_loss": total_loss / max(total_steps, 1),
        "avg_pseudo_selected": total_selected / max(total_steps, 1),
        "num_steps": total_steps,
    }
    return model, stats


def bn_affine_fedavg(global_state, client_states):
    """
    Aggregate BN affine params only.
    Keep all non-BN params from global_state unchanged.
    """
    new_state = copy.deepcopy(global_state)

    bn_affine_keys = []
    for k in new_state.keys():
        if k.endswith(".weight") or k.endswith(".bias"):
            if ".bn" in k or k.startswith("bn"):
                bn_affine_keys.append(k)

    if len(client_states) == 0:
        return new_state

    for k in bn_affine_keys:
        new_state[k] = sum(cs[k].float() for cs in client_states) / len(client_states)
        new_state[k] = new_state[k].type_as(client_states[0][k])

    return new_state
