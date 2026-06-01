import torch
import torch.nn.functional as F

def distillation_loss(student_logits, teacher_logits, temperature=1.0):
    """
    KL divergence between teacher and student outputs.
    """
    p_teacher = F.softmax(teacher_logits / temperature, dim=1)
    log_p_student = F.log_softmax(student_logits / temperature, dim=1)

    loss = F.kl_div(log_p_student, p_teacher, reduction='batchmean') * (temperature ** 2)
    return loss


def local_fdkd_train(model, teacher_model, loader, device, local_epochs=1, lr=1e-3):
    """
    Train student model using teacher predictions on unlabeled data.
    """
    model.train()
    teacher_model.eval()

    # freeze teacher
    for p in teacher_model.parameters():
        p.requires_grad = False

    optimizer = torch.optim.SGD(
        model.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4
    )

    total_loss = 0.0
    total_steps = 0

    for _ in range(local_epochs):
        for inputs, _ in loader:
            inputs = inputs.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            student_logits = model(inputs)
            with torch.no_grad():
                teacher_logits = teacher_model(inputs)

            loss = distillation_loss(student_logits, teacher_logits)

            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            total_steps += 1

    return total_loss / max(total_steps, 1)
