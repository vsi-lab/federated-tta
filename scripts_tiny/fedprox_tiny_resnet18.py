import os, json, copy, argparse, torch
from scripts_tiny.tiny_common import (
    set_seed, build_resnet18_200, get_tiny_train_dataset, get_tiny_eval_c_dataset,
    sample_client_indices, make_client_loaders, evaluate, train_one_epoch, fedavg, atomic_torch_save
)

def main():
    set_seed()
    ap = argparse.ArgumentParser()
    ap.add_argument("--num_clients", type=int, default=5)
    ap.add_argument("--rounds", type=int, default=50)
    ap.add_argument("--local_epochs", type=int, default=20)
    ap.add_argument("--save_every", type=int, default=5)
    ap.add_argument("--mu", type=float, default=0.01)

    ap.add_argument("--noniid_mode", type=str, default="iid",
                    choices=["iid","dirichlet","volume","integrated"])
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--min_size", type=int, default=100)
    ap.add_argument("--max_size", type=int, default=2000)

    ap.add_argument("--corruption", type=str, default="fog")
    ap.add_argument("--severity", type=int, default=3)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    exp = f"fedprox_tiny_mu{args.mu}_le{args.local_epochs}_{args.noniid_mode}"
    if args.noniid_mode in ["dirichlet","integrated"]: exp += f"_a{args.alpha}"
    if args.noniid_mode in ["volume","integrated"]: exp += f"_v{args.min_size}-{args.max_size}"
    exp += f"_{args.corruption}_s{args.severity}"

    out_dir = f"exp_checkpoints/checkpoints_{exp}"
    os.makedirs(out_dir, exist_ok=True)
    metrics_path = os.path.join(out_dir, "metrics.jsonl")
    open(metrics_path, "a").close()

    train_ds = get_tiny_train_dataset()
    eval_ds  = get_tiny_eval_c_dataset(args.corruption, args.severity)
    eval_loader = torch.utils.data.DataLoader(eval_ds, batch_size=100, shuffle=False, num_workers=2, pin_memory=True)

    global_model = build_resnet18_200(device, pretrained=True)
    global_state = copy.deepcopy(global_model.state_dict())

    for r in range(1, args.rounds+1):
        client_indices = sample_client_indices(train_ds, args.num_clients, args.noniid_mode, args.alpha, args.min_size, args.max_size)
        client_loaders, client_sizes = make_client_loaders(train_ds, client_indices, batch_size=args.batch_size)

        # global params snapshot for prox term
        global_params = {k: v.detach().clone() for k,v in global_model.named_parameters()}

        client_states, client_losses = [], []
        for c in range(args.num_clients):
            m = build_resnet18_200(device, pretrained=False)
            m.load_state_dict(global_state)

            loss = 0.0
            for _ in range(args.local_epochs):
                loss = train_one_epoch(m, client_loaders[c], device, lr=args.lr, mu=args.mu, global_params=global_params)

            client_losses.append(loss)
            client_states.append(copy.deepcopy(m.state_dict()))

        global_state = fedavg(global_state, client_states, client_sizes)
        global_model.load_state_dict(global_state)

        acc, loss = evaluate(global_model, eval_loader, device)
        ckpt = None
        if (r % args.save_every == 0) or (r == args.rounds):
            ckpt = os.path.join(out_dir, f"round_{r:03d}.pth")
            atomic_torch_save(global_state, ckpt)

        log = {"round": r, "acc": acc, "loss": loss, "client_loss": client_losses,
               "client_sizes": client_sizes, "checkpoint": ckpt, "noniid_mode": args.noniid_mode,
               "alpha": args.alpha, "min_size": args.min_size, "max_size": args.max_size, "mu": args.mu}
        print(f"[FedProx-Tiny {args.noniid_mode} Round {r:03d}] acc={acc:.2f}%")
        with open(metrics_path, "a") as f:
            f.write(json.dumps(log) + "\n")

    print("Done. Metrics:", metrics_path)

if __name__ == "__main__":
    main()
