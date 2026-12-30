#!/usr/bin/env python3

# RUN:
# python scripts_federation/4_run_federated.py --fed-config configs/federation/emoji_iid_n4.yaml

from __future__ import annotations

import argparse
import shutil
import sys
import os
from pathlib import Path

import configargparse
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pixpnet.utils import (NestedYAMLConfigFileParser, configure_determinism, nested_ns_to_nested_dict, yaml_dump)
from scripts_federation.training_utils import (ClientRuntime, load_protonet_config, make_client_config)
from scripts_federation.aggregation_utils import (
    MYTH_PM_SHARED_KEYS, PARTIAL_AGGREGATION_MODES,
    aggregate_checkpoints, aggregate_myth_pm_checkpoints, aggregate_partial_checkpoints,
)

FEDERATION_MODES = (
    "baseline_pixpnet",
    "myth_gm",
    "myth_pm",
    *PARTIAL_AGGREGATION_MODES,
)


def configured_federation_mode() -> str | None:
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("-f", "--fed-config", type=Path)
    args, _ = parser.parse_known_args()
    if args.fed_config is None:
        return None

    try:
        with args.fed_config.open(encoding="utf-8") as file:
            return NestedYAMLConfigFileParser().parse(file).get("federation.mode")
    except (OSError, configargparse.ConfigFileParserException):
        # Let the regular CLI report an unreadable or invalid configuration.
        return None


def parse_cli() -> argparse.Namespace:
    parser = configargparse.ArgParser(
        description=("Sequential federated prototype training. Set federation.mode: fedadapterproto "
                     "in the federation YAML to use the FedAdapterProto runner."),
        config_file_parser_class=NestedYAMLConfigFileParser,
        formatter_class=configargparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add(
        "-f",
        "--fed-config",
        is_config_file=True,
        required=True,
        metavar="PATH",
        help="YAML configuration for the federated experiment.",
    )

    parser.add(
        "--config",
        type=Path,
        required=True,
        metavar="PATH",
        help="Path to the base local-model YAML config.",
    )

    parser.add(
        "--federation.mode",
        dest="federation_mode",
        choices=FEDERATION_MODES,
        default="baseline_pixpnet",
        help="Federated protocol: baseline_pixpnet, myth_gm or myth_pm.",
    )

    parser.add(
        "--federation.post-aggregation-push",
        dest="post_aggregation_push",
        action="store_true",
        default=False,
        help="Personalization stage: push and readout optimization after the aggregation.",
    )

    parser.add(
        "--experiment-name",
        default="emoji_iid_n4",
        metavar="NAME",
        help="Experiment directory name under --output-root.",
    )

    parser.add(
        "--num-clients",
        type=int,
        default=4,
        metavar="INT",
    )

    parser.add(
        "--num-rounds",
        type=int,
        default=10,
        metavar="INT",
    )

    # Baseline PixPNet only.
    parser.add(
        "--local-epochs",
        type=int,
        default=10,
        metavar="INT",
    )

    # For independent LM eval
    parser.add("--save-local-every", type=int, default=0)

    # Baseline PixPNet only.
    parser.add(
        "--warmup-epochs-first-round",
        type=int,
        default=3,
        metavar="INT",
        help=(
            "Number of PixPNet warmup epochs in the first round. "
            "Used only by federation.mode=baseline_pixpnet."
        ),
    )

    parser.add(
        "--num-workers",
        type=int,
        default=11,
        metavar="INT",
        help="Number of DataLoader workers used during local client training.",
    )

    parser.add(
        "--client-root-template",
        required=True,
        metavar="STR",
        help="Dataset root template. It must contain '{client_id}'.",
    )

    parser.add(
        "--assignments-json",
        type=Path,
        default=None,
        metavar="PATH",
        help="Optional assignments JSON, saved as experiment metadata.",
    )

    parser.add(
        "--output-root",
        type=Path,
        metavar="PATH",
        default=PROJECT_ROOT / "logs" / "federated",
    )

    return parser.parse_args()


def get_fedavg_weights(clients) -> list[float]:
    """Weight clients by their effective training size, before augmentation."""
    counts = [len(client.data.train.dataset) for client in clients]
    if not counts or any(count <= 0 for count in counts):
        raise ValueError(f"Invalid local training sizes: {counts}.")

    total = sum(counts)
    weights = [count / total for count in counts]
    print(f"[FedAvg] Training samples per client (before augmentation): {counts}")
    print(f"[FedAvg] Aggregation weights: {weights}")
    return weights


def validate_myth_gm_config(
    base_config: argparse.Namespace,
    federation_mode: str = "myth_gm",
) -> None:
    """
    Validate the phase information shared by the MyTH-GM implementations.
    """
    if base_config.model.readout_type == "proto":
        raise ValueError(
            f"federation.mode={federation_mode} requires a trainable readout because "
            "rounds >= 1 contain a last-only phase. "
            "Use model.readout-type='linear' or 'sparse'."
        )

    phase_epochs = {
        "warm-epochs": base_config.train.warm_epochs,
        "joint-epochs": base_config.train.joint_epochs,
        "last-epochs": base_config.train.last_epochs,
    }

    for name, value in phase_epochs.items():
        if value is None:
            raise ValueError(
                f"train.{name} must be explicitly specified when "
                f"federation.mode={federation_mode}."
            )

        if value <= 0:
            raise ValueError(
                f"train.{name} must be > 0 for {federation_mode}, got {value}."
            )


def validate_myth_protopnet_config(
    base_config: argparse.Namespace,
) -> None:
    """
    Validate the architectural/training choices of the MyTH ProtoPNet path.

    Prototype activation and data augmentation are deliberately left
    configurable.
    """
    if base_config.model.readout_type != "linear":
        raise ValueError(
            "MyTH ProtoPNet requires model.readout-type=linear."
        )

    if base_config.model.distance != "l2":
        raise ValueError(
            "MyTH ProtoPNet requires model.distance=l2."
        )

    if base_config.model.add_on_layers_type != "regular":
        raise ValueError(
            "MyTH ProtoPNet requires model.add-on-layers-type=regular."
        )

    if not base_config.model.class_specific:
        raise ValueError(
            "MyTH ProtoPNet requires class-specific prototypes."
        )

    if str(base_config.optimizer.name).lower() != "adam":
        raise ValueError(
            "MyTH ProtoPNet requires optimizer.name=adam."
        )


def get_scheduler_training_epochs(
    args: argparse.Namespace,
    base_config: argparse.Namespace,
) -> int:
    """
    Scheduler horizon used by the existing PixPNet runtime.

    MyTH ProtoPNet does not use this scheduler, but make_client_config()
    still expects the resolved value.
    """
    if args.federation_mode == "baseline_pixpnet" or args.federation_mode in PARTIAL_AGGREGATION_MODES:
        return args.num_rounds * args.local_epochs

    if args.federation_mode in ("myth_gm", "myth_pm"):
        return (
            base_config.train.warm_epochs
            + max(0, args.num_rounds - 1)
            * base_config.train.joint_epochs
        )

    raise NotImplementedError(
        f"Scheduler horizon not implemented for "
        f"federation.mode={args.federation_mode}."
    )


def run_myth_pm_rounds(clients, num_rounds: int, experiment_root: Path) -> None:
    """MyTH-PM: local warm/joint, shared aggregation, local push and last."""
    for round_index in range(num_rounds):
        print(f"\n===== MYTH-PM ROUND {round_index + 1}/{num_rounds} =====")

        round_dir = experiment_root / f"round_{round_index:03d}"
        round_dir.mkdir(parents=True, exist_ok=True)

        preagg_paths = []

        # 1. Local training: warm at round 0, joint afterwards.
        for client in clients:
            client_dir = round_dir / f"client_{client.client_id}"
            preagg_path = client_dir / "local_preagg.ckpt"

            print(f"\n[myth_pm] client={client.client_id} pre-aggregation training")
            client.train_preaggregation(round_index=round_index, checkpoint_path=preagg_path)
            preagg_paths.append(preagg_path)

        # 2. Server: aggregate only prototype vectors and last-layer weights.
        shared_path = round_dir / "global_shared.pt"
        shared_state = aggregate_myth_pm_checkpoints(
            checkpoint_paths=preagg_paths,
            output_state_dict_path=shared_path,
        )
        print(f"[myth_pm] Saved shared parameters: {shared_path}")

        # 3. Broadcast, followed by local personalization.
        for client in clients:
            client.load_shared_state(shared_state)

            personalized_path = round_dir / f"client_{client.client_id}" / "local_personalized.ckpt"

            print(f"\n[myth_pm] client={client.client_id} post-aggregation personalization")
            client.personalize_round(round_index=round_index, checkpoint_path=personalized_path)


def run_partial_rounds(clients, args, experiment_root: Path) -> None:
    """Local PixPNet training, selective FedAvg and optional post-aggregation personalization."""
    fedavg_weights = None
    for round_index in range(args.num_rounds):
        print(f"\n===== {args.federation_mode.upper()} ROUND {round_index + 1}/{args.num_rounds} =====")
        round_dir = experiment_root / f"round_{round_index:03d}"
        round_dir.mkdir(parents=True, exist_ok=True)
        preagg_paths = []

        # 1. Local PixPNet training.
        for client in clients:
            preagg_path = round_dir / f"client_{client.client_id}" / "local_preagg.ckpt"
            print(f"\n[partial] client={client.client_id} pre-aggregation training")

            client.train_round(
                round_index=round_index,
                local_epochs=args.local_epochs,
                warmup_epochs_first_round=args.warmup_epochs_first_round,
                checkpoint_path=preagg_path,
                federation_mode=args.federation_mode,
            )
            preagg_paths.append(preagg_path)

        # 2. Server: aggregate only the parameters selected by federation.mode.
        if round_index == 0:
            fedavg_weights = get_fedavg_weights(clients)

        shared_path = round_dir / "global_shared.pt"
        shared_state = aggregate_partial_checkpoints(
            checkpoint_paths=preagg_paths,
            output_state_dict_path=shared_path,
            mode=args.federation_mode,
            weights=fedavg_weights,
        )
        print(f"[partial] Saved shared parameters: {shared_path}")

        # 3. Broadcast and optional post-aggregation push/readout optimization.
        for client in clients:
            client.load_shared_state(shared_state, mode=args.federation_mode)
            personalized_path = round_dir / f"client_{client.client_id}" / "local_personalized.ckpt"

            if args.post_aggregation_push:
                print(f"[partial] client={client.client_id} post-aggregation personalization")
                client.personalize_after_aggregation(personalized_path)
            else:
                client.save_personalized_checkpoint(personalized_path)

            print(f"[partial] Saved personalized client {client.client_id}: {personalized_path}")

def main() -> None:
    if configured_federation_mode() == "fedadapterproto":
        from scripts_federation.run_fedadapterproto import main as run_fedadapterproto

        run_fedadapterproto()
        return

    args = parse_cli()

    if "{client_id}" not in args.client_root_template:
        raise ValueError(
            "--client-root-template must contain '{client_id}'."
        )

    experiment_root = args.output_root / args.experiment_name
    if experiment_root.exists():
        raise FileExistsError(f"Experiment '{args.experiment_name}' already exists at {experiment_root}. "
                            "Please choose a different experiment-name.")
    experiment_root.mkdir(parents=True, exist_ok=False)

    # Redirect training output to the experiment log.
    sys.stdout.flush()
    sys.stderr.flush()

    with (experiment_root / "training.log").open("a", encoding="utf-8") as log_file:
        os.dup2(log_file.fileno(), sys.stdout.fileno())
        os.dup2(log_file.fileno(), sys.stderr.fileno())

    if args.assignments_json is not None:
        shutil.copy2(
            args.assignments_json,
            experiment_root / "assignments.json",
        )

    base_config = load_protonet_config(
        config_path=args.config,
        project_root=PROJECT_ROOT,
    )
    deterministic = configure_determinism(base_config)
    print(f"[reproducibility] deterministic={deterministic} | seed={base_config.seed} | "
          f"PYTHONHASHSEED={os.environ.get('PYTHONHASHSEED')} | "
          f"CUBLAS_WORKSPACE_CONFIG={os.environ.get('CUBLAS_WORKSPACE_CONFIG')} | "
          f"torch={torch.__version__} | CUDA={torch.version.cuda}", flush=True)

    if args.save_local_every > 0:
        base_config.train.save_local_every = args.save_local_every

    if args.post_aggregation_push:
        if args.federation_mode not in PARTIAL_AGGREGATION_MODES:
            raise ValueError("Post-aggregation push is currently supported only for partial aggregation.")
        if not base_config.train.push_prototypes:
            raise ValueError("Post-aggregation push requires train.push_prototypes=True.")

    local_model = getattr(
        base_config,
        "local_model",
        "pixpnet",
    )

    if local_model == "fedadapterproto":
        raise ValueError("Set federation.mode: fedadapterproto in the federation YAML to train FedAdapterProto.")

    if local_model == "protopnet" and args.federation_mode not in ("myth_gm", "myth_pm"):
        raise NotImplementedError("ProtoPNet currently supports only myth_gm and myth_pm.")

    if args.federation_mode == "myth_pm" and local_model != "protopnet":
        raise NotImplementedError("MyTH-PM is currently implemented only for ProtoPNet.")

    shutil.copy2(
        Path(args.fed_config),
        experiment_root / "fed_config.yaml",
    )

    if args.federation_mode in ("myth_gm", "myth_pm"):
        validate_myth_gm_config(base_config, federation_mode=args.federation_mode)

        if local_model == "protopnet":
            validate_myth_protopnet_config(base_config)

    fedavg_weights = None  # MyTH-GM and MyTH-PM keep equal-weight averaging.

    if args.federation_mode == "myth_gm":
        print(
            f"[myth_gm] local_model={local_model}"
        )
        print(
            "[myth_gm] real_push=False"
        )
        print(
            "[myth_gm] aggregation=full_model_equal_weight"
        )

        if args.assignments_json is not None:
            print(
                "[myth_gm] assignments-json is ignored for "
                "aggregation weights"
            )
    elif args.federation_mode == "myth_pm":
        print("[myth_pm] local_model=protopnet")
        print("[myth_pm] real_push=True (round >= 1)")
        print("[myth_pm] aggregation=prototypes_and_last_layer_equal_weight")

        if args.assignments_json is not None:
            print("[myth_pm] assignments-json is ignored for aggregation weights")

    total_training_epochs = get_scheduler_training_epochs(
        args=args,
        base_config=base_config,
    )

    # Existing configs stay completely on the old runtime.
    runtime_cls = ClientRuntime

    if local_model == "protopnet":
        from scripts_federation.myth_protopnet import (
            MyTHProtoPNetClientRuntime,
        )

        runtime_cls = MyTHProtoPNetClientRuntime

    # --------------------------------------------------------------
    # Build one persistent runtime per client.
    # --------------------------------------------------------------

    clients = []

    for client_id in range(
        args.num_clients
    ):
        client_config = make_client_config(
            base_config=base_config,
            client_id=client_id,
            client_root_template=args.client_root_template,
            log_dir=experiment_root,
            total_training_epochs=total_training_epochs,
            federation_mode=args.federation_mode,
        )

        if args.federation_mode in PARTIAL_AGGREGATION_MODES:
            client_config.train.post_aggregation_push = args.post_aggregation_push

        if client_id == 0:
            client_config_path = (
                experiment_root
                / "local_client_config.yaml"
            )

            with client_config_path.open(
                "w",
                encoding="utf-8",
            ) as file:
                yaml_dump(
                    nested_ns_to_nested_dict(
                        client_config
                    ),
                    file,
                    indent=4,
                )

        clients.append(
            runtime_cls(
                client_id=client_id,
                config=client_config,
                num_workers=args.num_workers,
            )
        )

    # --------------------------------------------------------------
    # All clients start from exactly the same model.
    # --------------------------------------------------------------

    initial_global_state = {
        key: value.detach().cpu().clone()
        for key, value in clients[0].model.state_dict().items()
    }

    if args.federation_mode == "myth_pm":
        initial_shared_state = {
            key: initial_global_state[key]
            for key in MYTH_PM_SHARED_KEYS
        }

        for client in clients[1:]:
            client.load_shared_state(initial_shared_state)

        run_myth_pm_rounds(
            clients=clients,
            num_rounds=args.num_rounds,
            experiment_root=experiment_root,
        )

        print("\nMyTH-PM federated training completed.")
        return

    for client in clients[1:]:
        client.load_global_state(initial_global_state)

    if args.federation_mode in PARTIAL_AGGREGATION_MODES:
        run_partial_rounds(
            clients=clients,
            args=args,
            experiment_root=experiment_root,
        )
        print("\nPartial federated training completed.")
        return

    global_state_dict = initial_global_state

    # ==============================================================
    # COMMUNICATION ROUNDS
    # ==============================================================

    for round_index in range(
        args.num_rounds
    ):
        print(
            f"\n===== FEDERATED ROUND "
            f"{round_index + 1}/{args.num_rounds} ====="
        )

        round_dir = (
            experiment_root
            / f"round_{round_index:03d}"
        )

        round_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        local_checkpoint_paths: list[Path] = []

        # ----------------------------------------------------------
        # Local training
        # ----------------------------------------------------------

        for client in clients:
            print(
                f"\n--- Client {client.client_id} "
                f"(round {round_index}) ---"
            )

            # Only model state is overwritten.
            # Optimizer/runtime state remains client-local and persistent.
            client.load_global_state(
                global_state_dict
            )

            local_checkpoint_path = (
                round_dir
                / f"client_{client.client_id}"
                / "local_last.ckpt"
            )

            client.train_round(
                round_index=round_index,
                local_epochs=args.local_epochs,
                warmup_epochs_first_round=(
                    args.warmup_epochs_first_round
                ),
                checkpoint_path=local_checkpoint_path,
                federation_mode=args.federation_mode,
            )

            local_checkpoint_paths.append(
                local_checkpoint_path
            )

        # ----------------------------------------------------------
        # Server aggregation
        # ----------------------------------------------------------

        global_checkpoint_path = (
            round_dir
            / "global.ckpt"
        )

        global_state_dict_path = (
            round_dir
            / "global.state_dict.pt"
        )

        if args.federation_mode == "myth_gm":
            print(
                f"[myth_gm][round {round_index}] "
                "aggregation=full_model_equal_weight"
            )

        if args.federation_mode == "baseline_pixpnet" and round_index == 0:
            fedavg_weights = get_fedavg_weights(clients)

        aggregate_checkpoints(
            checkpoint_paths=local_checkpoint_paths,
            output_checkpoint_path=global_checkpoint_path,
            output_state_dict_path=global_state_dict_path,
            weights=fedavg_weights,
        )

        global_state_dict = torch.load(
            global_state_dict_path,
            map_location="cpu",
            weights_only=False,
        )

        print(
            f"\nSaved global checkpoint: "
            f"{global_checkpoint_path}"
        )

        print(
            f"Saved global state_dict: "
            f"{global_state_dict_path}"
        )

    print(
        "\nFederated training completed."
    )


if __name__ == "__main__":
    main()
