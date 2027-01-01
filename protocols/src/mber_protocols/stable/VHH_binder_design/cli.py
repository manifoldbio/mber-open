from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import replace
import csv
import json
import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Optional

try:
    import yaml  # type: ignore
    _HAS_YAML = True
except Exception:
    _HAS_YAML = False

from mber_protocols.stable.VHH_binder_design.pipeline import _modules, _new_state, _run_trajectory

if TYPE_CHECKING:
    from mber_protocols.stable.VHH_binder_design.state import DesignState


DEFAULT_MASKED_VHH = (
    "EVQLVESGGGLVQPGGSLRLSCAASG*********WFRQAPGKEREF***********NADSVKGRFTISRDNAKNTLYLQMNSLRAEDTAVYYC************WGQGTLVTVSS"
)

DEFAULT_NUM_ACCEPTED = 100
DEFAULT_MAX_TRAJ = 10000
DEFAULT_MIN_IPTM = 0.75
DEFAULT_MIN_PLDDT = 0.70


def _load_settings(path: str) -> Dict[str, Any]:
    with open(path, "r") as f:
        text = f.read()
    if (path.endswith(".yml") or path.endswith(".yaml")) and _HAS_YAML:
        return yaml.safe_load(text)
    return json.loads(text)


def _ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def _next_template_data(inputs):
    """Copy mutable inputs verbatim, with separate logs and timings for each run."""
    return deepcopy(replace(inputs, logs=[], timings={}))


def _normalize_hotspots(hotspots: Optional[Any]) -> Optional[str]:
    if hotspots is None:
        return None
    if isinstance(hotspots, str):
        if not hotspots.strip():
            return None
        return ",".join([h.strip() for h in hotspots.split(",") if h.strip()])
    if isinstance(hotspots, (list, tuple)):
        return ",".join([str(h).strip() for h in hotspots if str(h).strip()])
    return None


def _write_csv_header(csv_path: str) -> None:
    if os.path.exists(csv_path) and os.path.getsize(csv_path) > 0:
        return
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "trajectory_name",
            "binder_index",
            "binder_seq",
            "i_ptm",
            "plddt",
            "ptm",
            "complex_pdb_path",
            "relaxed_pdb_path",
        ])


def _count_existing_accepted(csv_path: str) -> int:
    """Count the number of existing accepted designs in the CSV."""
    if not os.path.exists(csv_path):
        return 0
    try:
        with open(csv_path, "r", newline="") as f:
            reader = csv.reader(f)
            # Skip header
            next(reader, None)
            # Count rows
            return sum(1 for _ in reader)
    except Exception:
        return 0


def _save_accepted_pdbs(
    output_dir: str,
    trajectory_name: str,
    binder_index: int,
    i_ptm: float,
    complex_pdb: Optional[str],
    relaxed_pdb: Optional[str],
) -> Dict[str, Optional[str]]:
    accepted_dir = os.path.join(output_dir, "Accepted")
    _ensure_dir(accepted_dir)

    saved: Dict[str, Optional[str]] = {"complex": None, "relaxed": None}

    if complex_pdb:
        fname = f"{trajectory_name}_binder-{binder_index}_iptm-{i_ptm:.4f}_complex.pdb"
        path = os.path.join(accepted_dir, fname)
        with open(path, "w") as f:
            f.write(complex_pdb)
        saved["complex"] = path

    if relaxed_pdb:
        fname = f"{trajectory_name}_binder-{binder_index}_iptm-{i_ptm:.4f}_relaxed.pdb"
        path = os.path.join(accepted_dir, fname)
        with open(path, "w") as f:
            f.write(relaxed_pdb)
        saved["relaxed"] = path

    return saved


def _append_csv(
    csv_path: str,
    trajectory_name: str,
    binder_index: int,
    binder_seq: Optional[str],
    i_ptm: Optional[float],
    plddt: Optional[float],
    ptm: Optional[float],
    complex_path: Optional[str],
    relaxed_path: Optional[str],
) -> None:
    with open(csv_path, "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            trajectory_name,
            binder_index,
            binder_seq or "",
            f"{i_ptm:.4f}" if isinstance(i_ptm, float) else "",
            f"{plddt:.4f}" if isinstance(plddt, float) else "",
            f"{ptm:.4f}" if isinstance(ptm, float) else "",
            complex_path or "",
            relaxed_path or "",
        ])


def _parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        "mber-vhh",
        description=(
            "Run VHH binder design using a simple settings file or flags.\n"
            "Required flags (if no --settings): --input-pdb, --output-dir, --chains.\n"
            f"Defaults: num-accepted={DEFAULT_NUM_ACCEPTED}, max-trajectories={DEFAULT_MAX_TRAJ}, min-iptm={DEFAULT_MIN_IPTM}, min-plddt={DEFAULT_MIN_PLDDT}.\n"
            "Examples:\n"
            "  mber-vhh --settings /path/settings.yml\n"
            "  mber-vhh --input-pdb /abs/PDL1.pdb --output-dir /abs/out --chains A --hotspots A56 --num-accepted 50\n"
            "  mber-vhh --interactive\n"
        ),
    )
    p.add_argument("--settings", "-s", help="Path to YAML or JSON settings file")
    p.add_argument("--input-pdb", help="Path/ID of target (local PDB, PDB code, UniProt ID, or s3://...")
    p.add_argument("--output-dir", help="Output directory")
    p.add_argument("--target-name", help="Optional target name (defaults to PDB filename stem)", default=None)
    p.add_argument("--chains", help="Target chains, e.g. 'A' or 'A,B'")
    p.add_argument("--hotspots", help="Optional hotspots, e.g. 'A56' or 'A56,B20'", default=None)
    p.add_argument("--num-accepted", type=int, default=DEFAULT_NUM_ACCEPTED, help=f"Desired number of accepted designs (default {DEFAULT_NUM_ACCEPTED})")
    p.add_argument("--max-trajectories", type=int, default=DEFAULT_MAX_TRAJ, help=f"Max trajectories to attempt (default {DEFAULT_MAX_TRAJ})")
    p.add_argument("--min-iptm", type=float, default=DEFAULT_MIN_IPTM, help=f"Minimum iPTM to accept (default {DEFAULT_MIN_IPTM})")
    p.add_argument("--min-plddt", type=float, default=DEFAULT_MIN_PLDDT, help=f"Minimum pLDDT to accept (default {DEFAULT_MIN_PLDDT})")
    p.add_argument("--no-animations", action="store_true", help="Skip saving animated trajectory HTML files to save space")
    p.add_argument("--no-pickle", action="store_true", help="Skip saving design_state.pickle files to save space")
    p.add_argument("--no-png", action="store_true", help="Skip saving PNG plots (e.g., pssm_logits.png) to save space")
    p.add_argument(
        "--relax-accepted-only",
        action="store_true",
        default=False,
        help="Skip AMBER relaxation for candidates failing pre-relax iPTM/pLDDT filters",
    )
    p.add_argument(
        "--aux-device",
        choices=["auto", "cuda", "cpu"],
        default="auto",
        help="Device for auxiliary PyTorch models (ESM2/NBB2): auto, cuda, or cpu (default auto)",
    )
    p.add_argument(
        "--ariax-formers",
        choices=["auto", "on", "off"],
        default=None,
        help="Optional ariax-formers AF2-Multimer acceleration: auto, on, or off (default auto)",
    )
    p.add_argument(
        "--ariax-backend",
        choices=["auto", "cuda", "tpu", "metal"],
        default=None,
        help="Backend for optional ariax-formers acceleration: auto, cuda, tpu, or metal (default auto)",
    )
    p.add_argument("--interactive", action="store_true", help="Prompt for required values with defaults shown")
    args = p.parse_args(argv)
    # Keep an explicit --ariax-formers auto distinct from an omitted flag.
    args.settings_cfg = _load_settings(args.settings) if args.settings else {}
    args.ariax_formers, args.ariax_backend = _resolve_afm_opts(args, args.settings_cfg)
    return args


def _prompt(text: str, default: Optional[str] = None) -> str:
    hint = f" [{default}]" if default is not None else ""
    resp = input(f"{text}{hint}: ").strip()
    return resp if resp else (default or "")


def _isatty_stdin() -> bool:
    try:
        return sys.stdin.isatty()
    except Exception:
        return False


def _collect_interactive() -> Dict[str, Any]:
    print("\nMBER VHH Interactive Setup\n")
    input_pdb = _prompt("Enter path/ID to target PDB", None)
    while not input_pdb:
        input_pdb = _prompt("Enter path/ID to target PDB", None)

    output_dir = _prompt("Enter output directory", os.path.join(os.getcwd(), "mber_vhh_out"))
    target_name = _prompt("Enter target name [leave empty to use PDB filename]", "")
    chains = _prompt("Enter target chains (e.g., A or A,B)", "A")
    hotspots = _prompt("Enter hotspot(s) (e.g., A56 or A56,B20) [leave empty for none]", "")
    num_accepted = _prompt(f"Desired number of accepted designs (default {DEFAULT_NUM_ACCEPTED})", str(DEFAULT_NUM_ACCEPTED))
    max_traj = _prompt(f"Maximum number of trajectories (default {DEFAULT_MAX_TRAJ})", str(DEFAULT_MAX_TRAJ))
    min_iptm = _prompt(f"Minimum iPTM threshold (default {DEFAULT_MIN_IPTM})", str(DEFAULT_MIN_IPTM))
    min_plddt = _prompt(f"Minimum pLDDT threshold (default {DEFAULT_MIN_PLDDT})", str(DEFAULT_MIN_PLDDT))
    
    skip_animations = _prompt("Skip saving animations? (y/N)", "N").lower() in ("y", "yes")
    skip_pickle = _prompt("Skip saving pickle files? (y/N)", "N").lower() in ("y", "yes")
    skip_png = _prompt("Skip saving PNG plots? (y/N)", "N").lower() in ("y", "yes")

    cfg: Dict[str, Any] = {
        "output": {"dir": output_dir, "skip_animations": skip_animations, "skip_pickle": skip_pickle, "skip_png": skip_png},
        "target": {"pdb": input_pdb, "name": target_name or None, "chains": chains, "hotspots": hotspots or None},
        "stopping": {"num_accepted": int(num_accepted), "max_trajectories": int(max_traj)},
        "filters": {"min_iptm": float(min_iptm), "min_plddt": float(min_plddt)},
    }
    return cfg


def _merge_flags_into_cfg(args: argparse.Namespace) -> Optional[Dict[str, Any]]:
    if args.settings:
        return None
    if not (args.input_pdb and args.output_dir and args.chains):
        return None
    cfg: Dict[str, Any] = {
        "output": {
            "dir": args.output_dir,
            "skip_animations": args.no_animations,
            "skip_pickle": args.no_pickle,
            "skip_png": args.no_png,
        },
        "target": {
            "pdb": args.input_pdb,
            "name": args.target_name,
            "chains": args.chains,
            "hotspots": args.hotspots,
        },
        "stopping": {
            "num_accepted": int(args.num_accepted),
            "max_trajectories": int(args.max_trajectories),
        },
        "filters": {
            "min_iptm": float(args.min_iptm),
            "min_plddt": float(args.min_plddt),
        },
    }
    return cfg


def _resolve_afm_opts(args: argparse.Namespace, cfg: Dict[str, Any]) -> tuple[str | bool, str]:
    section = cfg.get("acceleration") or {}
    if not isinstance(section, dict):
        raise ValueError("The acceleration setting must be a mapping.")

    def option(flag, key, alias):
        if flag is not None:
            return flag
        for settings in (section, cfg):
            for name in (key, alias):
                if settings.get(name) is not None:
                    return settings[name]
        return "auto"

    return (option(args.ariax_formers, "ariax_formers", "afm_af2"),
            option(args.ariax_backend, "ariax_backend", "afm_backend"))


def _build_state_from_cfg(cfg: Dict[str, Any]) -> Dict[str, Any]:
    out_cfg = cfg["output"]
    out_dir = out_cfg["dir"]
    tgt = cfg["target"]
    binder = cfg.get("binder", {}) or {}
    stopping = cfg.get("stopping", {})
    filters = cfg.get("filters", {})

    chains_str = str(tgt.get("chains", "A"))
    region = chains_str  # region string supports "A" or "A,B"
    hotspots = _normalize_hotspots(tgt.get("hotspots"))

    num_accepted = int(stopping.get("num_accepted", DEFAULT_NUM_ACCEPTED))
    max_trajectories = int(stopping.get("max_trajectories", DEFAULT_MAX_TRAJ))
    min_iptm = float(filters.get("min_iptm", DEFAULT_MIN_IPTM))
    min_plddt = float(filters.get("min_plddt", DEFAULT_MIN_PLDDT))

    # Use provided target name or default to PDB filename stem
    target_name = tgt.get("name") or str(Path(str(tgt["pdb"]).split("/")[-1]).stem)
    
    # Use provided masked sequence or default
    masked_sequence = binder.get("masked_sequence") or DEFAULT_MASKED_VHH
    
    state = _new_state(
        target_id=str(tgt["pdb"]), target_name=target_name, masked_binder_seq=masked_sequence,
        region=region, target_hotspot_residues=hotspots,
    )

    return {
        "output_dir": out_dir,
        "num_accepted": num_accepted,
        "max_trajectories": max_trajectories,
        "min_iptm": min_iptm,
        "min_plddt": min_plddt,
        "skip_animations": out_cfg.get("skip_animations", False),
        "skip_pickle": out_cfg.get("skip_pickle", False),
        "skip_png": out_cfg.get("skip_png", False),
        "state": state,
    }


def _passes_filters(binder, min_iptm: float, min_plddt: float) -> bool:
    return (binder.i_ptm is not None and binder.plddt is not None
            and float(binder.i_ptm) >= min_iptm and float(binder.plddt) >= min_plddt)


def _save_run_state(output_dir: str, state: DesignState, skip_animations: bool = False, skip_pickle: bool = False, skip_png: bool = False) -> str:
    traj_name = state.trajectory_data.trajectory_name or "trajectory"
    run_dir = os.path.join(output_dir, "runs", traj_name)
    _ensure_dir(run_dir)
    # Save the state with gating to avoid writing unwanted files
    state.to_dir(
        run_dir,
        save_pickle=not skip_pickle,
        save_png=not skip_png,
        save_animations=not skip_animations,
    )
    
    return run_dir


def main() -> None:
    args = _parse_args()

    if args.settings:
        cfg = args.settings_cfg
    elif args.interactive:
        cfg = _collect_interactive()
    else:
        flags_cfg = _merge_flags_into_cfg(args)
        if flags_cfg is None and _isatty_stdin():
            print("\nMissing required flags and no --settings provided. Entering interactive mode...\n")
            cfg = _collect_interactive()
        elif flags_cfg is None:
            print(
                "Error: provide --settings PATH or use required flags --input-pdb, --output-dir, --chains (run in a TTY to be prompted).",
                file=sys.stderr,
            )
            sys.exit(2)
        else:
            cfg = flags_cfg

    from mber.utils.afm import configure_afm_pre_jax

    acceleration = dict(afm_af2=args.ariax_formers, afm_backend=args.ariax_backend)
    configure_afm_pre_jax(acceleration)
    built = _build_state_from_cfg(cfg)
    output_dir = built["output_dir"]
    num_accepted = built["num_accepted"]
    max_trajectories = built["max_trajectories"]
    min_iptm = built["min_iptm"]
    min_plddt = built["min_plddt"]
    state = built["state"]
    skip_animations = args.no_animations or built["skip_animations"]
    skip_pickle = args.no_pickle or built["skip_pickle"]
    skip_png = args.no_png or built["skip_png"]

    _ensure_dir(output_dir)
    accepted_csv = os.path.join(output_dir, "accepted.csv")
    _write_csv_header(accepted_csv)

    # Count existing accepted designs for resume support
    existing_accepted = _count_existing_accepted(accepted_csv)
    remaining_needed = max(0, num_accepted - existing_accepted)
    
    if existing_accepted > 0:
        print(f"Found {existing_accepted} existing accepted designs. Need {remaining_needed} more to reach target of {num_accepted}.")
    
    if remaining_needed == 0:
        print(f"Target of {num_accepted} accepted designs already reached. Exiting.")
        return

    print(
        f"Running VHH design: output={output_dir}, chains={state.template_data.region}, hotspots={state.template_data.target_hotspot_residues or 'None'}, "
        f"target_accepted={num_accepted}, existing={existing_accepted}, remaining={remaining_needed}, "
        f"max_trajectories={max_trajectories} (default {DEFAULT_MAX_TRAJ}), "
        f"min_iptm={min_iptm} (default {DEFAULT_MIN_IPTM}), min_plddt={min_plddt} (default {DEFAULT_MIN_PLDDT}), "
        f"relax_accepted_only={args.relax_accepted_only}, aux_device={args.aux_device}"
    )

    def accept(binder):
        return _passes_filters(binder, min_iptm, min_plddt)

    accepted_count = traj_count = 0
    # Only inputs survive a trajectory. Preserve the first automatically chosen hotspots.
    inputs = state.template_data

    with _modules(
        aux_device=args.aux_device, generate_animation=not skip_animations,
        relax_accepted_only=args.relax_accepted_only,
        accept_binder=accept, **acceleration,
    ) as (template, trajectory, evaluation):
        while traj_count < max_trajectories and accepted_count < remaining_needed:
            traj_count += 1
            run_state = type(state)(template_data=_next_template_data(inputs))
            run_state = _run_trajectory(run_state, template, trajectory, evaluation)
            inputs.target_hotspot_residues = deepcopy(run_state.template_data.target_hotspot_residues)
            _save_run_state(output_dir, run_state, skip_animations, skip_pickle, skip_png)

            name = run_state.trajectory_data.trajectory_name or f"traj_{traj_count}"
            for idx, binder in enumerate(run_state.evaluation_data.binders):
                if accepted_count >= remaining_needed:
                    break
                if not accept(binder):
                    continue
                paths = _save_accepted_pdbs(
                    output_dir, name, idx, float(binder.i_ptm), binder.complex_pdb, binder.relaxed_pdb,
                )
                _append_csv(
                    accepted_csv, name, idx, binder.binder_seq, float(binder.i_ptm),
                    float(binder.plddt), binder.ptm, paths["complex"], paths["relaxed"],
                )
                accepted_count += 1

    total_accepted = existing_accepted + accepted_count
    print(f"Accepted designs: {accepted_count} new + {existing_accepted} existing = {total_accepted} total after {traj_count} trajectories. Results in {output_dir}")


if __name__ == "__main__":
    main()


