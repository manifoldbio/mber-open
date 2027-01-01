import argparse
from contextlib import contextmanager, ExitStack
import time


def parse_args():
    """
    Parse command line arguments for the VHH binder design protocol.

    Returns:
        Namespace: Parsed command line arguments.
    """
    parser = argparse.ArgumentParser(description="VHH Binder Design Protocol")
    parser.add_argument("--output_dir", type=str, required=True, help="Output directory")
    parser.add_argument("--target_id", type=str, required=True, help="Target protein ID (e.g., PDB ID)")
    parser.add_argument("--target_name", type=str, required=True, help="Name of the target protein")
    parser.add_argument("--masked_binder_seq", type=str, required=True, help="Masked sequence of the binder")
    parser.add_argument("--region", type=str, default=None, help="Region of the target protein to focus on")
    parser.add_argument("--target_hotspot_residues", type=str, default=None, help="Specific hotspot residues to use")

    return parser.parse_args()


def _new_state(**inputs):
    from mber.utils.runtime import (
        configure_jax_compilation_cache, preserve_xla_flags, set_jax_preallocate_false,
    )

    set_jax_preallocate_false()
    configure_jax_compilation_cache()
    with preserve_xla_flags():
        from mber_protocols.stable.VHH_binder_design.state import DesignState, TemplateData

    return DesignState(template_data=TemplateData(**inputs))


@contextmanager
def _modules(
    *, aux_device="auto", generate_animation=True, relax_accepted_only=False, accept_binder=None,
    afm_af2="auto", afm_backend="auto",
):
    """Keep models resident and release them even if initialization fails."""
    from mber_protocols.stable.VHH_binder_design import (
        TemplateModule, TrajectoryModule, EvaluationModule,
    )
    from mber_protocols.stable.VHH_binder_design.config import (
        EnvironmentConfig, EvaluationConfig, LossConfig, ModelConfig, TemplateConfig, TrajectoryConfig,
    )

    env = EnvironmentConfig(afm_af2=afm_af2, afm_backend=afm_backend)
    models, loss = ModelConfig(), LossConfig()
    cfg = EvaluationConfig(aux_device=aux_device, relax_accepted_only=relax_accepted_only)
    with ExitStack() as stack:
        template = TemplateModule(TemplateConfig(aux_device=aux_device), env, keep_models=True)
        stack.callback(template.teardown, release_shared=True)
        trajectory = TrajectoryModule(
            models, loss, TrajectoryConfig(generate_animation=generate_animation), env, keep_models=True
        )
        stack.callback(trajectory.teardown, release_shared=True)
        evaluation = EvaluationModule(
            models, loss, cfg, env, keep_models=True, accept_binder=accept_binder
        )
        stack.callback(evaluation.teardown, release_shared=True)
        try:
            yield template, trajectory, evaluation
        finally:
            # Detach borrowed references. The template owns and releases both models.
            for name in tuple(evaluation._shared_attrs):
                evaluation._detach_or_release(name)


def _run_trajectory(state, template, trajectory, evaluation):
    for module in (template, trajectory):
        module.setup(state)
        state = module.run(state)
        module.teardown(state)

    if state.trajectory_data.early_stop or not state.trajectory_data.final_seqs:
        print("Skipping evaluation (early stop or no final sequences).")
        return state

    cfg = evaluation.config
    evaluation._share_aux_model(
        "esm_model", cfg.plm_model,
        template.esm_model if cfg.plm_model == template.config.plm_model else None,
    )
    evaluation._share_aux_model(
        "monomer_folding_model", cfg.monomer_folding_model,
        template.folding_model if cfg.monomer_folding_model == template.config.folding_model else None,
    )

    evaluation.setup(state)
    state = evaluation.run(state)
    evaluation.teardown(state)
    return state


def main(
    output_dir: str,
    target_id: str,
    target_name: str,
    masked_binder_seq: str,
    region: str = None,
    target_hotspot_residues: str = None
):
    """
    Run the VHH binder design protocol. This implementation follows the same process as the example in `template_trajectory_evaluation_example_PDL1.ipynb`.
    """
    from mber.utils.afm import configure_afm_pre_jax

    start_time = time.time()
    configure_afm_pre_jax()
    state = _new_state(
        target_id=target_id, target_name=target_name, masked_binder_seq=masked_binder_seq,
        region=region, target_hotspot_residues=target_hotspot_residues,
    )
    with _modules() as (template, trajectory, evaluation):
        state = _run_trajectory(state, template, trajectory, evaluation)
    state.to_dir(output_dir)
    print(f"Design completed for {target_name} and saved to {output_dir}. Design time: {time.time() - start_time} seconds")
