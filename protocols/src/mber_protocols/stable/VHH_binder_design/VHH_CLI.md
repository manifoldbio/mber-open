## mBER VHH CLI – quick start

This guide shows how to run the VHH binder design protocol using a simple CLI, either with a settings file, flags, or an interactive prompt.

### Prerequisites
- Install the protocols package (adds the `mber-vhh` command):
```bash
# from repo root
pip install -e protocols
```
- Download model weights (~9GB):
```bash
bash download_weights.sh
```

### Option 1: Use the example settings file (recommended)
An example PDL1 target and settings file are included. You can run them as-is:
```bash
mber-vhh --settings ./protocols/src/mber_protocols/stable/VHH_binder_design/examples/vhh_settings_example.yml
```
The example references:
- Target PDB: `./protocols/src/mber_protocols/stable/VHH_binder_design/examples/PDL1.pdb`
- Output: `./output/vhh_pdl1_A56`

### Option 2: Flags-only (no file)
When not using `--settings`, three flags are required: `--input-pdb`, `--output-dir`, `--chains`. All others are optional and have sensible defaults.
```bash
mber-vhh \
  --input-pdb ./protocols/src/mber_protocols/stable/VHH_binder_design/examples/PDL1.pdb \
  --output-dir ./output/vhh_pdl1_A56 \
  --target-name PDL1 \
  --chains A \
  --hotspots A56 \
  --num-accepted 100 \
  --max-trajectories 10000 \
  --min-iptm 0.75 \
  --min-plddt 0.70 \
  --no-animations \
  --no-pickle \
  --no-png \
  --aux-device auto
```
- Required (if not using `--settings`): `--input-pdb`, `--output-dir`, `--chains`
- Optional (defaults in parentheses): `--target-name` (PDB filename stem), `--hotspots` (none), `--num-accepted` (100), `--max-trajectories` (10000), `--min-iptm` (0.75), `--min-plddt` (0.70), `--no-animations` (off), `--no-pickle` (off), `--no-png` (off)

### Runtime options

OpenMM runs AMBER relaxation in memory on the GPU by default when its CUDA
platform is available. In the Python API, `use_gpu=None` selects CPU if CUDA
is unavailable or the environment device is `cpu`. Set `use_gpu=True` to
require CUDA or `use_gpu=False` to explicitly select CPU.

- AMBER relaxes every evaluated candidate by default. Use `--relax-accepted-only` to skip relaxation for candidates below either the iPTM or pLDDT threshold.
- `--aux-device` controls the ESM2 and NBB2 PyTorch models independently of OpenMM. The default `auto` moves each model to CUDA when available and back to CPU between uses. Choose `cuda` or `cpu` to keep those models on one device.
- `--no-animations` skips both generating and saving trajectory animations.
- If you omit `--hotspots`, the CLI reuses the first automatically selected hotspots for subsequent trajectories.
- `--ariax-formers` controls optional AF2-Multimer acceleration. The default `auto` silently skips an absent package. Use `on` to require it or `off` to disable it. `AFM_DISABLE=1` overrides this setting.
- `--ariax-backend` accepts `auto`, `cuda`, `tpu`, or `metal`. The default `auto` honors the shell's `AFM_BACKEND`.

CLI flags override the YAML settings below. The same keys also work at the top level.

```yaml
acceleration:
  ariax_formers: "auto"
  ariax_backend: "auto"
```

See the [installation instructions](../../../../../README.md#optional-af2-multimer-acceleration).
The optional package uses `LicenseRef-AriaxBio-SAL-1.2`. Review its
[LICENSE](https://github.com/cytokineking/ariax-formers/blob/main/LICENSE) and
[AGENTS.md](https://github.com/cytokineking/ariax-formers/blob/main/AGENTS.md)
for commercial-use and AI provider restrictions.

### Option 3: Interactive mode
Prompts for the same inputs with defaults shown:
```bash
mber-vhh --interactive
```
Prompts include example formats (e.g., hotspots like `A56` or `A56,B20`) and default values:
- num_accepted: 100
- max_trajectories: 10000
- min_iptm: 0.75
- min_plddt: 0.70

### Settings file schema (minimal)
YAML/JSON with only a few keys; all VHH protocol defaults remain unchanged:
```yaml
output:
  dir: /abs/path/out
  # Optional space-saving toggles (defaults shown)
  skip_animations: false
  skip_pickle: false
  skip_png: false
target:
  pdb: /abs/path/target.pdb          # or PDB code, UniProt ID, s3://...
  name: PDL1                         # optional; defaults to PDB filename stem
  chains: "A"                        # e.g., "A" or "A,B"
  hotspots: ["A56"]                  # optional, omit for automatic selection
binder:
  # Optional: customize VHH framework with masked CDRs (use '*' for design positions)
  # masked_sequence: "EVQLVESGGGLVQPGGSLRLSCAASG*********WFRQAPGKEREF***********NADSVKGRFTISRDNAKNTLYLQMNSLRAEDTAVYYC************WGQGTLVTVSS"
stopping:
  num_accepted: 100
  max_trajectories: 10000
filters:
  min_iptm: 0.75
  min_plddt: 0.70
```

Resume behavior
- If `accepted.csv` already has entries, the CLI counts them and only generates the remaining designs to reach `stopping.num_accepted`. If the target is already reached, it exits immediately.

### Outputs
Given `output_dir`, the CLI writes:
- `accepted.csv` – sequence and metrics for accepted designs
- `Accepted/` – complex/relaxed PDBs for accepted binders
- `runs/<trajectory_name>/` – full state for each trajectory (JSONs, PDBs, summary)

### Notes
- Chains accepts single or multiple chains (e.g., `A` or `A,B`).
- All VHH protocol defaults are preserved (losses, iterations, optimizer, models, etc.).
- Device defaults to GPU if available (standard mBER defaults). Ensure your CUDA device is visible.

### Help
```bash
mber-vhh -h
```

