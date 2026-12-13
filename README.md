# Neural Surrogate for Multilayer Gamma and Neutron Shielding

**A dual-head 3D Residual U-Net trained on Geant4 Monte Carlo simulations to predict the 3D dose
distribution and exit spectrum of layered radiation shields in milliseconds, with voxelwise
uncertainty and an inverse design tool built on top.**

Simulating one shield to about 4-5% noise takes minutes of CPU time, sometimes much longer. That is
acceptable for checking a design and too slow for searching through thousands. This project covers
the whole path: a custom Geant4 application, an automated data campaign, a physics-informed network,
validation against Monte Carlo, an optimizer and an interactive demo.

**Result.** On 60 unseen test shields, 93.7% (photons) and 96.2% (neutrons) of phantom voxels pass a
3% / 5 mm gamma test against Geant4, where Geant4's own noise limits a perfect model to 96.6% and
99.3%. Two shields found by the optimizer were then simulated in Geant4, and their phantom dose agreed with
the prediction within 3%. Thick shields hit by low-energy neutrons remain the weak spot; see
[Where the model fails](#where-the-model-fails).

[![Interactive 3D scene](docs/figures/scene.jpg)](https://ozgurdenizakgun.github.io/neural-radiation-shielding/)

**[Open the interactive 3D scene](https://ozgurdenizakgun.github.io/neural-radiation-shielding/)** in the browser. It is a single file (`docs/scene.html`) that also works offline.

```mermaid
flowchart LR
    A[Latin hypercube<br/>800 shields] --> B[Geant4 11.5<br/>C++ / MT]
    B --> C[Tensors<br/>4 x 72 x 16 x 16]
    C --> D[3D Residual U-Net<br/>dose + spectrum]
    D --> E[Validation<br/>gamma index, HVL/TVL]
    D --> F[Inverse design<br/>optimize.py]
    D --> G[Streamlit demo<br/>app.py]
    D --> H[3D scene<br/>scene.html]
    F -. winning design .-> B
```

## Scope

| | |
|---|---|
| Sources | Parallel beam, 4 cm radius; photons 0.5-3 MeV, neutrons 0.5-14.1 MeV, monoenergetic |
| Shields | 1-4 layers, 2-15 cm total: Pb, W, concrete, PE, PE + 5% B4C, PE + 20% B4C |
| Photon optical depth | At most 6; thicker shields cannot be scored within budget without variance reduction |
| Phantom | 20 cm of water directly behind the shield |
| Grid | 16 x 16 x 72 voxels of 10 x 10 x 5 mm |
| Outputs | Dose per primary [Gy], photon and neutron exit spectra (128 and 132 logarithmic bins) |

Predictions outside this range are extrapolation. The optimizer refuses to leave it and the demo
displays a warning.

## Physics and engineering highlights

**Four-channel physical encoding.** The network receives quantities instead of material labels:
effective atomic number, log density, a log interaction coefficient (total attenuation for photons,
thermal absorption for neutrons) and the log uncollided fluence from Beer-Lambert attenuation. Boron
is the reason for the third channel: PE and PE + 5% B4C have almost the same effective Z
(5.444 and 5.437), while their thermal absorption is 0.027 and 1.645 cm⁻¹. Normalization bounds are
fixed constants, so no statistics leak between data splits.

**Thermal scattering that survives a density change.** Geant4 matches S(α,β) data by name.
Rebuilding polyethylene with `BuildMaterialWithNewDensity` silently drops it, and the attenuation
coefficient at 0.0253 eV falls from 4.68 to 2.65 cm⁻¹. `MaterialFactory` builds the hydrogen as
`TS_H_of_*` at any density and recovers 4.681 cm⁻¹ against 4.680 for the NIST material.

**An energy reference that is valid for neutrons.** Capture reactions release binding energy, so
energy deposited plus leaked is not bounded by the source energy: the ratio is 1.46 in a composite
PE shield and 0.93 in a 9.8 MeV scenario, the latter probably because of (n,2n) reactions. The energy
term in the loss therefore targets the energy Geant4 actually deposited in the shield and the
phantom. For photons, the balance is checked on every run.

**Variance reduction from D4 symmetry.** Geometry and source share the eight symmetries of the
square, so each event is folded into one octant before its statistics are accumulated. With the grid
also coarsened from 5 mm, this cut the photon dose error from 21.4% to 4.5% at equal run time,
about 22 times less variance. The standard errors were verified between independent seeds
(pulls of 0.92-1.12). The network output is symmetrized the same way, so the symmetry is exact, not learned.

**Noise-aware, physics-informed loss.** Huber loss on log dose, weighted by each voxel's Geant4
relative error; a gradient term on differences between neighbouring voxels, for the dose jumps at
material interfaces; the deposited energy term; and a spectrum term on square-root counts. Gradients
are taken per voxel step on the anisotropic 10 x 10 x 5 mm grid and are not divided by the spacing.

**Uncertainty.** MC Dropout, a deep ensemble, or both give a voxelwise epistemic standard deviation
in log10 dose. `evaluate.py` measures its calibration. Dropout does not reliably detect every
out-of-distribution input, so the optimizer also enforces the training domain as a hard constraint.

**Network.** 4.0 M parameters, squeeze-and-excitation in every residual block, and FiLM conditioning
on particle type and energy. The spectrum head branches off the bottleneck. Two facts are
built into the source-particle spectrum instead of being learned: nothing lies above the source
energy, and the bin containing it holds at least the Beer-Lambert uncollided transmission.

## Results

The final model is the average of three networks trained with different random seeds on 680 shields,
with 20 MC Dropout passes each. It was chosen on the validation split; the test split was evaluated
once, afterwards. Geant4 noise prevents even a perfect model from always passing the gamma test, so
the pass rate is reported next to this estimated **noise ceiling**. Raw numbers for every scenario
are in [`docs/results/`](docs/results).

### 3D gamma index (3% / 5 mm, global, 10% threshold)

| Source | Split | Scenarios | 3D U-Net, phantom | 95% interval | Baseline, phantom | Noise ceiling | 3D U-Net, shield |
|---|---|---|---|---|---|---|---|
| Photons | **test** | 40 | **93.7%** | 91.8-95.2% | 56.8% | 96.6% | 85.6% |
| Neutrons | **test** | 20 | **96.2%** | 94.0-98.0% | 36.6% | 99.3% | 82.2% |
| Photons | validation | 40 | 91.9% | 89.0-94.2% | 47.3% | 96.7% | 85.1% |
| Neutrons | validation | 20 | 88.5% | 77.5-96.4% | 34.8% | 98.0% | 79.8% |

Intervals are bootstrapped over scenarios. The neutron test score should be read together with the
validation score: with only 20 scenarios per split, the two hardest neutron shields happened to fall
into validation, and the test split contains nothing as difficult.

### Dose error on the test split: baseline vs. 3D U-Net

The baseline is a voxelwise quadratic ridge regression on the same inputs. It sees no neighbours, so
the gap measures what the 3D network adds.

| Metric | Photons, baseline | Photons, U-Net | Neutrons, baseline | Neutrons, U-Net |
|---|---|---|---|---|
| Mean error in the high-dose phantom region | 28.2% | **4.4%** | 40.9% | **7.4%** |
| Weighted log10 error, at interfaces | 0.291 | **0.040** | 0.233 | **0.074** |
| Weighted log10 error, inside layers | 0.262 | **0.033** | 0.226 | **0.049** |
| Phantom energy, model / Geant4 | 1.120 | **0.999** | 0.951 | **1.007** |

These errors include Geant4's own noise of about 4-6% per voxel.

### Exit spectrum and uncertainty on the test split

| Metric | Ideal | Photon source | Neutron source |
|---|---|---|---|
| Photon yield, model / Geant4 | 1 | 1.01 | 0.97 |
| Photon shape distance (total variation) | 0 | 0.019 | 0.116 |
| Neutron yield, model / Geant4 | 1 | not applicable | 1.00 |
| Neutron shape distance (total variation) | 0 | not applicable | 0.057 |
| Voxels within 1σ / 2σ | about 68% / 95% | 66% / 94% | 57% / 87% |

The uncertainty is well calibrated for photons and too small for neutrons.

### Half- and tenth-value layers

Broad-beam values from the dose behind shields of increasing thickness. Geant4 errors are statistical.

| Material and source | U-Net HVL | Geant4 HVL | U-Net TVL | Geant4 TVL | Difference |
|---|---|---|---|---|---|
| Lead, 0.6617 MeV photons | 0.629 cm | 0.625 ± 0.011 cm | 2.09 cm | 2.08 cm | +1% |
| Concrete, 1.25 MeV photons | 6.86 cm | 6.34 ± 0.17 cm | 22.8 cm | 21.1 cm | +8% |
| Polyethylene, 2.5 MeV neutrons | 3.15 cm | 3.31 ± 0.05 cm | 10.5 cm | 11.0 cm | -5% |

### Optimized shields, checked in Geant4

Search limits: at most 12 cm and 60 g/cm². About 1,500 designs per case were scored in 3-4 minutes.
"Reduction" is the mean phantom dose without a shield divided by the dose behind it, both from Geant4.

| Source | Shield, beam order | g/cm² | Reduction | U-Net / Geant4 dose |
|---|---|---|---|---|
| 2.5 MeV neutrons | **Optimized:** PE+5% B4C 3 cm, W 2.5 cm, PE+20% B4C 6.5 cm | 58.1 | **11.1x** | 0.99 |
| | Same layers, reversed | 58.1 | 10.8x | 1.05 |
| | PE+5% B4C 12 cm | 11.6 | 10.3x | 1.03 |
| | Concrete 12 cm | 27.6 | 4.0x | 1.10 |
| 1.25 MeV photons | **Optimized:** Pb 4.5 cm, concrete 0.5 cm, PE+20% B4C 5 cm, concrete 1 cm | 59.9 | **17.7x** | 0.97 |
| | Same layers, reversed | 59.9 | 17.2x | 0.97 |
| | Pb 5 cm | 56.8 | 14.4x | 0.99 |
| | Concrete 12 cm | 27.6 | 3.2x | 1.01 |

The neutron result is a useful warning about the objective: plain borated polyethylene gives 93% of the
optimized reduction at one fifth of the weight. Minimizing dose alone spends the whole weight budget, even for a small gain.
The differences between an optimized stack and its reversed version are within Geant4's statistical error (up to about 3.5%).

### Inference speed

| | Photons | Neutrons |
|---|---|---|
| Geant4, mean CPU time per test scenario | 292 s | 270 s |
| One network, one pass (Apple M6 GPU) | 6.2 ms | 6.2 ms |
| Speedup, one pass vs. one CPU core | 47,000x | 43,000x |
| Final model: three networks, 20 dropout passes each (60 x 6.2 ms) | about 0.37 s | about 0.37 s |
| Speedup, final model vs. one CPU core | about 780x | about 720x |

The test accuracy above belongs to the 60-pass model. On the validation split, one pass of a single
network is about as accurate (photons 91.7-92.7%, neutrons 86.5-89.6%, depending on the seed); the extra
passes mainly buy the uncertainty estimate. The comparison sets a GPU against one CPU core at the campaign's noise target
(4% photons, 5% neutrons); it excludes input preparation, data generation and training.

### Where the model fails

- **Thick shields and low-energy neutrons.** In validation, 0.97 MeV neutrons on 11.5 cm of concrete plus
  3.5 cm of PE+5% B4C reach a pass rate of only 8%, because the dose is overestimated. Adding 200
  thick-shield training scenarios raised another case, 14 cm of polyethylene at 0.57 MeV, from 29% to
  79%, but did not fix this one.
- **Some layered photon shields.** One validation case (W, Pb, then 11.5 cm of PE+5% B4C at 2.59 MeV) passes at 52%. The
  worst photon test case passes at 72%.
- **Inside the shield** agreement is lower than in the phantom, above all next to material interfaces.

### Figures

All from the test split. Figure labels are in Turkish: *Beton* concrete, *Su fantomu* water phantom,
*Basit model* baseline, *Doz* dose, *birincil* primary, *Derinlik* depth, *Oran* ratio.

| Depth dose, median scenario | Depth dose, worst scenario |
|---|---|
| ![Photon median](docs/figures/gamma_ortanca_derinlik.png) | ![Photon worst](docs/figures/gamma_en_kotu_derinlik.png) |
| ![Neutron median](docs/figures/neutron_ortanca_derinlik.png) | ![Neutron worst](docs/figures/neutron_en_kotu_derinlik.png) |

| Dose, error and uncertainty maps | Streamlit demo |
|---|---|
| ![Dose maps](docs/figures/gamma_ortanca_harita.png) | ![Demo](docs/figures/demo.jpg) |

## Simulation checks

Geant4 11.5.0, G4NDL 4.7.1.

| Check | Result | Reference |
|---|---|---|
| Pb, 661.7 keV, narrow beam | 0.1097 ± 0.0002 cm²/g | 0.111 (NIST table, log-log interpolation) |
| Water, 661.7 keV, narrow beam | 0.0857 ± 0.0002 cm²/g | 0.086 (NIST table, log-log interpolation) |
| Photon energy balance | 1.000 | 1 |
| Cf-252 mean neutron energy | 2.309 MeV | 2.306 MeV (analytic Watt spectrum) |
| Folded scores vs. symmetrizing the same run afterwards | equal to 1e-7 | equal |
| Phantom energy, 32 x 32 vs. 1 x 1 lateral voxels | 0.2% apart (within 1σ) | equal |
| Same seed on 3 and 10 threads | bit-identical | identical |

## Installation

Requires CMake 3.20+, HDF5 (C library) and Geant4 11 or later with multithreading and its datasets.
The commands assume [micromamba](https://mamba.readthedocs.io) and a Geant4 environment named `geant4`.

```bash
micromamba activate geant4
cmake -S . -B build && cmake --build build -j

micromamba create -f data_pipeline/environment.yml   # shieldml: data generation
micromamba create -f environment-ml.yml              # shieldnn: training, evaluation, demo
```

To add only the demo dependency to an existing `shieldnn` environment:

```bash
micromamba install -n shieldnn -c conda-forge streamlit
```

## Usage

### 1. Generate data

```bash
micromamba activate shieldml
python data_pipeline/generate_scenarios.py    # 400 photon + 200 neutron shields
python data_pipeline/generate_scenarios.py --extend  # + 200 thick neutron shields, training split only
python data_pipeline/run_scenarios.py         # hours; rerun the same command to resume
python data_pipeline/preprocess.py            # data/dataset.h5
```

A short probe run sets the number of primaries each shield needs. Every result is checked before it
is accepted.

### 2. Train and evaluate

```bash
micromamba activate shieldnn
pytest                                                        # no Geant4 needed
python models/train.py --smoke-test                           # two steps, checks the setup only
python models/train.py --name unet                            # runs/unet/best.pt
python models/train.py --name unet_s1 --seed 1                # and seed 2, for the ensemble
python evaluation/evaluate.py runs/unet/best.pt               # validation split, for development
python evaluation/evaluate.py runs/unet/best.pt runs/unet_s1/best.pt runs/unet_s2/best.pt \
    --split test --output runs/ensemble/eval_test             # final result, once
```

Half- and tenth-value layers in broad-beam geometry:

```bash
python evaluation/attenuation.py plan --material G4_Pb --energy 0.6617
python evaluation/attenuation.py compare runs/unet/best.pt --material G4_Pb --energy 0.6617
```

### 3. Design a shield

```bash
python optimization/optimize.py --particle neutron --energy 2.5 \
    --max-thickness 12 --max-areal-density 60 \
    --materials Pb W concrete BPE5 --penalty 1.0
```

Differential evolution searches discrete 5 mm layer stacks and minimizes `D + λσ`: the mean
(`--metric mean`) or peak (`--metric max`) phantom dose plus a penalty on its MC Dropout standard
deviation. Finalists are rescored with more samples so that a lucky draw does not win. The output
is the three best recipes, each with a different material order, plus a ready-to-run Geant4 scenario
for the winner and for the bare phantom. The printed reduction factor divides by the network's own
bare-phantom estimate, which is an extrapolation; the two Geant4 runs give the reliable value.
`optimization/verify.py` compares them with the prediction once they have finished.

### 4. Interactive demo

```bash
streamlit run app.py
```

Needs a checkpoint in `runs/` and `data/xsec_table.h5`. To skip data generation and training, download
`pretrained.zip` (three trained networks and the cross-section table) from the repository's Releases
page and unpack it in the project folder. The speedup card then shows no value, because it needs the Geant4
run times of the campaign. The interface, like the code comments, is in Turkish.

### 5. 3D scene

```bash
python visualization/build_scene.py runs/unet/best.pt --metrics runs/unet/eval_val/metrics.json
```

Writes `docs/scene.html`, a single file with a WebGL2 view of the shield and phantom: rotate, zoom, move
the section plane and the depth slice, separate the layers, and switch between Geant4, U-Net and their
difference. It shows the worst, quartile, median and best scenarios of each source, not a selection of good ones.

## Running the simulation directly

```bash
cd build && ./shieldsim -m macros/gamma_pb_pe.mac -o gamma    # ./shieldsim -h lists all options
```

| Command (before `/run/initialize`) | Meaning |
|---|---|
| `/shield/addLayer G4_Pb 20 mm [density in g/cm3]` | Add a layer in beam order; must be a multiple of dz |
| `/grid/lateralVoxels 16 16`, `/grid/voxelSize 10 10 5 mm` | Scoring grid |
| `/grid/symmetry d4` | Octant folding; requires a centred, D4-symmetric source |
| `/phantom/material G4_WATER`, `/phantom/depth 200 mm` | Phantom; use `G4_Galactic` to avoid backscatter |
| `/world/upstream 50 cm` | Minimum space in front of the shield |

Materials are any NIST name, `B4C` or `PE_B4C_<mass percent>`. Results are per primary particle:

- `<name>.h5`: `voxels/{edep,dose,flux_gamma,flux_neutron}` with standard errors (`_sem`) as
  `[z,y,x]`, shield slices first; `slices/` with the material properties; run metadata as attributes.
- `<name>.root`: energy and energy-angle histograms of particles crossing the exit plane forwards,
  plus the phase space with `--phase-space`.

## Limitations

- Geometry is limited to flat layers and a centred beam. There are no ducts, gaps or oblique sources.
- Sources are monoenergetic. Dose is linear in the source, so a spectrum can be built as a weighted
  sum of predictions, but lines below 0.5 MeV are outside the training range.
- Iron and steel are not in the training data, so the optimizer rejects them.
- The exit spectrum includes particles scattered back from the phantom.
- Flux uses `G4PSCellFlux`. The alternative `G4PSPassageCellFlux` ignores tracks that start or stop
  inside a voxel and read 22% low for photons in lead.
- Dose includes the decay of short-lived activation products. By default, Geant4 does not decay
  long-lived nuclides: `/gps/ion 27 60` (Co-60) and `55 137` (Cs-137) give zero dose, so the source
  macros use the photon lines directly. `cf252_beam.mac` contains neutrons only, no fission photons.
- This is a learning and portfolio project. It is not validated for real radiation protection work.

## Repository layout

| Path | Contents |
|---|---|
| `src/`, `include/`, `macros/` | Geant4 application (`shieldsim`) and cross-section export (`xsectable`) |
| `data_pipeline/` | Scenario sampling, campaign runner, tensor conversion |
| `models/` | Network, loss, training, uncertainty, baseline |
| `evaluation/` | Gamma index, metrics, HVL/TVL, figures |
| `optimization/` | Inverse shield design |
| `visualization/` | Generator and template of the 3D scene |
| `docs/` | 3D scene, figures and final metrics |
| `app.py` | Streamlit demo |
| `tests/` | Unit and end-to-end tests on synthetic data |

Released under the [MIT License](LICENSE).
