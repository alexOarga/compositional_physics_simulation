# Generalizable Physics Simulation through Compositional Energy Minimization

<table style="width: 100%;" border="0" style="border: 0px">
    <tr>
        <td style="vertical-align: top; padding-right: 20px; width: 50%" width="50%" border="0">
            <div align="left">
                <img src="assets/cpm.gif" width="100%">
            </div>
        </td>
        <td style="vertical-align: top; width: 50%" width="50%" border="0">
            <p>
                <a href="https://alexoarga.github.io/">Alexandru Oarga</a>*, and
                <a href="https://yilundu.github.io/">Yilun Du</a>*,
                <br />
                In Neural Information Processing Systems (NeurIPS), 2026
                <br />
                <a href="https://arxiv.org/abs/2612.09746">[Paper]</a>
                <a href="https://alexoarga.github.io/compositional_physics_simulation/">[Project Page]</a>
            </p>
        </td>
    </tr>
</table>


## 1. Requirements

```
hydra-core
omegaconf
torch
torch-geometric
numpy
```

Optional (3D / particle visualization and rendering):

```
vispy
```

## 2. Dataset

- **2D Simulations** : Data is generated automatically when running train scripts. To avoid regenerating the dataset every time, set the ``pregenerated_dataset`` param in the hydra config file to point to the generated dataset.
- **3D Simulation** : We use the RigidFall data available [here](https://github.com/YunzhuLi/VGPL-Dynamics-Prior).
- **Particle Simulation** : We use the BoxBath data available [here](https://github.com/YunzhuLi/DPI-Net).

## 3. Training

### 3.1. 2D pairwise interactions

```bash
./scripts/train_bouncing_ball.sh
```

Hydra config: `comp_physics/configs/bouncing_ball.yaml`.

### 3.2. 2D high-order interactions

```bash
./scripts/train_bouncing_ball_sph.sh
```

Hydra config: `comp_physics/configs/bouncing_ball_sph.yaml`.

### 3.3. 2D anisotropic / magnetic interactions

```bash
./scripts/train_bouncing_ball_mag.sh
```

Hydra config: `comp_physics/configs/bouncing_ball_mag.yaml`.

### 3.4. 3D simulation

Edit `--dataf` / `--outf` in the script, or pass flags after editing defaults in `comp_physics/train_rf.py` / `config_rf.py`.

```bash
./scripts/train_rf.sh
```

### 3.5. Particle simulation

Override `--dataf`, `--outf`, `--model_type`, and related flags in the scripts for your machine.

```bash
./scripts/train_particles_cpm.sh
```

Optional finetune of composed GN-EBM:

```bash
./scripts/fine_train_particles_comp_gn_ebm.sh
```

## 4. Evaluation

### 4.1. 2D pairwise interactions

```bash
./scripts/eval_bouncing_ball.sh
./scripts/eval_bouncing_ball_batched.sh
```

Hydra config: `comp_physics/configs/bouncing_ball_eval.yaml`.

### 4.2. 2D high-order interactions

```bash
./scripts/eval_bouncing_ball_sph.sh
./scripts/eval_bouncing_ball_sph_batched.sh
```

Hydra config: `comp_physics/configs/bouncing_ball_sph_eval.yaml`.

### 4.3. 2D anisotropic / magnetic interactions

```bash
./scripts/eval_bouncing_ball_mag.sh
./scripts/eval_bouncing_ball_mag_batched.sh
```

Hydra config: `comp_physics/configs/bouncing_ball_mag_eval.yaml`.

### 4.4. 3D interactions

Set `--modelf`, `--dataf`, `--outf`, `--evalf`, and `--model_type` (e.g. `CPM` or `GNS`) in the scripts.

```bash
./scripts/eval_rf.sh
./scripts/eval_rf_batched.sh
```

### 4.5. Particle interactions

Point `--dataf`, `--outf`, `--modelf`, and `--evalf` at your data and checkpoints. Env names include `BoxBath`, `BoxBath10x10`, and `BoxBath12x12`.

```bash
./scripts/eval_particles_gnn_ebm_comp.sh
```

And optional eval of finetuned model:

```bash
./scripts/eval_particles_comp_gn_ebm.sh
```

## 5. Acknowledgements

This repository builds on prior open-source work from:

- [DPI-Net](https://github.com/YunzhuLi/DPI-Net)
- [VGPL-Dynamics-Prior](https://github.com/YunzhuLi/VGPL-Dynamics-Prior)
- [SGNN](https://github.com/hanjq17/SGNN)

We also use the simulation setup described in [SoftGym](https://github.com/Xingyu-Lin/softgym).

## 6. BibTeX

```bibtex
@inproceedings{oarga2026generalizable,
  title={Generalizable Physics Simulation through Compositional Energy Minimization},
  author={Oarga, Alexandru and Du, Yilun},
  booktitle={Advances in Neural Information Processing Systems (NeurIPS)},
  year={2026}
}
```
