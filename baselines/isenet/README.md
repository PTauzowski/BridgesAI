# ISENet baseline (reimplementation)

ISENet: Yang, Hou, Bao, *Automation in Construction* 177 (2025) 106365. The authors' code is not
public, so this is our reimplementation from the paper. The backbone is CasMVSNet
(alibaba/cascade-stereo, MIT, commit `2ae7da6`); `isenet/casmvsnet.py` lists what was changed
from upstream.

`runners/18_multi_view_stereo.sh` runs everything. The scores come from `scripts/dtu_evaluate.py`.

## Layout

| File | What it does |
| --- | --- |
| `isenet/priors.py` | Sparse depth S (eq. 1-7) and Canny edges E (150/200) |
| `isenet/hypotheses.py` | SH (stage 1) and EH (stages 2-3, eq. 14-15, bimodal hypotheses) |
| `isenet/model.py` | ISENet with switchable SF / EF / SH / EH; loss eq. 12 |
| `isenet/variants.py` | The six Table 3 variants with the paper's numbers |
| `isenet/data.py` | DTU train (MVSNet `dtu_training` + `Depths_raw`) and test datasets |
| `isenet/fusion.py` | Photometric + geometric filtering and point-cloud fusion |
| `make_priors.py` | Writes S for every train and test view |
| `train.py`, `test.py` | Training; inference + fusion + scoring (`--diag-views` keeps per-stage arrays) |
| `figures.py` | Paper figures from test outputs: inputs, cascade, bimodal P(d), ablation, per-scan, error-coloured cloud |

## Data

- `dtu_training.rar` (MVSNet, Google Drive `1eDjh-_bxKKnEuz5h-HXS7EDJn59clx6V`) and `Depths_raw.zip`
  (CasMVSNet) extracted into one folder: `Cameras/`, `Rectified/`, `Depths_raw/`.
- `dtu_test.zip` (MVSNet, Google Drive `135oKPefcPTsdtLRzoDAQtPpHuoIrpRI_`).
- `Points.zip` (official DTU, `stl/stlNNN_total.ply` for all 124 scans): the source of S on DTU,
  thinned to 10% as in section 4.1.1. `SampleSet/MVS Data/ObsMask` for scoring.

## Running

```bash
python make_priors.py --points-pattern '<Points>/stl/stl{scan:03d}_total.ply' --ratio 0.1 \
    --train-root <dtu_training> --test-root <dtu_test> --out <priors>
python ../../scripts/check_gpu_free.py --max-used-mib 4096 -- \
    python train.py --variant isenet --train-root <dtu_training> --prior-root <priors> --logdir <run>
python test.py --ckpt <run>/model_000015.ckpt --test-root <dtu_test> --prior-root <priors> \
    --outdir <out> --eval --obs-mask-dir <ObsMask> --stl-dir <Points/stl>
```

`--variant` is one of `casmvsnet`, `sf`, `sf_sh`, `sf_eh`, `isenet` (SF+SH+EH, the paper's best,
0.2767 mm) and `isenet_ef`.

## Choices the paper leaves open

The paper does not state every detail. These are our choices, each a flag:

- **Step between hypotheses.** CasMVSNet's own `4,2,1` ratios over the 2.65 mm base interval give
  about 10.8 / 5.3 / 2.65 mm, not 10.6 / 2.65 / 1.3 mm. We keep CasMVSNet's.
- **SH step for prior pixels** (`--sh-interval-ratio`, default 4 = the stage-1 uniform step). With
  48 hypotheses that window is as wide as the whole 425-935 mm range, just centred on S and not
  clipped to it. A smaller step (for example 1) concentrates the hypotheses near S; it is the first
  thing to try if SH shows no gain.
- **S at stage 1** (`--sh-downsample`, default `stride`). On DTU S covers about 66% of pixels at
  640 x 512. With a block minimum nearly every stage-1 pixel has a prior, so a flat P(d) centred on S
  already gives a small loss: over 2000 steps the peak of P stayed at 0.023 (uniform is 0.021). That
  makes the top-2 depths of EH random. Taking every 4th pixel leaves pixels without a prior, and the
  peak rose to 0.057 in the same 2000 steps (one run each).
- **Eq. 14** (`--grad-log`, default `log1p`): log(1 + |grad D|). The printed log(|grad D|) is anchored
  by the flattest pixel, so after eq. 15 almost all pixels pass G_t = 0.15.
- **S into the FPN:** depth with no-prior pixels set to 0, plus a validity channel.
- **Fusion conv (eq. 10):** Conv3d 1x1x1 from k x C to C channels, one per stage.
- **d1, d2 for EH** (`--top2-mode`): `top2` takes the two largest probabilities (the paper's words,
  usually neighbouring bins); `peaks` takes the two largest local maxima.
- **Stage 2-3 hypotheses** are built at the stage resolution from the bilinearly upsampled depth,
  as the paper describes; upstream builds them at full resolution and resamples trilinearly.
- **Filtering:** confidence > 0.9, >= 4 consistent views, 0.25 px, 1% depth (paper section 4.2.2).
  These are CasMVSNet's *gipuma* settings; its default "normal" filter uses 1 px and 5 views. If
  completeness is far off, 1 px is the likely reason.
- Batch 2, seed 29, 500-iteration warm-up, no augmentation.
