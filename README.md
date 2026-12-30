# FLIPix

Official implementation of the paper **"Here Corresponds to Theirs: Efficient Federated Prototypical Part Learning"**.

[Silvia Grosso](https://orcid.org/0009-0007-7697-1566),
[Luca Bergamin](https://orcid.org/0000-0002-0662-7862),
[Sara Bouchenak](https://orcid.org/0000-0003-0558-0123),
[Roberto Esposito](https://orcid.org/0000-0001-5366-292X),
[Mirko Polato](https://orcid.org/0000-0003-4890-5020).

Communication-efficient federated learning with Pixel-Grounded
Prototypical Part Networks (PixPNet) under local feature heterogeneity
and data scarcity.

<p align="center">
  <img src="img/FLIPix.png" width="95%">
</p>

FLIPix extends PixPNet to the federated setting and investigates:

- Full-model aggregation (full-FLIPix).
- Prototype-only aggregation (light-FLIPix).
- Consensus-based prototype projection.
- Prototype purity on held-out data.

## Installation

```bash
git clone https://github.com/SilviaGrosso/FLIPix.git
cd FLIPix
pip install -r requirements.txt
```

## Datasets

We consider two three-class image classification datasets with
controlled feature distribution skew across four clients:

- **EMOJI**: [synthetic dataset generation](build_emoji_dataset/README_emoji.md).
- **CUB3**: [CUB-200-2011 subset generation](build_cub3_dataset/README_cub3.md).

## Experiments

See [README_FED.md](README_FED.md) for training, federation
configurations, baselines and evaluation instructions.

## Repository structure

| Directory | Description |
|---|---|
| `pixpnet/` | Model, local training and prototype projection |
| `scripts_federation/` | Federated training and evaluation |
| `configs/` | Experiment configurations |
| `build_emoji_dataset/` | EMOJI dataset generation |
| `build_cub3_dataset/` | CUB3 dataset generation |

## Acknowledgements and license

This implementation builds on [PixPNet](https://arxiv.org/abs/2309.14531)
(Carmichael et al., WACV 2024).

The MyTH-GM and MyTH-PM baselines are implemented following
[MyThisYourThat](https://doi.org/10.1038/s41746-024-01226-1)
(Naumova et al., 2024) and its
[original implementation](https://github.com/EPFLiGHT/MyTH).

The original documentation and attribution notices are preserved in
[docs/PIXPNET.md](docs/PIXPNET.md).

Released under the [AGPL-3.0-or-later license](LICENSE.md).
