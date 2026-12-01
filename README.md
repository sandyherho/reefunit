# Supplementary Materials: **Wave-driven sliding, ratcheting, and overturning of coral transplant units: an idealized nonsmooth contact model**

[![Paper DOI](https://img.shields.io/badge/Front.%20Ocean%20Sustain.-10.3389%2Ffocsu.2026.2024393-E2A03F?style=flat-square)](https://doi.org/10.3389/focsu.2026.2024393)
[![DOI](https://zenodo.org/badge/1406054629.svg)](https://doi.org/10.5281/zenodo.23167396)
[![License: MIT](https://img.shields.io/badge/License-MIT-A31F34?style=flat-square)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org)
[![NumPy](https://img.shields.io/badge/NumPy-%E2%89%A51.24-013243?style=flat-square&logo=numpy&logoColor=white)](https://numpy.org)
[![SciPy](https://img.shields.io/badge/SciPy-%E2%89%A51.10-8CAAE6?style=flat-square&logo=scipy&logoColor=white)](https://scipy.org)
[![Numba](https://img.shields.io/badge/Numba-%E2%89%A50.58-00A3E0?style=flat-square&logo=numba&logoColor=white)](https://numba.pydata.org)
[![Matplotlib](https://img.shields.io/badge/Matplotlib-%E2%89%A53.7-11557C?style=flat-square)](https://matplotlib.org)
[![Pillow](https://img.shields.io/badge/Pillow-%E2%89%A510.0-4B8BBE?style=flat-square)](https://python-pillow.org)
[![pytest](https://img.shields.io/badge/pytest-15%20passing-0A9EDC?style=flat-square&logo=pytest&logoColor=white)](tests)
[![Lint](https://img.shields.io/badge/pycodestyle%20%7C%20pydocstyle-clean-1E7B7B?style=flat-square)](https://peps.python.org/pep-0008/)

This repository contains the code, data, figures, animations, and reports
for the article

> Herho, S. H. S., Pramesti Anwar, I., Khadami, F., Sujatmiko, K. A.,
> Handayani, A. P., and Irawan, D. E. (2026). Wave-driven sliding,
> ratcheting, and overturning of coral transplant units: an idealized
> nonsmooth contact model. *Frontiers in Ocean Sustainability*, 4, 2024393.
> https://doi.org/10.3389/focsu.2026.2024393

## Authors

**Sandy Hardian Susanto Herho**<sup>1,2,3,4,\*</sup>,
**Iwan Pramesti Anwar**<sup>4,5</sup>,
**Faruq Khadami**<sup>4,5</sup>,
**Karina Aprilia Sujatmiko**<sup>5</sup>,
**Alfita Puspa Handayani**<sup>2,6</sup>, and
**Dasapta Erwin Irawan**<sup>1</sup>

<sup>1</sup> Applied Geology Research Group, Bandung Institute of Technology, Bandung, West Java, Indonesia<br>
<sup>2</sup> Center for Agrarian Studies, Bandung Institute of Technology, Bandung, West Java, Indonesia<br>
<sup>3</sup> Department of Earth and Planetary Sciences, University of California, Riverside, Riverside, CA, United States<br>
<sup>4</sup> Indonesian Subaquatic Sport Association (POSSI), North Jakarta, DKI Jakarta, Indonesia<br>
<sup>5</sup> Applied and Environmental Oceanography Research Group, Bandung Institute of Technology, Bandung, West Java, Indonesia<br>
<sup>6</sup> Spatial Systems and Cadaster Research Group, Bandung Institute of Technology, Bandung, West Java, Indonesia

<sup>\*</sup> Correspondence: sh001@ucr.edu

## Abstract

Coral transplantation attaches fragments to a structure placed on the
seabed, and that structure must stay put long enough for the fragments to
fuse to it. We examine that requirement with an idealized model in which a
transplant unit is a planar rigid body on a rigid bed under two unilateral
frictional contacts, loaded through a Morison description of near-bed wave
kinematics and integrated by a nonsmooth contact time-stepping scheme. No
measurement enters the model and no coefficient is calibrated. Three
closed-form results follow from the balance of forces at rest. In the
drag-dominated limit, whether a unit slides or tips is decided by comparing
the base half-width divided by the height at which the flow pushes hardest
against the friction coefficient of the bed; lift cancels from that
comparison, and no material or wave property enters. Material affects the
thresholds only through the submerged weight, so changing it rescales every
threshold by one factor and reorders nothing. A wave riding on a current
drives a net drift per cycle rising as the square of the overshoot above
threshold. Five reference structures carrying growing colonies are compared
at four idealized Indonesian site classes. Every unit loses margin as its
corals grow, so success in the biological sense erodes the margin that
permitted it, and an internal solitary wave (ISW) at transplant depth
triggers a sliding step rather than an overturning. Across samples varying
every uncalibrated coefficient together, the ranking of the structures
proves far firmer than the thresholds. The solver is verified against
closed-form impact, sliding, and rocking results, and the predictions are
compared qualitatively with what published restoration reviews report about
the movement and loss of structures.

**Keywords:** coral restoration, internal solitary waves, nonsmooth contact
dynamics, rocking block, transplant unit stability

<p align="center">
  <img src="outputs/animations/anim01_wavefield.gif" width="100%"
       alt="orbital velocity field and the five units on the bed"><br>
  <sub>A wave of period 8 s growing to 3 m over 8 m of water.  Above, the
  linear orbital speed over one and a half wavelengths; below, the stretch
  of bed in the dashed box at true scale, with the five units where the
  contact solver puts them.</sub>
</p>

<table>
  <tr>
    <td align="center" width="50%">
      <img src="outputs/animations/anim02_ratchet.gif" width="100%"
           alt="a block walking under waves on a current"></td>
    <td align="center" width="50%">
      <img src="outputs/animations/anim03_isw.gif" width="100%"
           alt="a soliton passing over a hexagonal spider"></td>
  </tr>
  <tr>
    <td align="center"><sub>Waves on a current make a block walk: one
      tread of the staircase per wave, every one in the same
      direction.</sub></td>
    <td align="center"><sub>A two-layer soliton passes, the lower layer
      running with it and the upper layer returning; the spider steps
      downstream while it is overhead.</sub></td>
  </tr>
</table>

<p align="center">
  <img src="outputs/animations/anim04_growth.gif" width="80%"
       alt="the critical-height map as colonies grow"><br>
  <sub>Critical wave height over depth and period for a staked rebar
  table, recomputed as its colonies grow.  The white contour is the 2 m
  design wave; the monsoon reference condition starts inside it and ends
  outside.</sub>
</p>

## What is in the model

- Five reference structures: solid block, perforated dome, rebar table,
  hexagonal spider, tetrahedral frame.
- Six materials, entering the quasi-static criteria only through the
  submerged weight.
- Forcing: regular and second-order Stokes waves, steady currents, and a
  two-layer Korteweg-de Vries internal solitary wave.
- Dynamics: Moreau-Jean time-stepping with a projected Gauss-Seidel
  contact solve, compiled with Numba, with a NumPy reference
  implementation and two independent event-driven solvers used for
  verification.
- Diagnostics: closed-form thresholds for sliding, tipping and lift-off,
  ratchet asymptotics with their relative-velocity correction, critical
  wave heights over depth and period, and the hold-down force a unit
  needs to meet a stated safety factor.

## Main results

- Sliding precedes tipping if and only if `b/z_p > mu`, and lift cancels
  from that comparison exactly.
- Material choice enters the quasi-static thresholds only through the
  submerged weight; structure controls the mode and the lever arms.
- Waves on a current make a unit walk.  The drift per cycle near
  threshold is `(9/2)(mu N/m_x) eps^2/kappa`, reduced by the factor
  `1 - (6/5) Gamma` because drag acts on the relative velocity.
- An internal solitary wave at transplant depths is a transient current of
  a few tens of centimetres per second lasting a few wave periods.  It
  rarely overturns a unit by itself, and it does trigger net displacement
  in units that are otherwise holding.
- Coral growth erodes the margin it was built for, and mounting height
  matters only once sliding is prevented.
- The ranking of the five structures by critical wave height is
  reproduced in 97.5 percent of 4000 samples that vary every uncalibrated
  coefficient at once, so the ordering is far firmer than the values.

## Layout

```
reefunit/    library: core, units, forcing, kernel, dynamics, reduced,
             statics, ratchet, scenario, draw, plotting, anim, io_utils
scripts/     fig00 ... fig08, anim01 ... anim04, make_reports, run_all
tests/       pytest suite, a fast version of every verification check
outputs/     figures (pdf and png), data (per-panel CSV), reports (txt),
             animations (gif)
```

## Reproducing

```
pip install -r requirements.txt
python scripts/run_all.py              # figures, animations, reports
python scripts/run_all.py figures      # figures only
python scripts/run_all.py animations   # animations only
python -m pytest tests -q              # verification suite, seconds
```

Each figure script writes the data behind its panels to `outputs/data`
and its derived numbers to `outputs/cache`; `make_reports.py` turns those
into the plain-text reports, which hold every number quoted in the
manuscript, the verification residuals, the hold-down table, and the
limitations.

## Figures

| | |
|---|---|
| fig00 | units and the planar load model |
| fig01 | near-bed forcing of the site classes and of a soliton |
| fig02 | failure-mode plane and onset under a ramped current |
| fig03 | critical wave height over depth and period, and by material |
| fig04 | ratchet drift, damping correction, drift rate |
| fig05 | soliton amplitude, margin consumed, displacement per passage |
| fig06 | colony growth against the design wave |
| fig07 | sensitivity to the three weakest assumptions |
| fig08 | verification |

Every animation is rendered from the same solvers as the figures, draws
the units from their own geometry at true scale, and carries a colour bar
in SI units.  Nothing in them is exaggerated for effect.

## Limitations

Planar motion, a rigid flat bed, non-breaking waves, uncalibrated force
coefficients, and a colony model capped at 0.10 m radius.  The unit
dimensions are a parameter set rather than measurements of particular
designs; because the quasi-static thresholds depend on the geometry only
through `W'/(C_D A)` and `z_p/b`, results can be rescaled to another unit
without rerunning anything.  These are stated in full in
`outputs/reports/open_items.txt`.  Nothing here has been validated against
field or laboratory data, so the results are relative and structural
rather than predictive.

## Citation

If you use this code or its results, please cite the article:

```bibtex
@article{herho2026coral,
  author  = {Herho, Sandy Hardian Susanto and Pramesti Anwar, Iwan and
             Khadami, Faruq and Sujatmiko, Karina Aprilia and
             Handayani, Alfita Puspa and Irawan, Dasapta Erwin},
  title   = {{Wave-driven sliding, ratcheting, and overturning of coral
             transplant units: an idealized nonsmooth contact model}},
  journal = {Frontiers in Ocean Sustainability},
  volume  = {4},
  pages   = {2024393},
  year    = {2026},
  note    = {\url{https://doi.org/10.3389/focsu.2026.2024393}}
}
```

and, for the archived code and data:

```bibtex
@misc{herho2026coralcode,
  author       = {Herho, Sandy Hardian Susanto and Pramesti Anwar, Iwan and
                  Khadami, Faruq and Sujatmiko, Karina Aprilia and
                  Handayani, Alfita Puspa and Irawan, Dasapta Erwin},
  title        = {{Supplementary Materials: Wave-driven sliding, ratcheting,
                  and overturning of coral transplant units: an idealized
                  nonsmooth contact model}},
  year         = {2026},
  publisher    = {Zenodo},
  note         = {\url{https://doi.org/10.5281/zenodo.23167396}}
}
```

## Funding

This study was supported by the Faculty of Earth Sciences and Technology
(FITB), Bandung Institute of Technology (ITB), through the PPMI Research
Program 2026 under Project ID FITB.PPMI-1-19-2026, and by the ITB 3P
Research Program (Talenta Unggul Scheme), Directorate of Research and
Innovation (DRI) ITB, under Project ID DRI.PN-6-64-2026.

## Acknowledgments

We thank Andini Alifah (SSI PRO 124122, Mazu Divers), Jemi Godjali
(INA.F00.B3.0091, POSSI Board of Instructors), Mat Ningrum
(INA.F00.B1.0375, Instrument Dive Adventure), Saep Saepudin
(INA.F00.B1.0396, Indonesian Navy), and Subagiyo (INA.F00.B1.0412,
Indonesian Navy) for their instruction in practical scuba diving. The time
spent underwater under their guidance, among reefs and the structures
placed to restore them, shaped the questions that this study sets out to
answer. We also thank the two reviewers, whose comments improved the
clarity and the scope of the manuscript.

## License

The code is released under the [MIT License](LICENSE). The article is
open access under the
[Creative Commons Attribution License (CC BY)](https://creativecommons.org/licenses/by/4.0/),
© 2026 Herho, Pramesti Anwar, Khadami, Sujatmiko, Handayani and Irawan.