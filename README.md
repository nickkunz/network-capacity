# Network Capacity: Capacity Frontiers and Operating Rates of Complex Networks
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](https://www.gnu.org/licenses/gpl-3.0)
![GitHub last commit](https://img.shields.io/github/last-commit/nickkunz/network-capacity)

## Description
The source code, corpus, and notebooks for the papers "A General Capacity Frontier of Complex Networks" and "From Capacity Frontiers to Operating Rates in Complex Networks." The first paper proposes Structural Capacity Theory (SCT), which estimates a capacity frontier, an empirical upper bound on the maximum rate of a network. The second paper proposes Structural Capacity Theory Frontier Anchored Rates (SCT-FAR), which estimates the expected operating rate of a network as a log-additive distance beneath that frontier. Both are evaluated on the same corpus of 25 systems across 5 broad domains.

### Manuscripts
- __Capacity__ (manuscripts/capacity): A General Capacity Frontier of Complex Networks.
- __Operating__ (manuscripts/operating): From Capacity Frontiers to Operating Rates in Complex Networks.

### Notebooks
Each notebook reproduces the figures and tables of one analysis.
- __Transfer__ (transfer): Domain transfer and resampling equivalence of the capacity frontier.
- __Consensus__ (consensus): Estimation-observation and pairwise consensus across learning paradigms.
- __Perturb__ (perturb): Stability of the capacity frontier under perturbation.
- __Falsify__ (falsify): Degradation of the capacity frontier under falsification.
- __Ablate__ (ablate): Parsimony of the log-additive decomposition under ablation.
- __Visualize__ (visualize): Figures of the capacity paper.
- __Operate__ (operate): Figures and tables of the operating paper.

## Dependencies
- Language: Python 3.11.9
- Packages: Pinned in `requirements.txt`

## Repository Structure
The repository follows the structure below:
```
├─ conf                  ## config files
├─ data                  ## corpus
│   ├─ falsified         ## falsified corpora
│   ├─ perturbed         ## perturbed corpora
│   ├─ processed         ## processed systems
│   ├─ source            ## source records
│   └─ main.csv          ## encoded corpus of 25 systems
├─ manuscripts           ## papers
│   ├─ capacity          ## capacity paper
│   └─ operating         ## operating paper
├─ notebooks             ## figures and tables
├─ src                   ## source code
│   ├─ data              ## loaders, builders, perturbers, falsifiers
│   ├─ estimators        ## frontier estimators
│   ├─ evaluators        ## resampling, metrics, inference
│   ├─ vectorizers       ## graph invariants and scalers
│   └─ visualizers       ## figures
├─ tests                 ## test code
├─ .gitignore            ## excluded files in git
├─ LICENSE               ## software license
├─ README.md             ## documentation
└─ requirements.txt      ## dependencies
```

## Installation
1. __Clone Repository__

    Clone this repository to a directory on your local machine and navigate to the project folder.
    ```bash
    git clone https://github.com/nickkunz/network-capacity.git
    cd network-capacity
    ```

2. __Install Dependencies__

    Create a virtual environment with Python 3.11.9 and install the pinned dependencies.
    ```bash
    python -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt
    ```

## Usage
1. __Generate Data__

    The repository includes the encoded corpus `data/main.csv` and 2 of the 25 systems (`amazon` and `idling`) in `data/processed`, `data/falsified`, and `data/perturbed` as examples.
    
    The complete data used in the papers are archived at: [10.6084/m9.figshare.35235892](https://doi.org/10.6084/m9.figshare.35235892). Download the archive and extract it into the `data` folder to reproduce the reported results.

    Alternatively, regenerate the data from the project folder.
    ```bash
    python src/data/main.py
    ```

    Existing files are kept and the missing files are created. Regenerating data from public sources can change so results may differ slightly from those reported.

2. __Run Notebooks__

    Launch Jupyter from the `notebooks` folder and run any notebook listed in [Notebooks](#notebooks) from top to bottom. Run Visualize last, because it reads the results of the other capacity notebooks.

3. __Reuse Results__

    Each notebook writes its trained results to `notebooks/cache` on the first run and loads them on later runs. The cache is excluded from the repository, so the first run trains every estimator and may take a while.

## Citations
```
@article{Kunz_2026a,
  title         = {{A General Capacity Frontier of Complex Networks}},
  author        = {Nicholas Kunz and H. Oliver Gao},
  eprint        = {2610.09574},
  year          = {2026},
  archivePrefix = {arXiv},
  howpublished  = "\url{https://arxiv.org/abs/2610.09574}"
}
```

```
@article{Kunz_2026b,
  title         = {{From Capacity Frontiers to Operating Rates in Complex Networks}},
  author        = {Nicholas Kunz and H. Oliver Gao},
  year          = {2026},
  note          = {Preprint}
}
```

## Contributions
This repository is open for improvements and maintenance. Your help is valued to make it better for everyone.

## Contact
Nick Kunz, Cornell University: nhk37@cornell.edu

## License
© Nick Kunz, 2026. Licensed under the General Public License v3.0 (GPLv3).

## References
Kunz, N., Gao, H. O. (2026). A General Capacity Frontier of Complex Networks. Preprint. _arXiv:2610.09574_. https://arxiv.org/abs/2610.09574.

Kunz, N., Gao, H. O. (2026). From Capacity Frontiers to Operating Rates in Complex Networks. Preprint.
