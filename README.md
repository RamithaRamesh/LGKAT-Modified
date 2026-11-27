# LGKAT-Modified: Research Extensions to Knowledge Graph-Aware Recommendation

**Research project exploring representation alignment, adaptive fusion, knowledge graph noise robustness, semantic cold-start recommendation, and explainability.**

> Status: Research-in-progress. Results and implementation claims in this README are preliminary and should be verified against the exact source revision, experiment configuration, and evaluation protocol before publication.

---

## Overview

LGKAT combines collaborative user–item interaction information with knowledge-graph (KG) information. This repository investigates five extensions to the recommender:

1. **Cross-view contrastive learning** — encourage representations learned from collaborative and KG views to align.
2. **Adaptive fusion** — learn the relative contribution of collaborative and KG representations.
3. **KG noise robustness** — study the effect of corrupted KG information and investigate robustness.
4. **LLM-based semantic cold-start** — use item text and pretrained semantic representations to enrich item representations.
5. **Explainability** — extract KG-associated evidence and evaluate evidence-grounding and score changes under evidence perturbations.

The project includes experiments with individual extensions and a planned combined Ext1 + Ext2 ablation.

## Research Motivation

Graph-based recommenders can benefit from both behavioral and semantic information, but their performance can be affected by:

- Differences between representations learned from interaction graphs and knowledge graphs.
- Static or non-adaptive fusion of multiple information sources.
- Incorrect, irrelevant or corrupted KG edges.
- New items with few or no interactions.
- Limited insight into the evidence behind a recommendation.

The extensions investigate these challenges. They are research hypotheses, not guaranteed improvements.

## Baseline LGKAT

### Collaborative view: LightGCN

LightGCN propagates user and item embeddings over the user–item interaction graph. This branch learns representations from collaborative behavior.

### Knowledge view: KG-aware representation

The KG contains entity–relation–entity triples associated with items. The KG branch learns or aggregates relational information to enrich item and recommendation representations.

### Recommendation and fusion

The baseline combines collaborative and KG-based information to produce scores for candidate user–item pairs. The original implementation and its configuration should be consulted for the exact architecture, score function, aggregation and loss.

---

# Extensions

## Ext1: Cross-View Contrastive Learning

### Motivation

The collaborative and KG branches learn from different sources. The extension investigates whether representations of the same entity across these views can be encouraged to align.

### Concept

- **Anchor:** representation of an entity from one view (for example, CF).
- **Positive:** representation of the same entity from the other view (for example, KG).
- **Negatives:** representations of other entities in the comparison batch, depending on the implemented sampling strategy.
- **Similarity:** commonly cosine similarity.
- **Objective:** commonly an InfoNCE-style contrastive loss.

For user representations, a conceptual loss is:

\[
\mathcal{L}_{u} =
-\log
\frac{\exp(\operatorname{sim}(z_u^{CF},z_u^{KG})/\tau)}
{\sum_{v\in B}\exp(\operatorname{sim}(z_u^{CF},z_v^{KG})/\tau)}
\]

where \(B\) is the batch of candidate representations and \(\tau\) is a temperature parameter. This equation illustrates a common cross-view objective; verify the implemented loss, paired entities, negative sampling, normalization and temperature in the code.

### Joint objective

\[
\mathcal{L}_{total} =
\mathcal{L}_{rec} + \lambda\mathcal{L}_{contrastive}
\]

- \(\mathcal{L}_{rec}\): original recommendation objective.
- \(\mathcal{L}_{contrastive}\): cross-view alignment objective.
- \(\lambda\): coefficient controlling the contrastive term.

### Expected training flow

1. Generate CF representations.
2. Generate KG representations.
3. Pair matching entities across views.
4. Compute similarities and the contrastive objective.
5. Combine with recommendation loss.
6. Backpropagate and update trainable parameters.

### How to run

The exact Ext1 CLI command and flag must be confirmed from the current implementation. Use the repository's argument parser/configuration to identify the contrastive flag, coefficient, and experiment tag. Do not assume a flag name from this README.

**Experiment to report:** baseline vs Ext1, with matched seeds, data split, training settings and evaluation.

---

## Ext2: Adaptive Fusion

### Motivation

A fixed fusion coefficient may not be suitable for all users or representations. Ext2 investigates learning fusion weights instead of using a constant coefficient.

### Conceptual equation

\[
h_u = \alpha_u h_{CF,u} + (1-\alpha_u)h_{KG,u}
\]

where \(\alpha_u\) is the learned CF coefficient and \(1-\alpha_u\) is the KG coefficient, **if the implementation uses this normalized two-way equation**.

A gating network can, in general, produce weights from the representations. The exact gating architecture and inputs must be verified from the code.

### Interpretation of the current result

The current run reports mean CF fusion weight **0.148**. If this is the CF coefficient in the equation above, the mean weighting is 14.8% CF and 85.2% KG. This is an aggregate; it does not mean every user receives the same weights.

### How to run

The current experiment interface has been used with the following command from `src` (confirm that the tag and settings match the code revision you are running):

```bash
python main.py --dataset book --model_type KGCN_LightGCN --alg_type lightgcn --att u_r --agg_type weighted_avg --alpha 0.5 --runs 1 --tag ext2_KGCN_LightGCN
```

This command is based on the experiment command used in the project. The tag alone does not guarantee that adaptive fusion is enabled: verify that the Ext2-specific branch/flag is selected by the implementation.

**Experiment to report:** baseline vs Ext2, including metrics and the learned fusion-weight distribution (mean, standard deviation, and, ideally, user-density groups).

---

## Ext3: KG Noise Robustness

### Motivation

KG edges can be erroneous or irrelevant. Propagating noisy KG information can potentially affect the learned representations and recommendation scores.

### Noise testing vs robustness

These are distinct:

- **Noise testing/injection:** perturbing the KG to measure how model performance changes.
- **Robustness method:** a training or architectural intervention designed to mitigate the effect of corrupted information.

A model evaluated on a noisy graph is not automatically a noise-robust model.

### Potential corruption types

The actual project corruption code determines which method is used. Common methods include:

- Random edge deletion.
- Relation corruption.
- Tail/entity corruption.
- Random edge insertion.

A noise ratio (such as 0.2) must be defined precisely in the code or experiment description. Do not assume that 20% means the same thing across corruption methods.

### How to run

The current preliminary noisy experiment is labelled `n0.2_plain_KGCN_LightGCN`. The exact command, noise-generation script, and mechanism must be checked in the current source.

For a valid robustness study:

1. Run the baseline on the clean KG.
2. Generate noisy KG(s) with documented corruption and seed.
3. Run the baseline on the noisy KG.
4. Run the proposed robustness method on the same noisy KG(s).
5. Compare under matched settings.
6. Repeat across seeds and corruption rates (for example, 0.2 and 0.4, if supported).

**Experiment to report:** clean baseline, noisy baseline, and proposed robust method at each noise level. Report the performance drop from clean to noisy, not just the noisy score.

---

## Ext4: LLM-Based Semantic Cold-Start

### Motivation

Interaction-based item embeddings can be poorly informed for items with few or no interactions. Textual metadata may provide semantic information before an item accumulates behavioral data.

### Conceptual pipeline

1. Collect item text (such as title, description and metadata).
2. Format metadata into a text input.
3. Encode text using a pretrained language model or text-embedding model.
4. Store the resulting semantic vector for each item.
5. Align/project the vector into the recommender's embedding space, if needed.
6. Integrate the semantic representation with the recommender's item representation.
7. Train/evaluate using a properly defined cold-start protocol.

### Conceptual equations

Text encoding:

\[
x_i^{text}=f_{text}(T_i)
\]

Projection (when dimensions differ):

\[
e_i^{text}=W_px_i^{text}+b_p
\]

Possible integration strategies include addition, concatenation, gating, or replacing an embedding. These are alternatives; the actual Ext4 implementation must be verified before describing it as one of them.

### How to run

The current experiment is labelled `ext4_KGCN`. The command previously used was:

```bash
python main.py --dataset book --model_type KGCN --alg_type lightgcn --att u_r --agg_type weighted_avg --alpha 0.5 --runs 1 --tag ext4_KGCN
```

Confirm that the code loads the intended semantic embeddings, aligns item IDs correctly, selects the intended cold-start split and integrates the semantic representation. A model-type tag is not sufficient evidence that the entire cold-start method is operating as intended.

### Debugging checklist

- Confirm the item-ID mapping used for semantic vectors matches the recommender.
- Confirm every vector is assigned to the correct item.
- Confirm dimensions and projection are correct.
- Confirm the semantic branch is actually used in forward propagation.
- Confirm whether the original CF branch remains active.
- Confirm the optimizer includes intended trainable projection/gating parameters.
- Confirm the cold-start split is defined without leakage.
- Compare against a simple content-only and/or metadata baseline where feasible.

---

## Ext5: Explainability

### Motivation

Recommendation scores alone do not show why an item was recommended. Ext5 investigates KG-derived evidence associated with predictions and evaluates evidence using perturbation-based metrics.

### Evidence extraction

The current explainer is designed to extract evidence such as:

- KG neighbors associated with recommended items.
- Attention-associated KG evidence.
- Evidence connected to user history, where available.

The exact evidence selection and mapping to human-readable entity/relation names should be verified in the implementation.

### Metrics

| Metric | Intended interpretation |
|---|---|
| Grounded@K | Measures whether selected evidence is linked/grounded to the user's history under the project's definition. |
| Comprehensiveness | Measures the change in prediction score when selected evidence is removed; a larger drop can indicate the selected evidence influences the prediction. |
| Sufficiency | Measures score behavior when only selected evidence is retained; the intended interpretation depends on the exact masking protocol. |

Metric definitions and masking conventions should be documented precisely. These metrics alone do not establish causal explanations.

### How to run

Explanation evaluation has previously been run through the project's explanation-enabled pipeline. The training runner and explanation script must be checked for the current interface and whether explanation evaluation is triggered after training.

Before reporting explanations:

1. Confirm the model checkpoint and evaluation split.
2. Confirm evidence selection and masking logic.
3. Compare against random evidence using the same protocol.
4. Inspect sample explanations.
5. Map entity/relation IDs to readable names.
6. Report metrics and examples without claiming faithfulness unless validated.

---

# Repository Layout

The actual file structure may differ as the implementation evolves. A suggested organization is:

```text
LGKAT-Modified/
├── src/                  # Model, training, evaluation and extension code
├── configs/              # Experiment configurations (if used)
├── scripts/              # Reproducible run scripts (if used)
├── data/                 # Local datasets (not tracked by Git)
├── result/                # Local outputs (not tracked by Git)
├── README.md
├── requirements.txt
└── .gitignore
```

Keep data, checkpoints and generated outputs out of Git unless they are small, permitted to distribute and intentionally included.

---

# Environment Setup

## 1. Clone

```bash
git clone https://github.com/RamithaRamesh/LGKAT-Modified.git
cd LGKAT-Modified
```

## 2. Create and activate an environment

### Windows PowerShell

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, use an approved execution-policy setting for your environment or activate from a different shell. Avoid changing system policy unnecessarily.

### Linux/macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
```

## 3. Install dependencies

If a validated requirements file is provided:

```bash
pip install -r requirements.txt
```

Otherwise, inspect the original LGKAT dependency instructions and install the required compatible packages. Do not use an unverified `pip freeze` from a machine with unrelated packages as the project's requirements file.

## 4. Verify the environment

```bash
python --version
python -c "import torch; print(torch.__version__)"
```

If GPU training is intended, verify PyTorch CUDA availability:

```bash
python -c "import torch; print(torch.cuda.is_available())"
```

---

# Data Preparation

Dataset files are not included by default.

1. Obtain the dataset from its official source and comply with its terms.
2. Run the original LGKAT preprocessing pipeline or the project's preprocessing script.
3. Confirm the user, item, entity and relation mappings.
4. Ensure train/validation/test splits are consistent across baseline and extensions.
5. Place the processed files in the locations expected by the source code/configuration.

Consult the dataset-specific code and original LGKAT documentation for required filenames and formats. Do not assume a universal dataset layout.

---

# Running Experiments

**Run commands from the directory containing the project's `main.py`** (the project's experiment commands have previously been run from `src`).

First inspect the CLI options:

```bash
python main.py --help
```

The examples below reflect previously used commands. Verify extension-specific flags, tags and data paths against the current code before executing.

## Baseline

```bash
python main.py --dataset book --model_type KGCN_LightGCN --alg_type lightgcn --att u_r --agg_type weighted_avg --alpha 0.5 --runs 3 --tag base
```

## Ext2: Adaptive Fusion

```bash
python main.py --dataset book --model_type KGCN_LightGCN --alg_type lightgcn --att u_r --agg_type weighted_avg --alpha 0.5 --runs 1 --tag ext2_KGCN_LightGCN
```

Verify the adaptive-fusion branch is enabled. The command/tag must correspond to the actual implementation.

## Ext4: Semantic Cold-Start

```bash
python main.py --dataset book --model_type KGCN --alg_type lightgcn --att u_r --agg_type weighted_avg --alpha 0.5 --runs 1 --tag ext4_KGCN
```

Verify that the semantic embeddings are loaded and used, and that the cold-start evaluation protocol is active.

## Ext1: Contrastive Learning

The exact command depends on the contrastive flag/configuration implemented in the source. Inspect `main.py --help`, the config and the model/training code for:

- Enable/disable flag.
- Contrastive coefficient \(\lambda\).
- Temperature \(\tau\), if used.
- Which entity representations are paired.
- Negative-sampling strategy.
- Experiment tag.

Do not run an assumed flag unless it exists in the code.

## Ext3: Noise Experiments

Use the supported noise-generation/configuration interface in the code. Verify:

- Corruption type.
- Corruption ratio.
- Random seed.
- Whether the KG is modified on disk or in memory.
- Whether corruption is applied to training KG only or other splits as well.
- Whether the proposed robustness method is actually enabled.

## Ext5: Explainability

Use the project's explanation-enabled runner/script. Inspect the current code to confirm whether it trains a model first, loads a checkpoint, or runs evaluation only. Verify output file paths and explanation metrics.
