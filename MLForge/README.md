# MLForge — Machine Learning from Scratch

> Course project work for **CS771: Introduction to Machine Learning**, CSE, IIT Kanpur.

This repository contains implementations of core ML algorithms built from scratch, spanning feature engineering, optimization, decision trees, and probabilistic generative models.

---

## Repository Structure

```
.
├── puf_attack/                  # Project 1: PUF Modeling & SVM Optimization
│   └── puf_attack.py           # Feature transforms, SDCM solver, GD variants
│
├── hangman_bot/                 # Project 2: Decision-Tree Hangman Agent
│   ├── multiway_decision_tree.py   # Generic multiway decision tree framework
│   ├── train_id3.py            # ID3 training on word corpus
│   ├── id3_bot.py              # Arthur — the AI hangman player
│   ├── hangman_bot.py          # Merlin — the game host
│   ├── mediator.py             # Batch evaluation orchestrator
│   └── hangman.py              # Interactive human-playable hangman
│
├── gaussian_mnist/              # Project 3: Gaussian Generative Models on MNIST
│   └── gaussian_classifier.py  # Generative model, Joint MAP, missing-pixel reconstruction
│
├── requirements.txt
└── README.md
```

---

## Project 1 — PUF Attack & SVM Optimization

**Goal:** Model an Arbiter Physical Unclonable Function (PUF) using machine learning to predict its response to arbitrary challenge vectors.

### Key Ideas
- **Feature Engineering:** Raw binary challenge vectors yield ~50% accuracy (random guessing). A domain-specific *cumulative-product parity transform* maps challenges into a linearly separable space, boosting Linear SVM accuracy to **98%+**.
- **Dual Solver:** Stochastic Dual Coordinate Maximization (SDCM) solves the C-SVM dual with **O(d)** per-iteration cost via primal–dual bookkeeping.
- **GD Benchmarking:** Four gradient descent variants — Vanilla GD, SGD, Mini-batch SGD, and Variable Batch-size SGD — are compared on the C-SVM primal objective with convergence and wall-clock time analysis.
- **Classifier Comparison:** SVM, k-NN, Nearest-Class-Mean, and Decision Tree classifiers are evaluated under both raw and engineered features to demonstrate the critical role of feature design.

### Usage
```bash
cd puf_attack
python puf_attack.py
```

> **Data:** Requires `APUF_CRP.txt` (100K challenge–response pairs, 32-bit challenges). Place it in the `puf_attack/` directory.

---

## Project 2 — Decision-Tree Hangman Agent

**Goal:** Build an AI agent that plays Hangman optimally using an ID3-trained multiway decision tree.

### Architecture
- **Multiway Decision Tree Framework:** A generic, reusable tree supporting pluggable split/leaf actor interfaces, configurable depth and leaf-size constraints, ancestor-path tracking, and tree-structured visualization.
- **ID3 Training:** Splits the word corpus by character-reveal masks, selecting the character at each node that minimizes Shannon entropy over resulting partitions.
- **Arthur (AI Player):** Traverses the serialized decision tree to guess words. At each internal node, it sends the character query to the game host; at a leaf, it guesses all remaining characters in one shot.
- **Merlin (Game Host):** Manages game state — reveals matched characters, tracks errors, and enforces the mistake threshold.
- **Mediator:** Orchestrates batch evaluation of Arthur vs. Merlin across the entire word corpus, reporting win/loss rates and error statistics.

### Usage
```bash
cd hangman_bot

# Step 1: Train the decision tree (generates dt.mdl)
python train_id3.py

# Step 2: Run batch AI evaluation
python mediator.py

# Step 3 (optional): Play interactively
python hangman.py
```

> **Data:** Requires a `base` file containing one word per line (English word corpus). Place it in the `hangman_bot/` directory.

---

## Project 3 — Gaussian Generative Models on MNIST

**Goal:** Train class-conditional multivariate Gaussian models for MNIST digit classification, with robust handling of missing/censored pixels.

### Key Ideas
- **Generative Model:** Learns per-class mean vectors, full covariance matrices, and priors from 60K training images.
- **Double Inference (Baseline):** Standard two-step approach — first predict the label using observed pixels, then reconstruct missing pixels conditioned on the predicted class.
- **Joint MAP Inference:** A single-pass algorithm that simultaneously predicts the label and reconstructs missing pixels using Cholesky-based solvers, leveraging the Schur complement of partitioned covariance matrices.
- **Robustness Benchmarking:** Classification accuracy and inference time are evaluated under progressive central pixel censoring from 2% to 73%, with side-by-side comparison of single vs. double inference methods.

### Usage
```bash
cd gaussian_mnist
python gaussian_classifier.py
```

> **Data:** MNIST is auto-downloaded via `keras.datasets.mnist`.

---

## Requirements

```
numpy
scipy
scikit-learn
matplotlib
colorama
tensorflow   # for MNIST data loading only
```

Install with:
```bash
pip install -r requirements.txt
```

---

## License

MIT License
