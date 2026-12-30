<div align="center">

# Advanced Deep Learning Labs

### From modern neural architectures to reliable and distributed AI

**A curated collection of six hands-on projects in advanced Artificial Intelligence**  
* Siham TALBI · ENSA de Fès · Academic Year 2026–2027 *

<p>
  <img src="https://img.shields.io/badge/Python-3.x-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/Deep%20Learning-Research%20Labs-7C3AED?style=for-the-badge" alt="Deep Learning">
  <img src="https://img.shields.io/badge/Google%20Colab-Experiments-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white" alt="Google Colab">
  <img src="https://img.shields.io/badge/Status-Academic%20Portfolio-16A34A?style=for-the-badge" alt="Academic portfolio">
</p>

[Explore the notebooks](#-project-roadmap) · [Browse the reports](#-technical-reports) · [Technologies](#-technology-stack)

</div>

---

## ✨ Overview

This repository brings together six practical projects exploring key directions in modern AI: **large language models, multimodal and generative vision, graph representation learning, reinforcement learning, explainable and robust AI, and federated/continual learning**.

Each project combines implementation, experiments, visual analysis, and discussion of limitations. The notebooks are the executable work; the accompanying reports document the methodology and interpret the results.

> **Focus:** understand not only how models are built, but also how to evaluate their behaviour, trade-offs, robustness, and practical limitations.

## 🧭 Project roadmap

<table>
<tr>
<td width="50%" valign="top">

### 01 · Transformers, LoRA & RAG

<img src="assets/tp1-rag-architecture.png" alt="Mini RAG architecture" width="100%">

Explore attention mechanisms, parameter-efficient adaptation with LoRA, and a retrieval-augmented generation pipeline using document chunking, TF-IDF retrieval, and grounded answers.

**Key topics:** Self-Attention · Transformers · LoRA · RAG · Retrieval · Provenance

[Notebook](01_attention_lora_rag.ipynb) · [Report](reports/TP1_Attention_LoRA_RAG.pdf)

</td>
<td width="50%" valign="top">

### 02 · Multimodal & Generative Vision

<img src="assets/tp2-clip-similarity.png" alt="CLIP image-text similarity matrix" width="100%">

Study image classification with Vision Transformers, image-text matching with CLIP, latent representations with Variational Autoencoders, and diffusion-based denoising concepts.

**Key topics:** ViT · CLIP · VAE · Latent Space · Diffusion

[Notebook](02_vit_clip_vae_diffusion.ipynb) · [Report](reports/TP2_ViT_CLIP_VAE_Diffusion.pdf)

</td>
</tr>
<tr>
<td width="50%" valign="top">

### 03 · Graph Neural Networks & SimCLR

<img src="assets/tp3-gnn-label-budget.png" alt="Validation F1 and PR-AUC versus label budget" width="100%">

Investigate graph-based learning on the MUSAE social network, compare supervised GCN learning with contrastive representations, and analyse performance under different label budgets.

**Key topics:** GCN · GNN · SimCLR · Contrastive Learning · MUSAE

[Notebook](03_gnn_simclr.ipynb) · [Report](reports/TP3_GNN_SimCLR_MUSAE.pdf)

</td>
<td width="50%" valign="top">

### 04 · Deep Reinforcement Learning

<img src="assets/tp4-dqn-trajectory.png" alt="DQN and heuristic policy trajectory comparison" width="100%">

Build and evaluate DQN agents across constrained decision-making environments, including energy storage, residential EV charging, and AWS server autoscaling.

**Key topics:** MDP · Gymnasium · DQN · Double DQN · Dueling DQN · Policy Analysis

[Notebook](04_deep_reinforcement_learning.ipynb) · [Report](reports/TP4_Deep_Reinforcement_Learning.pdf)

</td>
</tr>
<tr>
<td width="50%" valign="top">

### 05 · Explainable, Reliable & Robust AI

<img src="assets/tp5-gradcam-explanations.png" alt="Grad-CAM explanations before and after perturbation" width="100%">

Audit a traffic-sign classifier on GTSRB through visual explanations, probability calibration, and adversarial robustness experiments.

**Key topics:** GTSRB · CNN · Grad-CAM · Integrated Gradients · Calibration · FGSM · PGD

[Notebook](05_xai_robustness_gtsrb.ipynb) · [Report](reports/TP5_XAI_Reliability_Robustness.pdf)

</td>
<td width="50%" valign="top">

### 06 · Federated & Continual Learning

<img src="assets/tp6-continual-learning.png" alt="Accuracy evolution and forgetting analysis" width="100%">

Simulate federated training with FedAvg on MotionSense, study catastrophic forgetting across sequential tasks, and evaluate Elastic Weight Consolidation (EWC).

**Key topics:** FedAvg · CNN 1D · MotionSense · Continual Learning · EWC · Fisher Information

[Notebook](06_federated_continual_learning.ipynb) · [Report](reports/TP6_Federated_Continual_Learning.pdf)

</td>
</tr>
</table>

## 🧪 Experimental approach

Across the six projects, the work includes:

- **Implementation:** building and adapting neural architectures and training pipelines.
- **Evaluation:** using task-relevant metrics rather than relying on a single score.
- **Visual analysis:** inspecting attention, similarity matrices, learning curves, explanations, and policy behaviour.
- **Ablation and comparison:** studying the impact of selected hyperparameters, model variants, and training strategies.
- **Critical discussion:** documenting observed limitations and distinguishing experimental observations from broader claims.

## 🛠️ Technology stack

<p>
  <img src="https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/TensorFlow-FF6F00?style=flat-square&logo=tensorflow&logoColor=white" alt="TensorFlow">
  <img src="https://img.shields.io/badge/Keras-D00000?style=flat-square&logo=keras&logoColor=white" alt="Keras">
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white" alt="scikit-learn">
  <img src="https://img.shields.io/badge/Gymnasium-0081A5?style=flat-square" alt="Gymnasium">
  <img src="https://img.shields.io/badge/Google%20Colab-F9AB00?style=flat-square&logo=googlecolab&logoColor=white" alt="Google Colab">
  <img src="https://img.shields.io/badge/Matplotlib-11557C?style=flat-square" alt="Matplotlib">
</p>

*The exact framework and libraries vary by notebook. Refer to each notebook for its environment and dependencies.*

## 📂 Repository structure

```text
advanced-deep-learning-labs/
├── 01_attention_lora_rag.ipynb
├── 02_vit_clip_vae_diffusion.ipynb
├── 03_gnn_simclr.ipynb
├── 04_deep_reinforcement_learning.ipynb
├── 05_xai_robustness_gtsrb.ipynb
├── 06_federated_continual_learning.ipynb
├── assets/
│   ├── tp1-rag-architecture.png
│   ├── tp2-clip-similarity.png
│   ├── tp3-gnn-label-budget.png
│   ├── tp4-dqn-trajectory.png
│   ├── tp5-gradcam-explanations.png
│   └── tp6-continual-learning.png
└── reports/
    ├── TP1_Attention_LoRA_RAG.pdf
    ├── TP2_ViT_CLIP_VAE_Diffusion.pdf
    ├── TP3_GNN_SimCLR_MUSAE.pdf
    ├── TP4_Deep_Reinforcement_Learning.pdf
    ├── TP5_XAI_Reliability_Robustness.pdf
    └── TP6_Federated_Continual_Learning.pdf
```

## 📑 Technical reports

The `reports/` directory contains the six corresponding PDF reports, with experiment details, figures, metrics, interpretations, and limitations.

## 🚀 Getting started

1. Open a notebook directly on GitHub to review its code and outputs.
2. For interactive execution, open the notebook in Google Colab.
3. Check the first cells of the notebook for dataset access, dependencies, and setup instructions.
4. Review the matching PDF report for the experimental protocol and discussion.

## 👩‍💻 Author

**Siham TALBI**  
Engineering student · Artificial Intelligence & Digital Trust  
ENSA de Fès, Morocco

---

<div align="center">

**Advanced AI · Experimentation · Evaluation · Responsible interpretation**

*Academic work — 2026/2027*

</div>
