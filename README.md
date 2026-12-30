# ReFlow-Net: A Multi-Stream Deep Learning Model for Estimating Agricultural Return Flow

![Status](https://img.shields.io/badge/Status-Under%20Review-orange)
![Journal](https://img.shields.io/badge/Journal-Computers%20and%20Electronics%20in%20Agriculture-blue)
![Deep Learning](https://img.shields.io/badge/Method-Deep%20Learning-green)

## Overview

**ReFlow-Net** is a novel multi-stream deep learning framework developed for predicting **agricultural return flow (ARF)** at multiple forecasting horizons. Accurate estimation of agricultural return flow is critical for improving irrigation management, water allocation, and sustainable water resource planning, especially in heavily irrigated agricultural regions.

The model integrates multiple deep learning architectures, including:

- **Convolutional Long Short-Term Memory (ConvLSTM)**
- **Bidirectional Long Short-Term Memory (BiLSTM)**
- **Multi-Layer Perceptron (MLP)**

to learn complex relationships between hydrological memory, meteorological conditions, irrigation scheduling, and landscape characteristics.

This repository provides the implementation of ReFlow-Net for daily agricultural return flow prediction at **1-day, 7-day, and 14-day lead times**.

---

# Paper Information
ReFlow-Net

A multi-stream deep learning model for short- to medium-range agricultural return flow forecasting

DOI

Authors

Seyd Teymoor Seydi, Kendra Figgins, David Hoekema, John T. Abatzoglou, Ashok Mishra, Amir AghaKouchak, Ali Mirchi, Dale Hamilton, Mojtaba Sadegh

Publication

Computers and Electronics in Agriculture, Volume 258, Part B, 2027, 112761 ISSN: 0168-1699

DOI: https://doi.org/10.1016/j.compag.2026.112761
ScienceDirect: https://www.sciencedirect.com/science/article/pii/S0168169926013591
Abstract

Agricultural return flow (ARF) prediction is critical for integrated water management, but it remains challenging due to the complex interplay of human and natural factors. We present a novel deep learning architecture, ReFlow-Net, for ARF forecasting at short- (1-day-ahead) to medium-range horizons (7- & 14-day-ahead). ReFlow-Net processes heterogeneous drivers across multiple spatiotemporal scales through independent streams to capture high-level semantic features while preserving stream-specific information before fusion, enabling it to learn more discriminative patterns. Our proposed process-informed loss function combines Huber loss with a dynamically adjusted threshold, a 1.5× penalty for ARF underestimation, and an L2 regularization term to maintain temporal coherence during typical flow conditions while accurately capturing flow fluctuations. Applied to Idaho's Twin Falls Canal Company service area, ReFlow-Net demonstrates remarkable predictive skill for 1-day-ahead ARF forecasts (R² = 0.953). Its accuracy, however, declines sharply for 7- & 14-day-ahead horizons. Further analysis indicates that hydrological memory dominates short-range transitions, shifting to a forcing-dominated hydrological response at medium range. Feeding ReFlow-Net with future weather predictions and irrigation schedules notably enhances prediction accuracy (R² = 0.821 for 14-day-ahead ARF predictions). Correlation and ablation analyses indicate the outsized importance of applied irrigation rates in modulating ARF; even weather and vegetation indices impact ARF through applied irrigation. ReFlow-Net outperformed baseline persistence, machine learning, and deep learning models applied to ARF forecasting in our study area. As climate change and human pressures intensify competing water demands, ReFlow-Net offers a framework for accurate ARF prediction to meet downstream water demand.

Keywords

Agricultural Return Flow · Environmental Flow · Irrigated Agriculture · Convolutional LSTM · Machine Learning · Multi-stream Deep Learning Structure

Citation

If you use this work, please cite:

bibtex
@article{seydi2027reflownet,
  title   = {{ReFlow-Net}: A multi-stream deep learning model for short- to medium-range agricultural return flow forecasting},
  author  = {Seydi, Seyd Teymoor and Figgins, Kendra and Hoekema, David and Abatzoglou, John T. and Mishra, Ashok and AghaKouchak, Amir and Mirchi, Ali and Hamilton, Dale and Sadegh, Mojtaba},
  journal = {Computers and Electronics in Agriculture},
  volume  = {258},
  pages   = {112761},
  year    = {2027},
  issn    = {0168-1699},
  doi     = {10.1016/j.compag.2026.112761}
}

The model was evaluated in the **Twin Falls Canal Company (TFCC) service area, Idaho, USA**, one of the major irrigated agricultural regions in the western United States.

ReFlow-Net achieved strong predictive performance for short-term forecasting, obtaining:

| Forecast Horizon | R² |
|---|---:|
| 1-day ahead | 0.953 |
| 7-day ahead | 0.655 |
| 14-day ahead | 0.631 |

By incorporating future weather predictions and irrigation diversion scheduling information, model performance improved substantially:

| Forecast Horizon | Improved R² |
|---|---:|
| 7-day ahead | 0.959 |
| 14-day ahead | 0.821 |

Input ablation experiments demonstrated that:

- Historical return flow strongly controls prediction accuracy due to hydrological memory.
- Weather variables, especially atmospheric evaporative demand, provide important predictive information.
- Land cover and land-use variables have comparatively limited influence.

ReFlow-Net provides a transferable deep learning framework for agricultural water management under increasing climate variability and water demand.

---

# Model Architecture

ReFlow-Net uses a multi-stream architecture designed to capture different temporal characteristics of hydrological processes.

