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

## Title

**ReFlow-Net: A Multi-Stream Deep Learning Model for Estimating Agricultural Return Flow**

## Journal

**Computers and Electronics in Agriculture**

Journal website:

https://www.sciencedirect.com/journal/computers-and-electronics-in-agriculture

## Status

**Under Review**

## Author

**Seyd Teymoor Seydi**

---

# Abstract

Accurate prediction of agricultural return flow (ARF) is essential for effective water management but remains challenging due to the complex interactions between irrigation practices, climate variability, and watershed hydrological memory.

This study introduces **ReFlow-Net**, a multi-stream deep neural network designed to forecast daily agricultural return flow at **1-, 7-, and 14-day lead times**. The proposed framework combines ConvLSTM, bidirectional LSTM, and multi-layer perceptron modules to extract representative features from input variables with temporal resolutions ranging from daily to annual scales.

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

