# Plants Diseases Detection (Experimental)

This repository contains an experimental project for detecting plant diseases using deep learning. The main goal of this repo was experimentation and tracking different model versions using **MLflow**. A lightweight, deployable version of this project is available [here](https://github.com/AbdelhamidKHELLADI/plants_disease_detection_lite).

---

## Table of Contents

- [Project Overview](#project-overview)  
- [Dataset](#dataset)  
- [Class Distribution](#class-distribution)  
- [Model Performance](#model-performance)  
- [MLflow Tracking](#mlflow-tracking)  
- [Deployable Version](#deployable-version)  
- [Usage](#usage)  
- [License](#license)  

---

## Project Overview

This project explores different deep learning models for plant disease classification. Experiments include tracking metrics, hyperparameters, and model versions using **MLflow**. The focus was on research and experimentation rather than production deployment.  

---

## Dataset

The dataset used in this project is the [New Plant Diseases Dataset](https://www.kaggle.com/datasets/vipoooool/new-plant-diseases-dataset) from Kaggle.
It consists of approximately 87,000 RGB images of healthy and diseased crop leaves, categorized into 38 different classes.
The dataset is divided into training, validation, and testing sets, with images organized per class


## Model Performance

The accuracy per class for the best experimental model is visualized below:

![Accuracy per Class](etc/accuracy_per_class.png)

---

## MLflow Tracking

All experiments, including model versions, hyperparameters, and metrics, were tracked using **MLflow**. You can reproduce or explore experiments by running:

```bash
mlflow ui
```
This will start a local MLflow dashboard to visualize metrics, parameters, and models.

## Deployable Version
A lightweight, production-ready version of this project is available here. It can be easily deployed on edge devices or using Flask or FastAPI.

## Usage
Clone the repository:

```bash
git clone https://github.com/AbdelhamidKHELLADI/plants_diseases_detection.git
cd plants_diseases_detection
```
Install dependencies:

```bash
pip install -r requirements.txt
```
Run experiments or train models using the scripts provided. Track experiments with MLflow as described above.

## License
This project is licensed under the MIT License. See the LICENSE file for details.

---
