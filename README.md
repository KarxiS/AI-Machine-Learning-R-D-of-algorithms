# AI & ML Algorithm Research

This repository contains core implementations of AI algorithms built from scratch to ensure performance and deep understanding of the underlying mechanics.

## What's Inside

### 1. Game State Search Engine (C++)
*   **File:** `src/cpp/search_solver.cc`
*   **What it does:** Solves state-space search problems (like game trees) using **BFS**, **DFS**, and **A*** algorithms.
*   **Why C++?** For direct memory management. The code actively monitors RSS (Resident Set Size) to stay within strict memory limits (e.g., 50MB buffer), which is critical for high-performance game servers.
*   **Key Logic:** Uses custom heuristics to guide the A* search, minimizing the number of nodes expanded.

### 2. Autodiff Engine (Python + NumPy)
*   **File:** `src/python/mini_torch.py`
*   **What it does:** A lightweight automatic differentiation library (like a mini-PyTorch).
*   **How it works:** Implements a dynamic computational graph. You define operations (add, multiply, dot product, ReLU), and it automatically calculates gradients via backpropagation.
*   **Tech Stack:** Pure NumPy for matrix operations.

### 3. Game Outcome Predictor (Python)
*   **File:** `src/python/dicewars_classifier.py`
*   **What it does:** Predicts the winner of a "Dicewars" game based on game state features.
*   **Approaches:**
    *   **Generative:** Gaussian MLE (Maximum Likelihood Estimation) to model data distributions.
    *   **Discriminative:** Logistic Regression implemented manually (gradient descent, cross-entropy loss) without high-level ML frameworks.
*   **Result:** Achieves >90% accuracy, useful as a heuristic value function for the search engine.

### 4. Evolutionary Data Analysis
*   **File:** `src/python/lab_exercises.ipynb`
*   **What it does:** Analyzes logs from an evolutionary algorithm designing hardware adders. Uses Pandas and Regex to parse large log files and visualize fitness progress over generations.

## Tech Stack
*   **Languages:** C++ (STL), Python 3
*   **Libraries:** NumPy, Pandas, Matplotlib, Scipy
*   **Concepts:** Graph Search, Backpropagation, Gradient Descent, MLE, Memory Optimization.
