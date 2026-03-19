# SortedCBR

A high-performance **Case-Based Reasoning (CBR) library** specializing in efficient k-Nearest Neighbors (k-NN) retrieval. SortedCBR is implemented in C++ with language bindings for Java and Python, providing optimized memory management and computational efficiency through FlatBuffers serialization.

## Table of Contents

- [Overview](#overview)
- [Features](#features)
- [System Requirements](#system-requirements)
- [Building SortedCBR](#building-sortedcbr)
- [Directory Structure](#directory-structure)
- [Benchmarking](#benchmarking)
- [Dependencies](#dependencies)
- [License](#license)

## Overview

SortedCBR is a specialized library designed to accelerate case retrieval in knowledge-based systems through optimized k-NN search algorithms. The implementation prioritizes both memory efficiency and computational performance, making it suitable for large-scale case bases in machine learning and artificial intelligence applications.



## Features

- **Efficient k-NN Retrieval**: Optimized algorithms for fast nearest neighbor search
- **FlatBuffers Integration**: High-performance serialization for minimal memory overhead
- **Python Integration**: Direct Python bindings for seamless integration


## System Requirements

### Compilation & Runtime

- **Operating System**: Windows only
- **Architecture**: x64 (64-bit)
- **Compiler**: Visual Studio 2019 or later (C++17 or higher)
- **Build Tool**: CMake 3.15 or later

### Runtime Dependencies

- FlatBuffers 25.2.10 (included in `SortedCBR/dependencies/flatbuffers/`)
- Python 3.8 or later (for benchmark execution)
- NumPy, Pandas, scikit-learn (for benchmark comparisons)

## Building SortedCBR

### Prerequisites

Ensure you have Visual Studio 2019+ installed with C++ development tools. The project includes FlatBuffers 25.2.10 as a dependency, which does not require separate installation.

### Compilation Steps

1. **Open the Visual Studio Solution**
   ```bash
   cd SortedCBR
   start SortedCBR.sln
   ```

2. **Configure the Build**
   - Select the target configuration: **Release** (recommended for production)
   - Ensure the platform is set to **x64**

3. **Build the Projects**
   - In the Solution Explorer, right-click on the solution and select **Build Solution**
   - Alternatively, use the Build menu: `Build → Build Solution`

4. **Output Binaries**
   The compiled binaries will be located in:
   - Debug build: `SortedCBR/lib/Debug/`
   - Release build: `SortedCBR/lib/Release/`

### Build Configuration Details

The solution contains two primary projects:

- **SortedCBR_core**: Core C++ implementation of the k-NN algorithm


## Directory Structure

```
SortedCBR/
├── SortedCBR/                    # Visual Studio solution and core projects
│   ├── SortedCBR.sln            # Visual Studio solution file
│   ├── dependencies/            # Third-party dependencies
│   │   └── flatbuffers/        # FlatBuffers 25.2.10 library
│   ├── lib/                     # Compiled binaries
│   │   ├── Debug/              # Debug builds
│   │   └── Release/            # Release builds (recommended)
│   ├── projects/               # Visual Studio projects
│   │   ├── SortedCBR_core/     # Core C++ implementation
│   │   └── SortedCBR_JNI/      # Java bindings
│   └── src/                    # Source code
│       ├── SortedCBR_core/    # Core algorithm implementations
│       └── SortedCBR_JNI/     # JNI wrapper implementations
│
└── Benchmarks/                  # Performance benchmarking suite
    ├── main.py                 # Main benchmark orchestrator
    ├── genetic.py              # Genetic algorithm for parameter optimization
    ├── datasets/               # Dataset storage
    ├── resources/              # FlatBuffers schema definitions
    ├── results/                # Benchmark results and metrics
    ├── scripts/                # Utility scripts and benchmark runners
    └── configs/                # Configuration files for each dataset
```

## Benchmarking

### Overview

The **Benchmarks** directory contains a comprehensive performance evaluation suite that measures SortedCBR's efficiency across diverse, real-world datasets. The benchmarking framework compares SortedCBR's k-NN implementation against the scikit-learn baseline, providing actionable performance metrics for different use cases.

### Benchmark Datasets

The following public datasets from Kaggle are used for evaluation:

1. **Employee Dataset**
   - [Employee Dataset - Kaggle](https://www.kaggle.com/datasets/tawfikelmetwally/employee-dataset)

2. **Loan Approval Dataset**
   - [Loan Approval Prediction - Kaggle](https://www.kaggle.com/datasets/adityakadiwal/loan-approval-prediction-dataset)

3. **Water Potability Dataset**
   - [Water Potability - Kaggle](https://www.kaggle.com/datasets/adityakadiwal/water-potability)

4. **Stellar Classification Dataset**
   - [Stellar Classification - Kaggle](https://www.kaggle.com/datasets/jsonali2003/stellar-classification-dataset)

### Running Benchmarks

#### Prerequisites

Ensure you have Python 3.8+ installed with the following packages:
- NumPy
- Pandas  
- scikit-learn (sklearn)

Install dependencies via pip:

```bash
pip install numpy pandas scikit-learn
```

#### Execution Steps

1. **Navigate to the Benchmarks Directory**
   ```bash
   cd Benchmarks
   ```

2. **Run the Benchmark Suite**
   
   Execute the main benchmark script from the Benchmarks directory:
   ```bash
   python main.py
   ```

   This will:
   - Load the compiled SortedCBR native library (SortedCBR_core.dll)
   - Execute k-NN retrieval tests across all four datasets
   - Measure execution time, memory consumption, and accuracy
   - Generate detailed performance reports
   - Save results in the `results/` directory

3. **Visualize Results**

   After benchmarks complete, generate comprehensive performance visualizations:
   ```bash
   python scripts/benchmark_visualizer.py
   ```

   This produces:
   - Execution time comparisons (SortedCBR vs scikit-learn)
   - Memory consumption charts
   - Accuracy distributions
   - Performance scaling analysis

### Benchmark Results Location

All benchmark outputs are stored in:

```
Benchmarks/results/
├── raw/                  # Raw benchmark metrics
│   ├── employee/
│   ├── loan_approval/
│   ├── stellar/
│   └── water_potability/
```

## Dependencies

### FlatBuffers 25.2.10

SortedCBR utilizes **FlatBuffers 25.2.10** as its primary serialization framework. FlatBuffers is a high-performance serialization library maintained by Google, providing:

- **Zero-Copy Deserialization**: Direct in-memory access to serialized data without intermediate object creation, resulting in significantly faster data access
- **Reduced Memory Footprint**: Efficient binary format minimizes storage requirements compared to traditional JSON or Protocol Buffers
- **Cross-Language Compatibility**: Seamless data exchange between C++, Java, and Python through automatically generated language bindings
- **Production-Ready**: Widely used in high-performance systems requiring both speed and memory efficiency

The FlatBuffers library is **included in the `SortedCBR/dependencies/flatbuffers/` directory** and is automatically linked during the build process. No external installation or configuration is required.

**Included Components**:
- FlatBuffers 25.2.10 headers and core implementation
- Pre-configured schema definitions for SortedCBR data structures
- Supporting utilities for schema compilation and code generation

### Python Benchmark Dependencies

The benchmark suite requires the following Python packages:

- **NumPy**: Numerical computing and array operations
- **Pandas**: Data manipulation and analysis
- **scikit-learn**: Machine learning algorithms and metrics

These are automatically available when you install dependencies via pip:
```bash
pip install numpy pandas scikit-learn
```

## License

[Specify your license here]
