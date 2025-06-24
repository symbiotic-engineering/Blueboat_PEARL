# PEARL Project
A multidisciplinary design, analysis, and optimization (MDAO) approach for the development of an offshore unmanned platform called PEARL (Platform for Extending the AUV to Longer Ranges). PEARL is a novel concept designed to enhance the operational range of autonomous underwater vehicles (AUVs) by recharging and backing up their data.


## Environment Setup

This project uses a Conda environment for reproducibility. Follow these steps to set up your environment:

### 1. Install Miniconda (if you don't have conda)

- Download the Miniconda installer.

### 2. Clone the PEARL repository (if you haven't already)
```bash
git clone <repo-url>
cd PEARL
```

### 3. Create the PEARL environment
```bash
conda env create -f environment.yml
```

### 4. Activate the environment
```bash
conda activate pearl
```

## Running Optimization and Data Collection

### 1. Run Optimization
To run the full optimization using the genetic algorithm and constraints/objectives defined in the model, use:

```bash
python run.py
```
This will perform a full design optimization and record results using OpenMDAO's driver and recorder and stores in a sqlite file.

### 2. Run Data Collection for Surrogate Modeling or Bayesian Optimization
To generate a dataset of random model evaluations (for Gaussian Process Regression, Bayesian Optimization, etc.), use:

```bash
python run_random_samples.py
```
This will sample random points in the design space, run the model for each, and save the results to `pearl_random_samples.csv` for later use in surrogate modeling or machine learning workflows.

---


