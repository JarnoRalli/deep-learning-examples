# 1 Conda Virtual Environments

This directory contains virtual Conda environments. If you want faster package resolving, try out [Micromamba](https://mamba.readthedocs.io/en/latest/user_guide/micromamba.html).

## 1.1 Environments

Following YAML configuration files for Conda environments are available:

* [huggingface.yml](./huggingface.yml)
  * **Environment name:** huggingface
  * **Python:** Python 3.12
  * **Packages:** torch, torchvision, transformers[torch], datasets, evaluate, etc.
* [financial.yml](./financial.yml)
  * **Environment name:** financial
  * **Python:** Python 3.12
  * **Packages:** Numpy, Pandas, Scikit-learn, etc.
* [tensorflow-cuda13.yml](./tensorflow-cuda13.yml)
  * **Environment name:** tensorflow-cuda13
  * **Python:** Python 3.12
  * **Packages:** tensorflow-cuda13[and-cuda]
  * **Use the following to create the environment:** `PYTHONNOUSERSITE=1 conda env create -f tensorflow-cuda13.yml`

You can create a new virtual environment as follows:

```bash
conda env create -f <NAME-OF-THE-FILE>
```

Once the environment has been created, you can activate it by executing the following command:

```bash
conda activate <NAME-OF-THE-ENVIRONMENT>
```

## 1.2 Testing Presence of GPU in PyTorch

In order to test if GPU is detected by PyTorch, you can run the following from terminal:

```shell
python -c "import torch; print(torch.cuda.is_available())"
```

