# Installation

You need Python 3.11 or newer.

```bash
pip install causal-finder
```

This also installs NumPy, SciPy, pandas and scikit-learn if you do not have them.
The package installs as `causal-finder` and imports as `causal_finder`:

```python
import causal_finder as cf

print(cf.__version__)
```

## Use a virtual environment

A virtual environment keeps the packages of one project apart from the others.
It is optional, but saves trouble.

=== "macOS and Linux"

    ```bash
    python3 -m venv .venv
    source .venv/bin/activate
    pip install causal-finder
    ```

=== "Windows"

    ```powershell
    py -m venv .venv
    .venv\Scripts\Activate.ps1
    pip install causal-finder
    ```

=== "conda"

    ```bash
    conda create -n causal python=3.13
    conda activate causal
    pip install causal-finder
    ```

## Optional extras

| Command | Adds |
|---|---|
| `pip install "causal-finder[viz]"` | export of graphs to networkx |
| `pip install "causal-finder[spark]"` | running on Spark (needs Java 17 or newer) |
| `pip install "causal-finder[mlflow]"` | logging of results to MLflow |

## Try it without installing

[Open the campaign example in Colab](https://colab.research.google.com/github/calvinnguyen8k/causal-finder/blob/main/examples/campaign_targeting_paradox.ipynb):
it runs in your browser.

## Install the newest code

To get changes that are not released yet, or to work on the library itself:

```bash
git clone https://github.com/calvinnguyen8k/causal-finder.git
cd causal-finder
pip install -e ".[dev]"
```

**Next:** [your first analysis](first-analysis.md).
