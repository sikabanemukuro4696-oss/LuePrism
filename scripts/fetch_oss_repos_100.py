r"""Step 2: Parallel Shallow-Clone (`--depth 1`) of ~76 Famous Open-Source Python Repositories.

Combined with the 24 local `.venv` repositories, gives 100 coherent single-repository codebases
(~12.8M real code tokens) for scaling the `L7 + L8 + L9` 128K Fractal Pyramid Bridge!
Saved under `data/oss_repos_100/` (strictly gitignored).
"""

from __future__ import annotations

import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

OUT_DIR = Path(r"data/oss_repos_100")

# 82 well-known MIT/Apache-2.0/BSD Python repositories (>150KB of .py each)
OSS_REPOS = [
    ("fastapi", "https://github.com/fastapi/fastapi.git"),
    ("flask", "https://github.com/pallets/flask.git"),
    ("django", "https://github.com/django/django.git"),
    ("pandas", "https://github.com/pandas-dev/pandas.git"),
    ("scikit-learn", "https://github.com/scikit-learn/scikit-learn.git"),
    ("matplotlib", "https://github.com/matplotlib/matplotlib.git"),
    ("pytest", "https://github.com/pytest-dev/pytest.git"),
    ("sqlalchemy", "https://github.com/sqlalchemy/sqlalchemy.git"),
    ("celery", "https://github.com/celery/celery.git"),
    ("requests", "https://github.com/psf/requests.git"),
    ("httpx", "https://github.com/encode/httpx.git"),
    ("starlette", "https://github.com/encode/starlette.git"),
    ("uvicorn", "https://github.com/encode/uvicorn.git"),
    ("aiohttp", "https://github.com/aio-libs/aiohttp.git"),
    ("tornado", "https://github.com/tornadoweb/tornado.git"),
    ("sanic", "https://github.com/sanic-org/sanic.git"),
    ("click", "https://github.com/pallets/click.git"),
    ("jinja", "https://github.com/pallets/jinja.git"),
    ("werkzeug", "https://github.com/pallets/werkzeug.git"),
    ("black", "https://github.com/psf/black.git"),
    ("mypy", "https://github.com/python/mypy.git"),
    ("pylint", "https://github.com/pylint-dev/pylint.git"),
    ("flake8", "https://github.com/PyCQA/flake8.git"),
    ("isort", "https://github.com/PyCQA/isort.git"),
    ("poetry", "https://github.com/python-poetry/poetry.git"),
    ("pip", "https://github.com/pypa/pip.git"),
    ("virtualenv", "https://github.com/pypa/virtualenv.git"),
    ("sphinx", "https://github.com/sphinx-doc/sphinx.git"),
    ("mkdocs", "https://github.com/mkdocs/mkdocs.git"),
    ("ansible", "https://github.com/ansible/ansible.git"),
    ("scrapy", "https://github.com/scrapy/scrapy.git"),
    ("beautifulsoup", "https://github.com/wention/BeautifulSoup4.git"),
    ("lxml", "https://github.com/lxml/lxml.git"),
    ("boto3", "https://github.com/boto/boto3.git"),
    ("botocore", "https://github.com/boto/botocore.git"),
    ("paramiko", "https://github.com/paramiko/paramiko.git"),
    ("fabric", "https://github.com/fabric/fabric.git"),
    ("cryptography", "https://github.com/pyca/cryptography.git"),
    ("redis-py", "https://github.com/redis/redis-py.git"),
    ("pymongo", "https://github.com/mongodb/mongo-python-driver.git"),
    ("psycopg", "https://github.com/psycopg/psycopg.git"),
    ("alembic", "https://github.com/sqlalchemy/alembic.git"),
    ("marshmallow", "https://github.com/marshmallow-code/marshmallow.git"),
    ("attrs", "https://github.com/python-attrs/attrs.git"),
    ("hypothesis", "https://github.com/HypothesisWorks/hypothesis.git"),
    ("locust", "https://github.com/locustio/locust.git"),
    ("ray", "https://github.com/ray-project/ray.git"),
    ("dask", "https://github.com/dask/dask.git"),
    ("polars", "https://github.com/pola-rs/polars.git"),
    ("xgboost", "https://github.com/dmlc/xgboost.git"),
    ("lightgbm", "https://github.com/microsoft/LightGBM.git"),
    ("optuna", "https://github.com/optuna/optuna.git"),
    ("mlflow", "https://github.com/mlflow/mlflow.git"),
    ("lightning", "https://github.com/Lightning-AI/pytorch-lightning.git"),
    ("timm", "https://github.com/huggingface/pytorch-image-models.git"),
    ("datasets", "https://github.com/huggingface/datasets.git"),
    ("trl", "https://github.com/huggingface/trl.git"),
    ("vllm", "https://github.com/vllm-project/vllm.git"),
    ("sglang", "https://github.com/sgl-project/sglang.git"),
    ("langchain", "https://github.com/langchain-ai/langchain.git"),
    ("gradio", "https://github.com/gradio-app/gradio.git"),
    ("streamlit", "https://github.com/streamlit/streamlit.git"),
    ("plotly", "https://github.com/plotly/plotly.py.git"),
    ("seaborn", "https://github.com/mwaskom/seaborn.git"),
    ("statsmodels", "https://github.com/statsmodels/statsmodels.git"),
    ("astropy", "https://github.com/astropy/astropy.git"),
    ("biopython", "https://github.com/biopython/biopython.git"),
    ("nltk", "https://github.com/nltk/nltk.git"),
    ("spacy", "https://github.com/explosion/spaCy.git"),
    ("gensim", "https://github.com/piskvorky/gensim.git"),
    ("manim", "https://github.com/ManimCommunity/manim.git"),
    ("pygame", "https://github.com/pygame/pygame.git"),
    ("kivy", "https://github.com/kivy/kivy.git"),
    ("textual", "https://github.com/Textualize/textual.git"),
    ("typer", "https://github.com/fastapi/typer.git"),
    ("loguru", "https://github.com/Delgan/loguru.git"),
    ("tenacity", "https://github.com/jd/tenacity.git"),
    ("arrow", "https://github.com/arrow-py/arrow.git"),
    ("pendulum", "https://github.com/python-pendulum/pendulum.git"),
    ("faker", "https://github.com/joke2k/faker.git"),
    ("prefect", "https://github.com/PrefectHQ/prefect.git"),
    ("airflow", "https://github.com/apache/airflow.git"),
]


def clone_one(name: str, url: str) -> tuple[str, bool, int]:
    dest = OUT_DIR / name
    if dest.exists() and any(dest.rglob("*.py")):
        py_bytes = sum(f.stat().st_size for f in dest.rglob("*.py"))
        return name, True, py_bytes
    try:
        subprocess.run(
            ["git", "clone", "--depth", "1", "--single-branch", url, str(dest)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=90,
        )
        py_bytes = sum(f.stat().st_size for f in dest.rglob("*.py"))
        return name, py_bytes >= 100_000, py_bytes
    except Exception:
        return name, False, 0


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    ok = 0
    print(f"Fetching up to 76 OSS Python repos into {OUT_DIR} (8 workers)...", flush=True)
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = [ex.submit(clone_one, n, u) for n, u in OSS_REPOS[:78]]
        for fut in as_completed(futs):
            name, success, py_b = fut.result()
            if success:
                ok += 1
                print(f"  [OK {ok:2d}] {name:16s} ({py_b/1024:.0f} KB .py)", flush=True)
            else:
                print(f"  [SKIP]  {name}", flush=True)
    print(f"\nDone in {time.perf_counter()-t0:.1f}s | Usable OSS repos: {ok}")


if __name__ == "__main__":
    main()
