# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The causal-finder authors
"""Where the real-data track's datasets come from, and how they are fetched and verified.

Nothing here is redistributed: :func:`fetch` downloads each file from its
source to ``benchmarks/suite/data/real/<source>/`` (git-ignored) and checks
its SHA-256 against the value below. A mismatch deletes the download and
stops; a changed file at the source is a new track version, never a silent
update (docs/design.md, Section 9.2.4).
"""

from __future__ import annotations

import hashlib
import os
import shutil
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path

DATA_DIR = Path(os.environ.get("CFBENCH_REAL_DATA", Path(__file__).resolve().parents[2] / "data" / "real"))
USER_AGENT = "cfbench-fetch (causal-finder benchmark suite)"


@dataclass(frozen=True)
class File:
    name: str
    url: str
    sha256: str
    bytes: int


@dataclass(frozen=True)
class Source:
    name: str
    title: str
    files: tuple[File, ...]
    licence: str
    citation: str
    homepage: str
    optional: bool = False  # opt-in only (licence or size): never fetched by default or in CI

    @property
    def size(self) -> int:
        return sum(f.bytes for f in self.files)


_NBER = "https://users.nber.org/~rdehejia/data/"
_FREDJO = "https://www.fredjo.com/files/"

SOURCES: dict[str, Source] = {
    s.name: s
    for s in (
        Source(
            "lalonde",
            "LaLonde / NSW job-training experiment, Dehejia-Wahba sample, with CPS-1 and PSID-1 controls",
            (
                File(
                    "nswre74_treated.txt",
                    _NBER + "nswre74_treated.txt",
                    "e7b742fe0ff07a0f45e129b4ff108bb9611cd83d53604732c48a8a0a3e20eda3",
                    29_785,
                ),
                File(
                    "nswre74_control.txt",
                    _NBER + "nswre74_control.txt",
                    "a1364cea459d953dc691a667d99194b4ad335d6d550354fe23a5d2dc58d729b5",
                    41_860,
                ),
                File(
                    "cps_controls.txt",
                    _NBER + "cps_controls.txt",
                    "dce640066f8bcdf447864b158b2cb0390bd3f8d6cbe3a27576a06926477d51f8",
                    2_574_712,
                ),
                File(
                    "psid_controls.txt",
                    _NBER + "psid_controls.txt",
                    "73ffcdd8feb7f965f8e1de9bfdb80a095542c7a95ce7f56b2e2b2a9716e858cc",
                    400_890,
                ),
            ),  # fmt: skip
            "No licence stated; published by R. Dehejia with R. LaLonde's permission.",
            "LaLonde, R. (1986), American Economic Review; Dehejia, R. and Wahba, S. (1999), JASA.",
            "https://users.nber.org/~rdehejia/nswdata.html",
        ),
        Source(
            "ihdp",
            "IHDP response surface B, 100 realisations (Hill 2011), as distributed by Shalit et al. (2017)",
            (
                File(
                    "ihdp_npci_1-100.train.npz",
                    _FREDJO + "ihdp_npci_1-100.train.npz",
                    "750697c71b4f8d7a3aafff771b56a4ac4cd83ec649bf69afb04f8a5aee41a240",
                    16_129_570,
                ),
                File(
                    "ihdp_npci_1-100.test.npz",
                    _FREDJO + "ihdp_npci_1-100.test.npz",
                    "a70a8acbcc4e8deb677cc9bf9e9dabeb17caaa37cdbb1d7ba06be7ffb929c41c",
                    1_801_570,
                ),
            ),  # fmt: skip
            "No licence stated.",
            "Hill, J. (2011), Journal of Computational and Graphical Statistics; "
            "Shalit, U., Johansson, F. and Sontag, D. (2017), ICML.",
            "https://www.fredjo.com/",
        ),
        Source(
            "hillstrom",
            "Hillstrom MineThatData e-mail campaign (64,000 customers, three randomised arms)",
            (
                File(
                    "hillstorm_no_indices.csv.gz",
                    "https://github.com/maks-sh/scikit-uplift-data/releases/download/hillstrom-v1/"
                    "hillstorm_no_indices.csv.gz",
                    "bab6578f60db5d792f1c2372c502f029152a5249cf5ea84390f3b7f885d7234f",
                    443_070,
                ),
            ),
            "No licence stated; released by K. Hillstrom as an open challenge (2008). Fetched from scikit-uplift's "
            "GitHub copy; the loader checks the published arm sizes and means.",
            "Hillstrom, K. (2008), The MineThatData e-mail analytics and data mining challenge.",
            "https://blog.minethatdata.com/2008/03/minethatdata-e-mail-analytics-and-data.html",
        ),
        Source(
            "sachs",
            "Sachs et al. (2005) single-cell protein signalling data, with a reference graph",
            (
                File(
                    "sachs.zip",
                    "https://zenodo.org/records/7681811/files/sachs.zip?download=1",
                    "42d3c5eef7804ce065dec7e16edebb606e0e5b4ae6298310e55e1ca053b959b2",
                    454_496,
                ),
            ),  # fmt: skip
            "CC BY 4.0 (granted by G. Nolan and D. Lauffenburger), Zenodo 10.5281/zenodo.7681811.",
            "Sachs, K., Perez, O., Pe'er, D., Lauffenburger, D. and Nolan, G. (2005), Science.",
            "https://doi.org/10.5281/zenodo.7681811",
        ),
        Source(
            "criteo",
            "Criteo uplift v2.1 (14 million users of randomised advertising tests, 12 anonymised features)",
            (
                File(
                    "criteo-research-uplift-v2.1.csv.gz",
                    "https://huggingface.co/datasets/criteo/criteo-uplift/resolve/"
                    "2424920019e49d52d72c13ac1143ec5d53af276b/criteo-research-uplift-v2.1.csv.gz",
                    "2716e1bf0fd157a93b5bf86924d9088419dfbac2022c6cd90030220634f616dc",
                    311_422_618,
                ),
            ),
            "CC BY-NC-SA 4.0: NON-COMMERCIAL use only. Used by benchmarks/leaky_holdouts, not by a track r1 task.",
            "Diemert, E., Betlei, A., Renaudin, C. and Amini, M.-R. (2018), A large scale benchmark for uplift "
            "modeling, AdKDD.",
            "https://huggingface.co/datasets/criteo/criteo-uplift",
            optional=True,
        ),
    )
}


class NotFetched(FileNotFoundError):
    """A dataset of the real-data track has not been downloaded yet."""


def path(source: str, name: str) -> Path:
    """The local path of one fetched file; raises :class:`NotFetched` with the command to run."""
    p = DATA_DIR / source / name
    if not p.is_file():
        raise NotFetched(f"{p} is missing; run: python benchmarks/suite/fetch.py --sources {source}")
    return p


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def is_fetched(source: str) -> bool:
    """Every file of the source is present with the right checksum."""
    s = SOURCES[source]
    return all(
        (DATA_DIR / s.name / f.name).is_file() and sha256_file(DATA_DIR / s.name / f.name) == f.sha256 for f in s.files
    )


def _download(url: str, dest: Path, timeout: float = 120) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp, open(dest, "wb") as out:  # noqa: S310 - fixed https URLs
        shutil.copyfileobj(resp, out, 1 << 20)


def fetch(source: str, force: bool = False, log=print) -> list[Path]:
    """Download every file of ``source`` that is missing or wrong, and verify each against its SHA-256."""
    s = SOURCES[source]
    folder = DATA_DIR / s.name
    folder.mkdir(parents=True, exist_ok=True)
    out = []
    for f in s.files:
        dest = folder / f.name
        if dest.is_file() and not force and sha256_file(dest) == f.sha256:
            out.append(dest)
            continue
        log(f"downloading {f.url} ({f.bytes / 1e6:.1f} MB)")
        with tempfile.NamedTemporaryFile(dir=folder, delete=False, suffix=".part") as tmp:
            tmp_path = Path(tmp.name)
        try:
            _download(f.url, tmp_path)
            got = sha256_file(tmp_path)
            if got != f.sha256:
                raise ValueError(
                    f"{f.name}: SHA-256 {got} does not match the expected {f.sha256}. The source has changed "
                    "the file; the real-data track needs a new version before it can use it."
                )
            tmp_path.replace(dest)
        finally:
            tmp_path.unlink(missing_ok=True)
        out.append(dest)
    return out
