<a id="cite"></a>

# Cite and license

## Cite TimeGym

Cite the version you used, and record it in your report with the source
commit if you ran TimeGym from a clone. The DOI
[10.5281/zenodo.24139652](https://doi.org/10.5281/zenodo.24139652) is Zenodo's
DOI for every version of TimeGym: it always resolves to the latest release, and
the Zenodo page lists each version with its own DOI, for a citation that
names one version exactly. GitHub's "Cite this repository" button gives the
same citation, read from
[`CITATION.cff`](https://github.com/diogoseca/timegym/blob/main/CITATION.cff).

<!-- BEGIN GENERATED CITATION -->

```bibtex
@software{seca2026timegym,
  author = {Seca, Diogo},
  title = {{TimeGym: verification and diagnosis for forecasting pipelines}},
  year = {2026},
  version = {1.27.3},
  doi = {10.5281/zenodo.24139652},
  url = {https://github.com/diogoseca/timegym},
}
```

Seca, D. (2026). *TimeGym: verification and diagnosis for forecasting pipelines*
(Version 1.27.3) [Computer software]. https://doi.org/10.5281/zenodo.24139652

The paper (arXiv version 2, 2026):

```bibtex
@article{seca2026timegympaper,
  author = {Seca, Diogo},
  title = {{TimeGym: What Can Your Forecaster Learn, and What Is Broken?}},
  year = {2026},
  doi = {10.48550/arXiv.2105.01404},
  url = {https://arxiv.org/abs/2105.01404v2},
}
```

<!-- END GENERATED CITATION -->

## The manuscript

The manuscript describes how TimeGym scores a forecaster and the studies
behind it. Its PDF is attached to each
[GitHub release](https://github.com/diogoseca/timegym/releases), and the
[latest one](https://github.com/diogoseca/timegym/releases/latest/download/timegym.pdf)
always has the same address. Version 2 of
[arXiv:2105.01404](https://arxiv.org/abs/2105.01404v2), the paper cited above,
is this manuscript as it stood at TimeGym 1.16.1. It is not yet published in a
journal; its source and figures are in the
[`paper/`](https://github.com/diogoseca/timegym/tree/main/paper) folder.

[Version 1](https://arxiv.org/abs/2105.01404v1) of the same arXiv entry, from
2021, describes the first prototype. The package has changed a lot since then:
the home page's
[If you know the 2021 TimeGym](../../README.md#if-you-know-the-2021-timegym)
maps the old names to the new.

## License

TimeGym is released under the
[MIT license](https://github.com/diogoseca/timegym/blob/main/LICENSE).

The datasets in the examples are not part of that license: each keeps its own,
and [Example data](../../examples/data/README.md) gives the source, license,
credit line and changes for every one. Most allow sharing with credit. Nine of
the 21 also ask that an adapted version be shared under the same license:

- under the GPL: airline passengers, bank calls, site views, the Southern
  Oscillation index, souvenir sales, sunspots and US births;
- under CC BY-SA 3.0 AU: city temperatures and rain.

Keep the credit lines when you pass the files on. The airline passenger
series used in the manuscript's studies has its own
[provenance note](../../experiments/data/README.md).
