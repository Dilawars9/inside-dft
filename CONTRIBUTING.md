# Contributing a lesson

See [reproducibility and continuous validation](VALIDATION.md) for a read-only replay, environment choices and MathJax checks. The [published paths](tools/published.txt) preserve the original chapter and Colab links. Append each new public path stem when publishing the pair. Keep shared implementations synchronized with every notebook that defines them.

Keep published chapter paths stable. Start a new standalone notebook under its subject in `notebooks/`. Its filename starts with the identifier in [the catalog](tools/learning.txt), followed by a hyphen. Include the complete derivation, inputs and units, source references, independent numerical checks and a worked extension. Save a static figure before each live control. Mark cells that only display a control with the `interactive` tag.

For example, after editing M03 run the following from the root in the [local environment](README.md#run-locally).

```bash
python tools/chapters.py --run --only M03
python tools/build_navigation.py
python tools/chapters.py --check
python tools/build_navigation.py --check
python tools/validate_links.py
python -m unittest discover -s tests
python tools/test_controls.py
```

To run the second half of the mathematics series together, use `python tools/chapters.py --run --only M06 M07 M08 M09 M10`.

For Q01–Q10 together use `python tools/chapters.py --run --only Q`.

For the DFT theory series use `python tools/chapters.py --run --only T`. Check the fixed-density comparisons separately from the converged calculation in T05.

For local, semilocal and hybrid chapters use `python tools/chapters.py --run --only 20 21 22 23 24 25 26 27 28 29 30 31 32 33`. Mirror the reusable formulas in each notebook and verify them against Libxc with `python -m unittest discover -s tests`.

For chapter 33 keep the input JSON and output CSV in `benchmarks/` synchronized with the notebook. The elapsed times are machine dependent. Compare energies and scores with the documented tolerances.

The first command executes the notebook and rewrites its paired Markdown and figures. The navigation builder derives availability from file pairs. Edit the catalog for topic titles, prerequisites and investigations. Edit the README outside the generated learning markers. Review rendered math, saved outputs, figures and the staged diff before publishing.
