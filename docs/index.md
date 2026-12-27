# oly-coach documentation

| page | what it covers |
|---|---|
| [Getting started](getting-started.md) | From a fresh clone to a checked session, in order: install, film, analyse one clip, check the result, analyse a session, optional passes |
| [Usage](usage.md) | Installing, the `analyze` and `batch` commands with every flag, how the lift type is chosen, the output files, file-name metadata, opening the 3D scene |
| [Web UI](web-ui.md) | `oly-coach serve`: analysing clips and going through sessions in the browser, with video, 3D figure, charts and coaching in step |
| [Filming](filming.md) | How to film a lift so the analysis works, and what is lost at oblique camera angles |
| [How it works](how-it-works.md) | The pipeline stage by stage, with the module that implements each stage |
| [Metrics and findings](metrics.md) | Every metric key and finding code, with units, thresholds and sources |
| [Training the plate detector](training-plate-detector.md) | Training the learned plate detector on your own footage. It is used by default once a model file exists |
| [Training the lift classifier](training-lift-classifier.md) | Experimental: training a pose-based lift-type classifier, and when `analyze` and `batch` use it |
| [Development](development.md) | Repo layout, tests, lint and type checks, adding a lift or a feedback rule |

The project [README](../README.md) has the short overview, the known limits and the roadmap.
