# API reference

All modules live in `src/afmflow/`. Functions are numeric and sample-agnostic; lengths are in µm unless a name ends in `_nm`.

## AFM correlative pipeline

```{eval-rst}
.. automodule:: afmflow.config
   :members:
.. automodule:: afmflow.io
   :members:
.. automodule:: afmflow.core
   :members:
.. automodule:: afmflow.pipeline
   :members:
.. automodule:: afmflow.report
   :members:
```

## AFM → EDS bridge and brass preview

```{eval-rst}
.. automodule:: afmflow.eds_bridge
   :members:
.. automodule:: afmflow.brass_preview
   :members:
```

## Measurement planning and replay

```{eval-rst}
.. automodule:: afmflow.request_planner
   :members:
.. automodule:: afmflow.material_planner
   :members:
.. automodule:: afmflow.measurement_benchmark
   :members:
.. automodule:: afmflow.adaptive_replay
   :members:
```
