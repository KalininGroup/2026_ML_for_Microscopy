# Integration guide

Use the complete integrated_skills directory as the next developer-review candidate. Keep the frozen baseline independently. Only the three control files should change relative to the last approved portable combination. The recommended folder contains those same three files. Their source identities are also recorded in the raw official-run records.

From the unpacked root, verify the hashes with the pinned environment available. Then stage the set in a new directory.

```bash
set -e
source "$PROJECT/env.sh"
export PYTHONPATH="$PWD:$PYTHONPATH"
python -B tests/regression/verify.py
shasum -a 256 -c experiments/configurations/integrated.sha256
stage="$(mktemp -d "$PROJECT/experiments/control-v4-XXXXXX")"
cp integrated_skills/*.py "$stage/"
for name in eucentric_height center_c2_aperture tem_autofocus; do
  cmp "recommended/$name.py" "$stage/$name.py"
done
echo "$stage"
```

PROJECT refers to the prepared portable project. Do not overwrite a prior checksum manifest. The evaluator uses the same run signatures and metadata. Dependencies are unchanged. The two vision checksums are listed in experiments/configurations/provenance.json. For rollback, stage a new copy, replace only the controls using original/, and preserve both result sets. The release is simulator-only.

## Factory integration

Import diagnostics.failure_classifier.classify in the development loop only. Supply a task name and a dictionary of observed measurements. The function emits a list of JSON-safe records for ordinary finite Python inputs. It can report more than one issue, including runtime errors on credited trials. All categories are tested in diagnostics/tests. Examples from live trials are in diagnostics/examples/observed.json. A repair flag is a triage suggestion. It neither modifies files nor authorizes a model call.

Retain the initial and final residuals, raw exception and command history outside the skill. Never inject truth into a generated controller. Route low confidence to a controlled change of imaging conditions, repeated commands to planner validation, and sign or gain disagreement to a calibrated test fixture. Require identical-source checks, per-task regression and real integrated runs before release. Track camera budgets and rollback failures separately from official scores.
