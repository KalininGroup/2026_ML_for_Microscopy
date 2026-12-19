#!/usr/bin/env bash
# Official package (pinned) and dataset. The dataset is not copied into this repository.
set -e; cd "$(dirname "$0")"
[ -d vendor_ch ] || { git clone https://github.com/omniscale-ai/cascade-hunters vendor_ch; git -C vendor_ch checkout 8939a6f1ddae4e637b2b1c8d1a9452294f72674d; }
[ -d data ] || python -c "from huggingface_hub import snapshot_download as s; s('omniscale-ai/cascade-hunters', repo_type='dataset', local_dir='data')"
