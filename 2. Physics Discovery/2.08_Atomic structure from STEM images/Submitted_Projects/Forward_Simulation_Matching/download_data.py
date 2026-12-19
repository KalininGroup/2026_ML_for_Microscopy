# Downloads the dataset (needs internet and huggingface_hub:  pip install huggingface_hub)
from huggingface_hub import snapshot_download
snapshot_download(repo_id='knc6/microscopygpt-c2db-stem', repo_type='dataset', local_dir='hf_stem')
print('now: export STEM_DATA=$PWD/hf_stem/data')
