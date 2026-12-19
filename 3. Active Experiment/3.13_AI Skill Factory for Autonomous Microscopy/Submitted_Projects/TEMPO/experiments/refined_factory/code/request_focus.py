from pathlib import Path
from claude_model import complete
import json
def generate(folder,feedback=''):
    folder.mkdir(exist_ok=False)
    prompt=Path('focus_prompt.txt').read_text()+feedback
    (folder/'prompt.txt').write_text(prompt)
    data=complete(prompt,3500)
    code=data.pop('answer')
    data.pop('sent_prompt')
    (folder/'usage.json').write_text(json.dumps(data,indent=2))
    (folder/'proposal.txt').write_text(code)
    return code
if __name__=='__main__':generate(Path('experiments/adaptive-01/attempt-1'))
