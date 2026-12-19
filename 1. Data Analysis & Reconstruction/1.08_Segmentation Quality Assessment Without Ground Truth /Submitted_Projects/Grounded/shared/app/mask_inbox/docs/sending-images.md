# Sending images

Let your lab's software hand each new image to the tool, and get the decision back.

**Where does the software run that makes your masks?**

| It runs | Read |
|---|---|
| On the computer that runs the tool | This page from the top |
| On another computer in your network | Also [From another computer](sending-images.md#from-another-computer) |
| Somewhere else, for example on a cluster | Also [From somewhere else](sending-images.md#from-somewhere-else) |

A **case** is one image together with its masks. All calls are described in [openapi.json](openapi.json).

## Start the tool

```sh
grounded sample my-images
grounded serve cases --object lamella --port 8321
```

This opens the inbox and waits for images. It keeps them in the folder `cases`, which must be new, empty, or hold the folders `images` and `masks`. Leave it running, and open a second terminal. On a computer without a screen, add `--no-browser`.

You can also start the tool without `serve`, and click **Connect your lab** on the page. It shows what came in and what your software got. Close the tool and start it again: one click on the first page goes on with the same folder, address and key.

## Send a case

```sh
curl http://127.0.0.1:8321/cases \
  -F case=grid3 \
  -F image=@my-images/images/img_0022.tif \
  -F model_1=@my-images/masks/model_1/img_0022.tif \
  -F model_2=@my-images/masks/model_2/img_0022.tif
```

**On Windows,** write `curl.exe`, and put each command on one line, without the `\`.

The answer comes at once, with status 202. The decision [comes later](receiving-decisions.md).

```json answer
{"case": "grid3", "files": "00832dcffe75", "unchanged": false, "judging": true}
```

- `files` stands for exactly these files. Each message about the case holds it too.
- `unchanged` is `true` if the case had the same files already.
- `judging` is `false` if the tool keeps the case but does not judge now, for example as somebody paused it.

| Field | Holds |
|---|---|
| `case` | The name of the case. Without it, the image's file name is used |
| `image` | The image file |
| Any other name | A mask file. The field's name is the name of the model |

The files follow the rules in [Your folder](your-folder.md#the-files).

## After a decision: image again

Send the same name with a new image and new masks, in one call. They replace all the case had.

```sh
curl http://127.0.0.1:8321/cases \
  -F case=grid3 \
  -F image=@my-images/images/img_0096.tif \
  -F model_1=@my-images/masks/model_1/img_0096.tif
```

## After a decision: segment again

Send the name and only masks. A model with a known name is replaced, one with a new name is added.

```sh
curl http://127.0.0.1:8321/cases \
  -F case=grid3 \
  -F model_3=@my-images/masks/model_3/img_0096.tif
```

The case is judged again, and you get a new message about it. Old files move to `cases/replaced`.

**If the answer says `"unchanged": true`, do not wait for a message:** these masks were not new, so nothing is judged again.

## Ask about a case

Do this before a step that you cannot undo, as a message can be late:

```sh
curl http://127.0.0.1:8321/cases/grid3
```

The answer is the newest [message](receiving-decisions.md#the-message) about the case, with `judging` added. Its `event` is `waiting` while new files are not judged yet. For many cases, ask for [all decisions since you last asked](receiving-decisions.md#ask-instead).

| Address | Gives |
|---|---|
| `/cases/grid3/corrected` | The mask as a person corrected it, as TIFF, or status 404 |
| `/cases` | Whether the tool is at work, and how many cases wait to be judged |

## From Python

```python send.py
import json, pathlib, secrets, urllib.error, urllib.request

def send(case, files, address="http://127.0.0.1:8321/cases", key=None):
    """files: {"image": path, "model_1": path, ...}. Leave out the image to add masks to a case you sent before."""
    mark = secrets.token_hex(16)
    body = f'--{mark}\r\nContent-Disposition: form-data; name="case"\r\n\r\n{case}\r\n'.encode()
    for name, path in files.items():
        body += f'--{mark}\r\nContent-Disposition: form-data; name="{name}"; filename="file.tif"\r\n\r\n'.encode()
        body += pathlib.Path(path).read_bytes() + b"\r\n"
    body += f"--{mark}--\r\n".encode()
    headers = {"Content-Type": f"multipart/form-data; boundary={mark}"}
    if key:  # from another computer
        headers["Authorization"] = f"Bearer {key}"
    try:
        with urllib.request.urlopen(urllib.request.Request(address, body, headers), timeout=120) as answer:
            return json.load(answer)
    except urllib.error.HTTPError as e:
        raise RuntimeError(json.load(e)["error"])

if __name__ == "__main__":
    print(send("grid4", {"image": "my-images/images/img_0084.tif",
                         "model_1": "my-images/masks/model_1/img_0084.tif",
                         "model_2": "my-images/masks/model_2/img_0084.tif"}))
```

```sh
uv run send.py
```

## When something is wrong

You get an error status and one sentence, and nothing is saved.

```json error
{"error": "There is no mask. Send each mask in a field with the name of its model, for example model_1."}
```

| Status | Means |
|---|---|
| 202 | Saved. The case will be judged |
| 400 | Something in the upload is wrong. Correct it before you send again |
| 401 | The key is missing or wrong |
| 403 | The call came from a web page, or did not use `127.0.0.1` or `localhost` |
| 404 | The address is wrong, there is no such case, or no lab is connected |
| 411 | The upload does not say how long it is (`Content-Length`) |
| 413 | More than 1 GB. Save the files in the folder instead |
| 429 | This computer sent a wrong key a moment ago. Try again in a second |
| 500 | The tool could not save it, for example as the disk is full. Send it again later |
| 503 | The tool was started again, and nobody has clicked **Go on** yet. Send it again later |

- **No answer at all?** Send the same case again. Sending it twice does no harm.
- **A damaged file** is taken, and goes to a person with the reason.
- **Names** have at most 100 characters and cannot hold `/ \ : * ? " < > |`. They cannot start or end with a dot or a space, or end in `.tif`.

## Files in a folder instead

For big volumes, and for software that can only save files. Save them in `cases/images` and `cases/masks/<model>`, as in [Your folder](your-folder.md). **Save a new image before its masks,** or the new masks are judged with the old image. The tool waits until the files have stopped changing, and half a minute for missing masks.

Without the page and the web call, `grounded run cases --object lamella --watch` is enough.

## From another computer

On the page, open **Connect your lab**, choose **In our network**, and click **Let other computers send images**. You get a key, shown once, and examples with the right address.

On the other computer, try the address first. `lab-computer` is the number or name that the page shows:

```text
curl http://lab-computer:8400/cases -H "Authorization: Bearer YOUR-KEY"
```

It answers `It works`. Then send with the same key:

```text
curl http://lab-computer:8400/cases \
  -H "Authorization: Bearer YOUR-KEY" \
  -F case=grid5 \
  -F image=@image.tif \
  -F model_1=@mask.tif
```

- **No answer at all?** The tool's computer may ask whether to accept incoming connections: click Allow. Or try its name in place of its number, which can change.
- **This address only takes cases and tells decisions.** The inbox, your images and your answers stay on the first computer.
- **It stays on,** also after a restart, until you turn it off on the page.
- **New key** makes the old one stop at once. After a wrong key, a computer has to wait a second.
- **The calls are not encrypted.** Others in your network could read the images and the key. [The next section](sending-images.md#from-somewhere-else) avoids that.

Without the page, choose a password yourself. It takes the place of the key:

```sh
GROUNDED_PASSWORD="a long password" grounded serve cases --object lamella --port 8321 --listen 0.0.0.0:8400
```

On Windows:

```powershell
$env:GROUNDED_PASSWORD = "a long password"
grounded serve cases --object lamella --port 8321 --listen 0.0.0.0:8400
```

## From somewhere else

A cluster or a cloud usually cannot reach a computer in your lab. On the page, choose **Somewhere else, like a cluster** and click **Let other computers send images**. Then one of these programs lets the calls in, encrypted:

- **[Tailscale](https://tailscale.com/docs/reference/tailscale-cli/serve)** joins computers in a private network. Both sides need it. This prints the address to use:

```text
tailscale serve --bg 8400
```

- **[Caddy](https://caddyserver.com/docs/quick-starts/reverse-proxy)** is a web server with HTTPS. It needs a name that leads to this computer, and ports 80 and 443 open:

```text
caddy reverse-proxy --from masks.your-lab.example --to 127.0.0.1:8400
```

Put the address into **The address others then use** on the page, and the examples show it. If your web server runs on another computer, choose **In our network** and let it call that address.

The tool usually cannot call a cluster back, so [let your software ask](receiving-decisions.md#ask-instead) for the decisions.
