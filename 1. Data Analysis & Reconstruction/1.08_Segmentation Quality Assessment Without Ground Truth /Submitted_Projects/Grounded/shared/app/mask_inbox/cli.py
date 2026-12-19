"""The commands. grounded --help lists them, and the words for it are in main()."""
import argparse, difflib, getpass, json, os, pathlib, re, shutil, signal, sys, threading, time, webbrowser
from . import judge as judges
from . import FORMAT, HERE, NAME, SHOWN, OBJECTS, PASSWORD, Problem, docs, kinds, say_utf8, version
from .approved import quote, to_open

ABOUT = f"""Models draw masks on microscope images. This tool accepts the good ones, sends back the bad ones and asks you about the rest.

Examples:
  {NAME} demo                               try it on sample images
  {NAME} my-images                          judge a folder, in your browser
  {NAME} run my-images --object lamella     the same without a page

The masks to use are then in my-images/results/approved."""


CHOICES = [k + ":NAME" * bool(o.get("free")) for k, o in OBJECTS.items()]  # what --object takes


class Usage(Problem):
    """The command was not complete. It ends with 2, as after a wrong option."""


class Parser(argparse.ArgumentParser):
    """Says what is wrong in one line, with the nearest thing that does exist."""
    def error(self, message):
        wrong, _, right = message.partition("(choose from ")
        if m := re.search(r"invalid choice: '(.*?)'", wrong):
            near = difflib.get_close_matches(m[1], re.findall(r"[\w-]+", right), 1)
        elif (m := re.search(r"unrecognized arguments: (--[\w-]+)", wrong)) and (has := [p.prog for p in (self, *self.others) if m[1] in p._option_string_actions]):
            self.exit(2, f"{m[1]} does not go with this command. It goes with: {', '.join(dict.fromkeys(has))}.\nAll options: {self.prog} --help\n")
        elif m:
            near = difflib.get_close_matches(m[1], [o for p in (self, *self.others) for a in p._actions for o in a.option_strings], 1)
        else:
            near = []
        self.exit(2, f"{self.prog}: {message}.{f' Did you mean {near[0]}?' if near else ''}\nAll options: {self.prog} --help\n")

    others = ()


def browse(address):
    try:
        opened = webbrowser.open(address)
    except Exception:  # whatever is wrong with the browser, the page itself is there
        opened = False
    if not opened:
        print(f"Your browser did not open. Copy this address into it: {address}", flush=True)


def open_page(app, args):
    from .server import has_screen, running, serve
    there = running() if args.port is None else None
    if there and args.do == "open" and not args.folder and not args.results and args.judge == "built-in":
        print(f"The tool is running already, at {there}")
        if not args.no_browser and has_screen():
            browse(there)
        return None
    if there:
        print(f"The tool is running already, at {there} This is a second one.", flush=True)
    try:
        server = serve(app, args.port)
    except Problem:
        app.close()
        raise
    port = server.server_address[1]
    address = f"http://127.0.0.1:{port}/{'sample/' if args.do == 'demo' else ''}"
    print(f"The inbox is open at {address}\nKeep this window open. Press Ctrl-C to stop.", flush=True)
    if far := os.environ.get("SSH_CONNECTION", "").split()[2:3]:
        print(f"To open it from your own computer, type this there first: ssh -L {port}:127.0.0.1:{port} {getpass.getuser()}@{far[0]}", flush=True)
    if app.door:
        print(f"Cases come in at {address}cases, and in the folder {app.door.folder}.", flush=True)
    if app.outbox and app.outbox.to:
        print(f"Decisions go to {app.outbox.to}.", flush=True)
    if not args.no_browser and has_screen():
        threading.Timer(.3, browse, [address]).start()
    return server


def stop_cleanly():
    for name in ("SIGTERM", "SIGHUP", "SIGBREAK"):  # the terminal was closed: stop as cleanly as with Ctrl-C
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), signal.default_int_handler)


def page(app, args):
    server = open_page(app, args)
    if not server:  # the first one shows its page
        return app.close()
    stop_cleanly()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    app.close()
    print("\nStopped. Nothing from the sample is kept." if args.do == "demo" else "\nStopped. Everything you decided is saved.")


def placeholder_note(judge):
    if judge["placeholder"]:
        print(f"PLACEHOLDER SCORES. Do not use them. When this judge is tested, add to its file: {judge['name']}.placeholder = False", flush=True)


def lasts(folder):
    """In a container: does this folder come from outside? What is written anywhere else is gone with the container."""
    try:
        mounts = [pathlib.Path(line.split()[4]) for line in pathlib.Path("/proc/self/mountinfo").read_text(encoding="utf-8", errors="replace").splitlines()]
    except OSError:
        return True
    here = pathlib.Path(folder).resolve()
    return any(m != pathlib.Path("/") and (m == here or m in here.parents) for m in mounts)


def where(args):
    """(the folder with the images, the folder with the results, what run.json says). People may give either folder."""
    from . import readers
    from .results import place
    given = pathlib.Path(args.folder).expanduser().resolve()
    inside = not args.results and (given / "run.json").is_file() and (given / "cases").is_dir()
    if not inside and args.do != "serve":  # a lab names the folder to watch, and nobody looks for another
        given = readers.root(given)
    results = given if inside else pathlib.Path(args.results or (given / "results" if args.do == "serve" else place(given))).expanduser().resolve()
    try:
        was = json.loads((results / "run.json").read_text(encoding="utf-8"))
        was = {"folder": str(was["folder"]), "object": was["object"], "called": was.get("called"), "numbers": was.get("numbers") or {}}
    except (OSError, ValueError, KeyError, TypeError):
        was = {}  # never judged, or damaged: then it is made again from the cases
    folder = given
    if inside:  # the whole folder may have moved since, or is a copy
        try:
            readers.scan(given.parent, empty=True)
            folder = given.parent
        except Problem:
            folder = pathlib.Path(was["folder"]) if was else given.parent
    return folder, results, was


def what(args, was, guess=None):
    """What is in the images, and in args.numbers what the numbers in the masks mean. Asked once for each folder."""
    object, args.numbers = args.object or was.get("object"), args.numbers and kinds.pairs(args.numbers)
    if not object and (object := guess):
        print(f"The folder is the hackathon's set, so the images are judged as {object}. If not, use --object.", file=sys.stderr)
    if not object:
        raise Usage(f"Say what is in the images with --object {', '.join(CHOICES[:-1])} or {CHOICES[-1]}. For example: {NAME} {'' if args.do == 'open' else args.do + ' '}{quote(args.folder)} --object {next(iter(OBJECTS))}{' --wait' if getattr(args, 'wait', False) else ''}")
    kinds.kind(object, args.numbers, was)  # says now if a name or a number is no good, before anything is written
    return object


def only_json():
    """From here on stdout is for one JSON object. All the rest goes to stderr, also what a judge prints in a process of its own."""
    sys.stdout.flush()
    out = os.fdopen(os.dup(1), "w", encoding="utf-8")
    os.dup2(2, 1)
    return out


def tell(out, store, status, args):
    """What a program, or a coding agent, needs to go on. One line for each image, so that it can be read when there are many."""
    with store.lock:
        store.refresh()
        said, mode, n, approved = store.said(), store.mode(), store.count(), store.approved
        went = [(c, *store.decision(c, said.get(c["id"], {}), mode)) for c in store.judged()]
        waiting = [c for c, outcome, *_ in went if outcome == "review"]
        there, held = approved.sorted_out([c["id"] for c, outcome, *_ in went if outcome == "accept"])
        x = {"status": status, "error": store.run.get("error") if status == "failed" else None, "mode": mode, "images": len(store.cases), "accept": len(there), "held_back": len(held), "review": n["review"], "reject": n["reject"],
             "unjudged": len(store.cases) - len(went), "failed": n["broken"],
             "sent_back": [{"case": c["id"], "next_step": step or None, **({"unchanged": True} if args.before.get(c["id"]) == c["files"] else {})} for c, outcome, _, _, step, _ in went if outcome == "reject"], "waiting": [c["id"] for c in waiting],
             "problems": [{"case": c["id"], "why": " ".join(filter(None, [c["why"], c.get("error"), c.get("fix")]))} for c in waiting if c["status"] == "failed" or "problem" in c] + [{"case": id, "why": why} for id, why in held.items()]
             + [{"file": name, "why": "This mask in the folder approved did not come from this tool, and nobody approved it here. Do not use it."} for name in approved.strange],
             "open": command(store, args) if waiting or held else None, "results": str(store.path), **{what.replace("-", "_"): str(args.maps[what]) if what in args.maps else None for what in ("error-maps", "pictures")}, "approved": str(approved.folder), "accepted": sorted(there)}
    rows = lambda v: json.dumps(v) if not isinstance(v, list) or not v else "[\n" + ",\n".join(f"    {json.dumps(y)}" for y in v) + "\n  ]"
    print("{\n" + ",\n".join(f"  {json.dumps(k)}: {rows(v)}" for k, v in x.items()) + "\n}", file=out, flush=True)


def sent_back(results):
    """{case: its files} for what was sent back before this command. The same files again are no new try."""
    from .results import Store
    if not (results / "run.json").is_file() or (store := Store(results)).run.get("format") != FORMAT:
        return {}
    said, mode = store.said(), store.mode()
    return {c["id"]: c["files"] for c in store.judged() if store.decision(c, said.get(c["id"], {}), mode)[0] == "reject"}


def save_maps(store, args):
    """--error-maps and --pictures. If that fails, the rest is still right, so it is only said."""
    from . import errormaps
    args.maps = {}
    for what, which, name in (("error-maps", args.error_maps, "error maps"), ("pictures", args.pictures, "pictures")):
        if which:
            try:
                args.maps[what], n = errormaps.write(store, which, what)
                print(f"{n} {name}: {args.maps[what]}")
            except (Problem, OSError) as e:
                print(f"The {name} could not be saved. {e if isinstance(e, Problem) else f'{e.strerror or e}.'}", file=sys.stderr)


def export(args):
    """grounded export FOLDER: the same as the button on the page. It also works while the page or a run is open."""
    from . import exports
    from .results import Store
    folder, results, was = where(args)
    if not (results / "run.json").is_file():
        raise Problem(f"There are no results in {results} yet. To judge this folder: {NAME} {quote(args.folder)}")
    if args.all and (args.since or args.until):
        raise Usage("--all is every image, so it does not go with --since or --until.")
    out, what = only_json() if args.json else None, args.what.replace(" ", "").split(",")
    store, since = Store(results), "all" if args.all else args.since or "last"
    cut = exports.Cut(store, what, since, args.until, args.checked)
    why = cut.nothing()
    if why:
        print(why)
        if out:
            print(json.dumps({"export": None, "why": why, "images": 0}), file=out, flush=True)
        return 0
    line = exports.make(store, what, since, args.until, args.checked, args.to)
    about = json.loads((pathlib.Path(line["path"]) / exports.ABOUT).read_text(encoding="utf-8"))
    print(f"{(pathlib.Path(line['path']) / exports.README).read_text(encoding='utf-8')}\nThe export is in {line['path']}")
    if out:
        print(json.dumps({"export": line["path"], "why": None, **about}, indent=2), file=out, flush=True)
    return 0


def command(store, args):
    file, _, name = args.judge.rpartition(":")  # with the whole path, as that of the folder is whole too: it works from anywhere
    return to_open(store) + ("" if args.judge == "built-in" else f" --judge {quote(f'{pathlib.Path(file).expanduser().resolve()}:{name}' if file else name)}")


def ends(args, store, status):
    """The exit code. 0 means that the tool did its work, also when images wait: a pipeline that wants to stop then asks for it. 3 means that it
    is done and a person is needed, also without asking when a file could not be judged. One damaged file is no tool that did not work."""
    n = store.count()
    return 1 if status == "failed" else 3 if n["broken"] or store.approved.left or args.exit_code and n["review"] else 0


def open_folder(app, args):
    """grounded FOLDER: the page, with what is new judged meanwhile."""
    from .results import Busy
    folder, results, was = where(args)
    args.before = sent_back(results) if args.wait else {}
    if not folder.is_dir() and was:
        print(f"The folder with the images, {folder}, is not there any more. These are its results.")
        app.show(results)
    elif args.object or was or args.wait or args.numbers or args.mode:  # without the object, the page would ask, and forget the numbers and the mode
        try:
            app.open(folder, what(args, was), results, args.numbers)
        except Busy:
            if args.wait:
                raise
            print("Another window is judging this folder already. This page shows the same results.")
            app.show(results)
        if args.mode and args.mode != app.store.mode():
            app.store.say([{"kind": "mode", "mode": args.mode}])
    else:
        app.look(str(folder))  # says at once if the folder is no good
        app.asks = str(folder)


def wait(app, args, out):
    """grounded FOLDER --wait, for a coding agent or a script: come back when no image needs the person any more, as an editor does for git commit."""
    store, mine, server, status, seen, left, code = app.store, app.wait, None, None, None, 0, None
    until = time.monotonic() + args.timeout if args.timeout else None
    stop_cleanly()
    try:
        while not status:
            time.sleep(.1)
            with store.lock:
                store.listen()
                now, run = (store.rev, len(store.lines)), store.run["status"]
                if now != seen:
                    if seen and now[1] != seen[1]:  # they said something, so the seconds start again, and "Not yet" was about what came before
                        mine.since, mine.stay = None, False
                    seen, left = now, store.count()["review"]
                done = run == "finished" and not left
                mine.since = (mine.since or time.monotonic()) if done else None
                if not done:
                    mine.stay = False
                if run == "failed":
                    status = "failed"
                elif done and (not server or mine.back or not mine.stay and time.monotonic() - mine.since > mine.GRACE):
                    status = "finished"
                elif mine.back:
                    status = "stopped"
                elif until and time.monotonic() > until:
                    status = "finished" if done else "timeout"
                mine.over = bool(status)  # decisions after this are refused, as nobody would hear of them
            if left and not server and not status:
                server = open_page(app, args)
                threading.Thread(target=server.serve_forever, daemon=True).start()
    except KeyboardInterrupt:
        status, code = "stopped", 130
        mine.over = True
    if app.runner.alive():
        app.runner.stop()
    store.approved.settle(look=True)
    save_maps(store, args)
    tell(out, store, status, args)
    if server:
        time.sleep(1)  # so that the page hears that it is over
        server.shutdown()
        server.server_close()
    app.close()
    return ends(args, store, status) if code is None else code


def serve_lab(app, args):
    from .server import listen
    if os.environ.get(f"{NAME.upper()}_HOST") and not all(map(lasts, filter(None, (args.folder, args.results)))):  # only a container sets this
        raise Problem(f"Not started, as everything would be lost: {args.folder} is inside the container, and goes when the container goes. Give it a folder of this computer: docker run -v \"$PWD/data:{args.folder}\" ...")
    password, second = os.environ.pop(PASSWORD, "").strip(), None  # popped, so a judge does not see it
    if args.listen:
        if not password:
            raise Problem(f"--listen needs a password. Put one in the environment variable {PASSWORD}.")
        second = app.second = listen(app, args.listen, password)
        app.by_command = True
    try:  # a Mac allows 256 open files, which a busy lab can use up
        import resource
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        resource.setrlimit(resource.RLIMIT_NOFILE, (max(soft, 4096 if hard == resource.RLIM_INFINITY else min(hard, 4096)), hard))
    except (ImportError, ValueError, OSError):  # Windows
        pass
    args.object = what(args, where(args)[2])
    app.serve(args.folder, args.object, args.mode, args.notify, numbers=args.numbers)
    placeholder_note(app.runner.judge)
    if second:
        threading.Thread(target=second.serve_forever, daemon=True).start()
        print(f"Other computers send cases to port {second.server_address[1]} of this one, at /cases, with the password.", flush=True)
    elif app.way_in:
        print(f"Other computers can send images too, to port {app.way_in['port']} of this one, with the key. It was turned on at the page, and can be turned off there.{' Not yet: ' + app.shut if app.shut else ''}", flush=True)
    return page(app, args)


def copy_sample(args):
    """Something to try the commands on, for people who have no folder ready."""
    to = pathlib.Path(args.folder).expanduser()
    try:
        shutil.copytree(HERE / "sample", to, copy_function=shutil.copyfile)
    except FileExistsError:
        if (to / "CREDITS.txt").is_file():
            print(f"The sample is in {to} already.")
            return 0
        raise Problem(f"{to} is already there. Choose a name for a new folder.")
    except (OSError, shutil.Error) as e:
        raise Problem(f"The sample could not be saved in {to}. {getattr(e, 'strerror', None) or e.args[0][0][2]}")  # shutil.Error has a list: from, to and why
    print(f"20 lamella images with masks are in {to}. Where they come from: {to / 'CREDITS.txt'}")
    return 0


def check_judge(args):
    """Calls a judge on something small and checks what it returns. A crash is shown in full, which a run does not do."""
    import numpy as np
    from . import readers
    from .judging import check, load_judge
    judge, about = load_judge(args.judge_file)
    if args.object == "lamella":
        case, classes = readers.scan(HERE / "sample")["cases"][0], OBJECTS["lamella"]["classes"]
        image, spacing = readers.image(case["image"])
        masks = [readers.mask(path, source, image.shape, classes) for source, path in case["masks"]]
    else:  # a small made-up volume: a grey ball in noise, and three masks of it that are not the same size
        far, spacing = np.sqrt(sum(np.square(a - n / 2) for a, n in zip(np.ogrid[:24, :64, :64], (24, 64, 64)))), None
        image = (np.random.default_rng(0).normal(90, 10, far.shape) + 60 * (far < 10)).astype(np.uint8)
        masks = [(far < r).astype(np.uint8) for r in (9, 10, 11)]
    for some in (masks, masks[:1]):
        began = time.monotonic()
        said = judge(image.copy(), [m.copy() for m in some], args.object, spacing)
        try:
            check(said, some)
        except Exception as e:
            raise Problem(f"With {len(some)} mask{'s' * (len(some) > 1)}: {'the judge returned nothing' if said is None else e}.")
        print(f"With {len(some)} mask{'s' * (len(some) > 1)}: ok ({time.monotonic() - began:.1f} s). Balanced mode: {said['verdict']['balanced']}. {said['why']}")
    print(f"{about['name']} fits. " + ("Its scores count as placeholders, until its file says: " + f"{about['name']}.placeholder = False" if about["placeholder"] else "Its scores count as real."))
    return 0


def run(args):
    from . import readers
    from .results import Runner, Store
    folder, results, was = where(args)
    found = readers.scan(folder, empty=args.watch)  # before anything is written
    args.object, out = what(args, was, found["guess"]), only_json() if args.json else None
    args.before = sent_back(results) if out else {}
    store = Store(results, create=True)
    if args.mode and args.mode != store.mode():
        store.say([{"kind": "mode", "mode": args.mode}])

    told_ = set()

    def notes():  # also those about images that came later, with --watch
        for note in store.run["notes"]:
            if note not in told_:
                told_.add(note)
                print(note)

    def line(c):
        notes()
        where = "could not be judged" if c["status"] == "failed" else {"accept": "accept", "review": "needs a person", "reject": "send back"}[store.decision(c, store.said(c["id"]).get(c["id"], {}), store.mode())[0]]
        print(f"[{runner.done()}/{len(store.cases)}] {c['id']}: {where}. {'' if where == 'accept' or 'problem' not in c and any(m.get('blind') for m in c['masks']) else ' '.join(filter(None, [c['why'], c.get('error')])) + ' '}({c['seconds']} s)", flush=True)

    print("Reading the files.", flush=True)
    runner = Runner(store, folder, args.object, args.judge, args.workers, args.watch, line, numbers=args.numbers)
    placeholder_note(runner.judge)
    notes()
    before = runner.done()
    if before:
        print(f"{before} of {len(store.cases)} images were judged before.")
    stop_cleanly()  # a workflow program or a cluster stops a step with SIGTERM
    runner.start()
    try:
        told = None
        while runner.alive():  # not thread.join: in Python 3.12 a Ctrl-C during it makes the thread look finished
            time.sleep(.1)
            if store.run["status"] == "running" and time.time() - store.moved > 60 and told != store.moved:
                told = store.moved
                print(f"No news for a minute. Still on {', '.join(c['id'] for c in list(store.cases.values()) if c['status'] == 'running') or 'the last case'}.", flush=True)
    except KeyboardInterrupt:
        runner.stop()
    store.approved.settle(look=True)
    n, status = store.count(), store.run["status"]
    broken = f" ({n['broken']} of them could not be read or judged in full)" if n["broken"] else ""
    left = store.approved.left
    print(f"{n['accept'] - len(left)} accepted, {n['review']} need{'s' * (n['review'] == 1)} a person{broken}, {n['reject']} sent back.{f' {len(left)} more held back.' if left else ''}")
    for id, why in list(left.items())[:10]:
        print(f"{id} is held back: it was accepted, but its mask is not in the folder of approved masks. {why}")
    if n["accept"] and store.run.get("other_models"):
        print("The limits for accepting were set on other models' masks. Look through some of the accepted images first.")
    print(f"Approved masks: {store.approved.folder}")
    if store.approved.trouble:
        print(store.approved.trouble)
    print(f"Scores and decisions: {store.path}")
    if n["review"]:
        print(f"To check {'this image' if n['review'] == 1 else 'these ' + str(n['review']) + ' images'}: {command(store, args)}")
    save_maps(store, args)
    if args.ranking:
        from . import exports
        for name, data in (("ranking.csv", exports.ordered(exports.Cut(store, ["ranking"], "all"))), ("picks.csv", store.csv(rows := exports.picks(store)).encode())):
            exports.swap_in(store.path / name, data)
        print(f"Ranking, the best mask first for each image: {store.path / 'ranking.csv'}\nOne row for each image, with the mask that comes first: {store.path / 'picks.csv'}")
        bad = [(id, why, names) for id, _, names, why in rows[1:] if why]
        for id, why, names in bad:
            print(f"Problem with {id}: {why} {'Its other masks are ranked.' if names else 'It is not in the ranking.'}")
        print(f"{len(rows) - 1 - len(bad)} of {len(rows) - 1} images without a problem.")
    if out:
        tell(out, store, {"failed": "failed", "paused": "stopped"}.get(status, "finished"), args)
    if status == "failed":
        print(f"The run stopped. {store.run['error']}", file=sys.stderr)
        return 1
    if status == "paused":
        print("Stopped. Run the same command to continue.")
        return 130
    return ends(args, store, status)


def with_env(ap, sub):
    """The command line, with each option that is not there taken from the environment: --no-browser is GROUNDED_NO_BROWSER. The command
    line wins. Put in as if typed, so a wrong value is refused in the same words. Without a command it is "open"."""
    argv, at, skip = sys.argv[1:], None, False
    for i, a in enumerate(argv):  # the first word that is no option, and not the value of one
        option = next((x for x in ap._actions if a in x.option_strings), None)
        if not skip and not a.startswith("-"):
            at = i
            break
        if not skip and not option and "=" not in a:
            break  # it does not exist, so nobody knows whether the next word belongs to it. Argparse says so
        skip = not skip and option is not None and option.nargs != 0
    if at is None or argv[at] not in sub.choices:
        if at is not None and not os.path.exists(os.path.expanduser(argv[at])) and not re.search(r"[\\/]", argv[at]):
            near = difflib.get_close_matches(argv[at], [k for k in sub.choices if k != "open"], 1)
            ap.exit(2, f"{NAME}: There is no command and no folder called {argv[at]}.{f' Did you mean {NAME} {near[0]}?' if near else ''}\nAll commands: {NAME} --help\n")
        if not {"-h", "--help", "--version"} & set(argv):
            argv, at = ["open", *argv], 0
    more = []
    for action in (ap if at is None else sub.choices[argv[at]])._actions:
        option = action.option_strings[-1] if action.option_strings else "--help"
        value = os.environ.get(f"{NAME}_{option[2:]}".upper().replace("-", "_"), "").strip()
        if option not in ("--help", "--version") and value and not any(a.split("=")[0] == option for a in argv):
            more += [f"{option}={value}"] if action.nargs != 0 else [option] if value.lower() in ("1", "true", "yes") else []
    os.environ.pop(f"{NAME.upper()}_NOTIFY", None)  # it can hold a secret, and a judge sees the environment
    return argv + more if at is None else [*argv[:at + 1], *more, *argv[at + 1:]]


def show_docs(args):
    pages = {f.stem: f for f in sorted((HERE / "docs").glob("*.md"))}
    if args.page and args.page not in pages:
        raise Problem(f"There is no page called {args.page}. Choose one of {', '.join(pages)}.")
    print(judges.page(pages[args.page].read_text(encoding="utf-8")) if args.page else docs(f"{HERE / 'docs'}{os.sep}"))
    return 0


def skill():
    """SKILL.md, as https://agentskills.io wants it. Its jobs are the prompts of the page coding-agent.md, so there is one text to keep up to date."""
    text = (HERE / "docs/coding-agent.md").read_text(encoding="utf-8")
    jobs = re.findall(r"^## ([^\n]+)\n\n([^\n]+)\n\n(?:[^\n`][^\n]*\n\n)*```prompt\n(.*?)```$", text, re.M | re.S)
    return f"""---
name: {NAME}
description: Segments microscope images and checks the masks with {SHOWN}, the tool that says which masks cannot be trusted, without the right answer. Only the images that need a person go to the person. Use it when somebody wants masks of lamellae, vesicles or placenta tissue, wants to check, rank or review masks, to arrange images and masks in the folders, file names, file types and class numbers that {NAME} needs, to connect a segmentation pipeline to it, or to run it on a lab computer.
compatibility: Needs a terminal and uv. Reads the docs of {SHOWN} from the installed tool.
---

# {SHOWN}

The first job is the usual one: make masks, check them, and go round until nothing is open. Do another one if it fits better what the person wants. If none fits, ask. In each job, "I", "me" and "my" are the person you work for.

**In every job: you never answer the review questions of {SHOWN}, and you never decide about an image. Only the person does.**

{chr(10).join(f"- **{name}.** {when}" for name, when, _ in jobs)}

{(chr(10) * 2).join(f"## {name}{chr(10) * 2}{job.strip()}" for name, _, job in jobs)}
"""


def write_skill(args):
    to = pathlib.Path(args.folder).expanduser() / NAME / "SKILL.md"
    try:
        to.parent.mkdir(parents=True, exist_ok=True)
        to.write_text(skill(), encoding="utf-8")
    except OSError as e:
        raise Problem(f"The skill could not be saved as {to}. {e.strerror or e}.")
    print(f"The skill is in {to}. Start your agent again, and ask it to set up {SHOWN}.")
    return 0


def one_object(text):
    kind, _, name = text.partition(":")
    if kind not in OBJECTS or name and not OBJECTS[kind].get("free"):
        raise argparse.ArgumentTypeError(f"invalid choice: {text!r} (choose from {', '.join(CHOICES)})")
    return text


def duration(text):
    m = re.fullmatch(r"(\d+(?:\.\d+)?)([smhd]?)", text)
    if not m:
        raise argparse.ArgumentTypeError(f"write it like 90s, 30m or 2h, not {text!r}")
    if not float(m[1]):
        raise argparse.ArgumentTypeError("0 would be no time at all. Leave it out to wait as long as it takes")
    return float(m[1]) * {"s": 1, "m": 60, "h": 3600, "d": 86400}[m[2] or "s"]


def main():
    say_utf8()
    # Options that several commands share. SUPPRESS: one given before the command must not be reset by the command's own parser
    def shared(*some):
        p = argparse.ArgumentParser(add_help=False)
        for name, more in some:
            p.add_argument(name, **{"default": argparse.SUPPRESS, **more})
        return p
    images = (("--object", {"type": one_object, "metavar": f"{{{','.join(CHOICES)}}}", "help": "what is in the images. Needed once for each folder"}),
              ("--numbers", {"metavar": "N=NAME,...", "help": "what other class numbers mean: 10=lamella,20=platinum"}))
    work = shared(*images,
                  ("--mode", {"choices": ["cautious", "balanced", "lenient"], "help": "how often it asks you (default: balanced)"}),
                  ("--results", {"metavar": "FOLDER", "help": "where results go (default: results, inside your folder)"}))
    waits = shared(("--wait", {"action": "store_true", "help": "for scripts and agents: end when no image needs a person, and print JSON"}),
                   ("--timeout", {"type": duration, "metavar": "TIME", "help": "with --wait: wait at most this long, such as 30m or 2h"}))
    maps = shared(("--error-maps", {"choices": ["best", "all"], "help": "also save error maps, of the best mask of each image or of all"}),
                  ("--pictures", {"choices": ["best", "all"], "help": "also save pictures of the masks in colour, beside their error maps"}))
    code = shared(("--exit-code", {"action": "store_true", "help": "end with 3 if images need a person"}))
    web = shared(("--no-browser", {"action": "store_true", "help": "do not open the browser"}), ("--port", {"type": int, "help": "port of the page"}))
    last = shared(("--workers", {"type": int, "metavar": "N", "help": "images judged at the same time (default: up to 4)"}),
                  ("--judge", {"metavar": "FILE.py:FUNCTION", "help": f"use a judge of your own, or another of ours: {', '.join(judges.names())} (default: {judges.DEFAULT})"}))
    ap = Parser(prog=NAME, description=ABOUT, formatter_class=argparse.RawDescriptionHelpFormatter, usage=f"{NAME} [FOLDER] [options]\n       {NAME} COMMAND ...", parents=[work, web, waits, maps, code, last])
    ap.add_argument("--version", action="version", version=f"{NAME} {version()}")
    sub = ap.add_subparsers(dest="do", title="commands", metavar="COMMAND", parser_class=Parser)
    one = lambda name, help, *parents: sub.add_parser(name, help=help, description=f"{help[0].upper()}{help[1:].rstrip('?')}{'?' if help.endswith('?') else '.'}", parents=parents)
    sub.add_parser("open", prog=NAME, parents=[work, web, waits, maps, code, last]).add_argument("folder", nargs="?")  # what it does without a command. Not listed
    one("demo", "try it on sample images", web)
    r = one("run", "judge a folder without a page", work, maps, code, last)
    r.add_argument("folder", help="the folder with your images and masks")
    r.add_argument("--json", action="store_true", help="print one JSON object on stdout, and all else on stderr")
    r.add_argument("--ranking", action="store_true", help="also save ranking.csv: the files of the masks, the best one first for each image")
    r.add_argument("--watch", action="store_true", help="keep going, and judge new images as they come")
    one("view", "open results, and judge nothing", web, last).add_argument("folder", help="the folder with your images, or the one with the results")
    e = one("export", "copy what was decided to a folder that never changes", shared(("--results", {"metavar": "FOLDER", "help": "where the results are, if not in your folder"})))
    e.add_argument("folder", help="the folder with your images, or the one with the results")
    e.add_argument("--since", metavar="last|DAY", help="last (default): what is new or changed since the last export with the same things in it. Or a day, like 2026-12-16")
    e.add_argument("--until", metavar="DAY", help="up to the end of this day")
    e.add_argument("--all", action="store_true", help="every image with a decision")
    e.add_argument("--checked", action="store_true", help="of the accepted masks, only those that a person accepted")
    e.add_argument("--what", metavar="PART,...", default="masks,decisions", help="masks,decisions (default), ranking, error-maps, pictures, images")
    e.add_argument("--to", metavar="FOLDER", help="a new folder for it (default: results/exports, inside your folder)")
    e.add_argument("--json", action="store_true", help="print one JSON object on stdout, and all else on stderr")
    one("sample", "copy the sample images to a new folder").add_argument("folder")
    one("docs", "list the docs, or print one page").add_argument("page", nargs="?")
    s = one("serve", "for a lab: take images by web call or in a folder", work, web, last)
    s.add_argument("folder")
    s.add_argument("--notify", metavar="URL", help="send each decision to this address")
    s.add_argument("--listen", metavar="HOST:PORT", help=f"let other computers send images to this address. Needs {PASSWORD}")
    c = one("check-judge", "check a judge of your own")
    c.add_argument("judge_file", metavar="FILE.py:FUNCTION")
    c.add_argument("--object", default="lamella", choices=list(OBJECTS), help="lamella (default): a sample image. Else: a small made-up volume")
    f = one("check-folder", "check the files and the class numbers, and judge nothing")
    f.add_argument("folder")
    [f.add_argument(name, **more) for name, more in images]
    f.add_argument("--picture", metavar="FILE.png", help="save some images with their classes in colour")
    one("skill", "save the skill for coding agents in a folder").add_argument("folder")
    ap.others = list(sub.choices.values())
    ap._action_groups.append(ap._action_groups.pop(1))  # in the help the commands come first, and then the options
    args = argparse.Namespace(**{"judge": "built-in", "workers": None, "port": None, "no_browser": False, "results": None, "object": None, "numbers": None, "mode": None, "wait": False, "timeout": None, "exit_code": False, "error_maps": None, "pictures": None, **vars(ap.parse_args(with_env(ap, sub)))})
    try:
        if args.workers is not None and args.workers < 1:
            raise Problem("--workers must be 1 or more.")
        if args.do == "run":
            return run(args)
        if args.do == "export":
            return export(args)
        if args.do == "sample":
            return copy_sample(args)
        if args.do == "check-folder":
            from .look import check
            return 0 if check(where(args)[0], what(args, where(args)[2]), args.picture, args.numbers) else 1
        if args.do == "skill":
            return write_skill(args)
        if args.do == "docs":
            return show_docs(args)
        if args.do == "check-judge":
            return check_judge(args)
        if args.do == "open" and not args.folder and (args.wait or args.object or args.mode or args.numbers):
            raise Usage(f"Say which folder: {NAME} my-images")
        if (args.timeout or args.exit_code or args.error_maps or args.pictures) and not args.wait:
            given = "".join([" --exit-code"] * args.exit_code + [f" --{k.replace('_', '-')} {vars(args)[k]}" for k in ("error_maps", "pictures") if vars(args)[k]])
            hint = f" On the page, the last two are under Export. Without a page: {NAME} run {quote(args.folder or 'my-images')}{given}" if given else ""
            raise Usage(f"--timeout, --exit-code, --error-maps and --pictures need --wait here.{hint}")
        from .server import App, Wait
        from .judging import load_judge
        out = only_json() if args.wait else None
        load_judge(args.judge)  # says at once if it is no good
        app = App(args.judge, args.workers, args.results)
        if args.do == "serve":
            return serve_lab(app, args)
        if args.do == "view":
            folder, results, was = where(args)
            if folder.is_dir() and not (results / "run.json").is_file():
                raise Problem(f"There are no results in {results} yet. To judge this folder: {NAME} {quote(args.folder)}")
            app.show(results)
        if args.do == "demo":
            app.try_sample()
        if args.do == "open" and args.folder:
            open_folder(app, args)
        if args.wait:
            app.wait = Wait()
            return wait(app, args, out)
        return page(app, args)
    except Problem as e:
        print(e, *["Add --results and a folder you may write in."] if args.do in ("run", "serve", "open") and "another place" in str(e) else [], file=sys.stderr)
        return 2 if isinstance(e, Usage) else 1
    except KeyboardInterrupt:  # before there was anything to stop
        return 130
