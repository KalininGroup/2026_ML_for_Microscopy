#!/usr/bin/env python3
"""Replay of MIC3 task 1.14 (sparse AFM force-curve reconstruction) from saved rows and saved aggregates. Python 3.10+, standard library only, no arguments, any working directory."""
import csv, hashlib, io, json, math, os, random, statistics, sys
from pathlib import Path

if sys.version_info < (3, 10):
    sys.exit("FAIL needs Python 3.10 or newer")

ROOT = Path(__file__).resolve().parent
TASK = "1.14"
# Every file of this package except replay.py itself: relative path -> [sha256, size]. replay.py is the trust root;
# its own digest is printed on success and is quoted in README.md and in the hand-off message.
MANIFEST = {
 "README.md": [
  "10a42fd111535dbe164c4ab047e861bac71dd586458b98fa488ab523b8feaa8a",
  6606
 ],
 "SHA256SUMS": [
  "b80baf6c2bde235f0643f1be7bba9140542105f5638fc38cebfc052434d3e1fb",
  9619
 ],
 "evidence/CHOICE.txt": [
  "4601104fee23e9f56817098fe74399c75d57f6fcd345b7fb4ae97f1a1e0a89a5",
  161
 ],
 "evidence/LOCKED_RUN.json": [
  "654905c7f0336d76fd2adf2b7b0b0c3f13fca3d12aa33f5d558625fd5c5db02e",
  374
 ],
 "evidence/datasize.json": [
  "f4f0c2403922b5d67ac50a041cbbcce5168eb55f26345d6b23a6124b5427c128",
  5761
 ],
 "evidence/final3.txt": [
  "9631ab11bc36bd1f1731aea88b9ebdd3b2408d5aeaddb44f3029952949608e6b",
  54179
 ],
 "evidence/final_rows.json": [
  "3abcbd2ef02905bbbd8f3d89e5f8358023aa141ef423ac5124289b606f96ef05",
  5958
 ],
 "evidence/ladder.json": [
  "8986aecb085b3b0444d6cc28e5f70bbe07b61f9b9305510ae2002819907afb3d",
  2942
 ],
 "evidence/ladder.txt": [
  "5e26b30dbc1432cf7c46c99f94cfef51573d1b60c8b4b69766f94acc7ee5cccd",
  2057
 ],
 "evidence/ladder_rows.csv.gz": [
  "78a5efcfda40e576ae4f85cc4d0f3f3f7df8ce5707b73f12834a8cb669ce93f2",
  1505991
 ],
 "evidence/locked.txt": [
  "eeb39a1b0a62fae9c19d42da0adbc680d72809b051758b374300284ba6b632af",
  21967
 ],
 "evidence/model_bytes.json": [
  "b3645c68a655e11e4ad5ca3c7868190b749480d76344bded82c2f8c7a6636a10",
  549
 ],
 "evidence/new_material_final.json": [
  "d84a9993ecf3d67df5a43d7773401e8836ca601dd59ca3b3ae08b9d76641bbd4",
  2927
 ],
 "evidence/ntrain_final_method_15.txt": [
  "ca4d4c9e399bb88b0f52b2b10abfee72da54c6edc7c4b487736f580c8d01f89c",
  2787
 ],
 "evidence/result_locked.json": [
  "059478e3907917a20eb5b5034fbeacf553515b5cbbf618e7e5f76050e2efa708",
  50435
 ],
 "solver/README.md": [
  "e73189c679527d5f20a982b47b451e78328e5837b1f5c529e36635a9d2976c07",
  21774
 ],
 "solver/a/a.py": [
  "05c280df4ea4069ac4d99290b93b9ef72e9b8858de8ada666935214890c5ada5",
  6276
 ],
 "solver/a/a1.py": [
  "9b57fc74ceba1216ba91d512e36f7433aa502e09f4155a0977b6438e092410df",
  121
 ],
 "solver/b/b.py": [
  "782aabd1dd54f49e060d3d710d69d0c154956b538119840b72957b1175367128",
  2622
 ],
 "solver/b/b_even.py": [
  "52d275089244cdcb54a2de04aa34b10a42cd92dd284e1a2006f5fd9b15d41930",
  116
 ],
 "solver/common/nsdata.py": [
  "515d7577b76230aca975abdd5819ac7b29081ada101931001d23e63c40a179ed",
  1988
 ],
 "solver/common/score114.py": [
  "c09cd7276bd1233ea633bc7c5728f86b217efe3f8c010e93bd2636820387073f",
  2171
 ],
 "solver/datasize/datasize.py": [
  "5221c17d47296a7e21586a4e27b78d33e572a7d7b62f1df7b5df81bfc8caf66d",
  6801
 ],
 "solver/datasize/datasize.txt": [
  "7f3deafa39b09a02a5fe209db6a0067bd07f150f257122692010f50859a3a3fb",
  2099
 ],
 "solver/datasize/model_bytes.json": [
  "b3645c68a655e11e4ad5ca3c7868190b749480d76344bded82c2f8c7a6636a10",
  549
 ],
 "solver/datasize/model_bytes.py": [
  "f4714dd4779a3a25dfa6d788bad522e515aa9c35c9e70786718bcf95bb14d443",
  3736
 ],
 "solver/final/CHOICE.txt": [
  "4601104fee23e9f56817098fe74399c75d57f6fcd345b7fb4ae97f1a1e0a89a5",
  161
 ],
 "solver/final/LOCKED_RUN.json": [
  "654905c7f0336d76fd2adf2b7b0b0c3f13fca3d12aa33f5d558625fd5c5db02e",
  374
 ],
 "solver/final/check.py": [
  "67e9f41e179bde8c03520d3fba841f563b62fb5f575dd283cb5fc3ce1f9cff2b",
  5996
 ],
 "solver/final/locked.txt": [
  "eeb39a1b0a62fae9c19d42da0adbc680d72809b051758b374300284ba6b632af",
  21967
 ],
 "solver/final/result_locked.json": [
  "059478e3907917a20eb5b5034fbeacf553515b5cbbf618e7e5f76050e2efa708",
  50435
 ],
 "solver/ladder/collect_ladder.py": [
  "3601a799b34d66c0224b63b585c796b73e7c7f0e5acc53abf51443843c20a33e",
  3204
 ],
 "solver/ladder/ladder.py": [
  "60cf56f1d69d8197458b77bb2251b067591c1ef1b94e3f3aeb472aa877ed17a5",
  3973
 ],
 "solver/ladder/ladder.txt": [
  "5e26b30dbc1432cf7c46c99f94cfef51573d1b60c8b4b69766f94acc7ee5cccd",
  2057
 ],
 "solver/measurements/analyse.py": [
  "2fc8c4c7b3ca64cacb813587691d34698ec23404de5752b3761a51eab22ca9cd",
  4738
 ],
 "solver/measurements/analyse.txt": [
  "0c4887d5ae3896ed09f8bfbc524b4810bace4d491769e6ba348a542dbb52f563",
  21516
 ],
 "solver/measurements/cost.py": [
  "5ed0f8543834fff4dbeae14306f778653f124217b35451dfcebd42432523cdf4",
  4905
 ],
 "solver/measurements/cost.txt": [
  "316e380551fce9f8e26a6c98031a1b10d2c1e29831f13d1138226b3b0722ce11",
  7201
 ],
 "solver/measurements/lib.py": [
  "efe39fd940dfd437be6ad625ce4fbef9f1e40161e3ae829e6a2b1c32ffa7a16f",
  2713
 ],
 "solver/measurements/measure.py": [
  "393b7a5638ad82f620ffe0c6370e9f9d610f712765f796cf3c34c2cd021b0fd0",
  3776
 ],
 "solver/measurements/ntrain_final_method_15.txt": [
  "ca4d4c9e399bb88b0f52b2b10abfee72da54c6edc7c4b487736f580c8d01f89c",
  2787
 ],
 "solver/measurements/run_cv.py": [
  "4ddcf3ff8c515807b14133d2f51e12f01a8b0aef0dd39e38219875ba06762fc8",
  1858
 ],
 "solver/new_material/PLAN_FINAL_METHOD.md": [
  "66e2aa5a94bb1717d5f1eef24a74cb0ee514213d181f24931710117ca232b665",
  2216
 ],
 "solver/new_material/common_topo.py": [
  "d6e846daa85c3059cf59c05c3f5f588937e10141fcbe937e3370bb0b7f7ddd5a",
  214
 ],
 "solver/new_material/final_method_test.py": [
  "306ca42cc35bff767a998f9b24fc2857260b253767f508bfd3077564b8125242",
  4256
 ],
 "solver/new_material/final_method_test.txt": [
  "2e6858abba199906382cd71d0825fec02527279e85d2ac5b61b987fb05b83bf9",
  1259
 ],
 "solver/new_material/lib.py": [
  "70393d1a1a16d7f3b0da69e63d6eaa9e1d316c75a9382ac0b6971489efaa26eb",
  2685
 ],
 "solver/new_material/stress.py": [
  "3f2ec062f4ffb58a55ac466ca233690ca39fd405104974dbddd1292c56d93dbb",
  5180
 ],
 "solver/new_material/summ.py": [
  "560de4cdf12d8b7c6ac7dff6c4eb3874759fb00dccd7d69acfb99c9715d1d73a",
  736
 ],
 "solver/new_material/summary.txt": [
  "6e61e513329fb456d457e81a7d025b0f64a35801c0f32d2a2fc94f4467e98d6b",
  21706
 ],
 "solver/offset/PLAN.md": [
  "bbb1d98656e7fa662e00f503bdc293cdc4640bb3180f1e3fa5cd269e1905c5eb",
  4258
 ],
 "solver/offset/ana_offset.py": [
  "4d6debf1741ed2468ef902a6ff75072553a365a672acb46579f40b58106c753c",
  2328
 ],
 "solver/offset/audit_bruker.py": [
  "f291a0e96e27921c84d3994dd5adbe9736d65103fbb1a2b046afe8cfb42c18c0",
  1172
 ],
 "solver/offset/audit_bruker.txt": [
  "ba2734eaf258e48a177bd916f6d27afff8b595d332885941720b80808e22f58e",
  3927
 ],
 "solver/offset/audit_sbs.py": [
  "9f1138e52566c492121c625c13698911293a902b14c35de791e3c677d40f6bd3",
  2133
 ],
 "solver/offset/audit_sbs.txt": [
  "130bded5f8f78aa90287fbed975e1142cc2993319eee8dbbb69758c84ded4803",
  2726
 ],
 "solver/offset/flib.py": [
  "0b6c572abdd19c891d2a527e21c9cff786fd335861c0e871ac1044445dd81380",
  3417
 ],
 "solver/offset/offset_15.txt": [
  "d8b9de4c337de0a44d5bf5a9e800e08606512ea96aa9b6fbb92e8db4886cf0b4",
  19640
 ],
 "solver/offset/offset_38.txt": [
  "1db0dc8c9e17266a0622dba041a82a987295a37544c0382f1322fc951f38077e",
  22524
 ],
 "solver/offset/offset_8.txt": [
  "68e7267ae49d4c01a4a0022226f293bed4d41aad519950759ca1876f9759d102",
  19767
 ],
 "solver/offset/run_offset.py": [
  "c0d4482cb4b364d913082ac7c5348aeff8663779801c0cecc94af6f2d84ef148",
  1998
 ],
 "solver/offset/run_shift.py": [
  "e2d286e24fd36a58c865a1bd0951ad1e70120d4fd2d7bc74eef5b864c93cd537",
  2154
 ],
 "solver/offset/shift_15.txt": [
  "f6d37f62c2fb56f8487487b0ad1def140822c9434286b7bd5425e92aa100b7aa",
  14192
 ],
 "solver/reproduce.py": [
  "b7cefd2d57d55131788fcf0895c2c30b9b27ead0affaa59adaa783f52175a662",
  4594
 ],
 "solver/requirements.txt": [
  "5cf0df8b1215382eadf43861472bf8f2e62ebb3a89be27be1c613a078e371820",
  303
 ],
 "solver/results/collect.py": [
  "8c4073114564b578d2dff8fc21207b67fd9ba3fd714de718e2abca6d7538ae78",
  7850
 ],
 "solver/results/datasize.json": [
  "f4f0c2403922b5d67ac50a041cbbcce5168eb55f26345d6b23a6124b5427c128",
  5761
 ],
 "solver/results/development.json": [
  "50960b37098373d8c6f9e1847bd0f6962ed661b668c6aecaad01bf9cb455fa78",
  599
 ],
 "solver/results/examples.json": [
  "ce9a3e3123cb9e3aaa0ce9543208e64b657eab4706429b95f90d2f0e7a585623",
  155659
 ],
 "solver/results/examples.py": [
  "a63f0d3a47ccc12c661010798c4792835150051a07ced5a87d5c25102a52e609",
  3337
 ],
 "solver/results/final_rows.json": [
  "3abcbd2ef02905bbbd8f3d89e5f8358023aa141ef423ac5124289b606f96ef05",
  5958
 ],
 "solver/results/ladder.json": [
  "8986aecb085b3b0444d6cc28e5f70bbe07b61f9b9305510ae2002819907afb3d",
  2942
 ],
 "solver/results/ladder_rows.csv.gz": [
  "78a5efcfda40e576ae4f85cc4d0f3f3f7df8ce5707b73f12834a8cb669ce93f2",
  1505991
 ],
 "solver/results/measurements.json": [
  "b9ecc70084523ae32dfc52e10a58a729ff2d22b5bed3c7f858353f5a4ec31915",
  5659
 ],
 "solver/results/new_material.json": [
  "257f202c3da86b148c85de26fd49e45f71a759eddb08e75b124eddff8163e7cb",
  2549
 ],
 "solver/results/new_material_final.json": [
  "d84a9993ecf3d67df5a43d7773401e8836ca601dd59ca3b3ae08b9d76641bbd4",
  2927
 ],
 "solver/results/offset.json": [
  "6ca40f359a5f8306e28b194ca5decd2ff9bcaf449f4dfce6033aeac1239494d2",
  9178
 ],
 "solver/results/second_dataset.json": [
  "0d6db0a792d16f1c988dd047fd5ae48a469498432ae4a5027c3ceaabd75f9d14",
  18652
 ],
 "solver/results/third_dataset.json": [
  "6c039ed84d8df79f2fd274b38dcc870e471b25bf78a49c15361acdc78189ab7b",
  18728
 ],
 "solver/second_dataset/code/elib.py": [
  "21ad4401368df4ef1c6bfb28cf85d063bc5229cef86384ff39aaa8ceb0294499",
  2303
 ],
 "solver/second_dataset/code/methods.py": [
  "d897d98eb0068256fbd055741faf347243867b7e41a4af328fcdbbbdca84643b",
  3059
 ],
 "solver/second_dataset/code/pfc.py": [
  "2b0c39a763769ccd7bf36839c34d7be82f62d49dbc705970341e5828888dcc5f",
  3963
 ],
 "solver/second_dataset/code/run_b.py": [
  "135eca343664e55a9d48265a4bcad74ea2d3fe56158d5f3936fb39e829d2da76",
  3251
 ],
 "solver/second_dataset/code/run_ctrl.py": [
  "72963cff37dcd1eedab84c0992446e7bbab8fce92df69f90aa19bb3239886d48",
  2747
 ],
 "solver/second_dataset/code/unpack.py": [
  "34f33c11018d81f02a2d323142b0308c73dc43a7cd9749d51ad80148565e9f23",
  1101
 ],
 "solver/second_dataset/reproduce.py": [
  "2ed65ef412c70dbd6a208ffc29957df7ebbe080e71f0bd733e9b09258547a4dd",
  4190
 ],
 "solver/test_ladder_datasize.py": [
  "64fb4f9ea99b90221a5b2265dac42c8d5a6b96b3b6a43903fd648d3f40bcf916",
  14321
 ],
 "solver/third_dataset/PLAN2.md": [
  "fecef76a65e5c63ca0c8415a99ba0e684f6f8f555a6b0f4ba5dbd2bd382c9dd2",
  5016
 ],
 "solver/third_dataset/ana3.py": [
  "cfaa27363d350a7ec0b1abfd184f3f410f2ee579b1371c9af5a4fa1ee577b932",
  2765
 ],
 "solver/third_dataset/audit3.py": [
  "afe48d4bbb2685cf20d58bb5b608158f5c9d95438728263ab5004e93538bc211",
  1649
 ],
 "solver/third_dataset/audit3.txt": [
  "ff5d61ed712a5906563a876e61dbab2a2bc64e7fecb2ca09cf90f6bcfb56d861",
  1952
 ],
 "solver/third_dataset/check_reader.py": [
  "f48b4e89d3611ec065cc3d1e7d558e2867eb930444643ebeb4b6a76b5796d116",
  1546
 ],
 "solver/third_dataset/check_reader.txt": [
  "11e5c9ae410a168b858b8297299fb1e5831148dcffcecd8a9b6bbfc0a7744f13",
  7417
 ],
 "solver/third_dataset/extra3.py": [
  "f73f6c3474122407db426539af44fea3306813ff0b23c6348795ba37f20f6b68",
  947
 ],
 "solver/third_dataset/extra3.txt": [
  "f09e49f107c645c01fc0198889ae7896b9fcff281b89b557e9df162205583ada",
  5524
 ],
 "solver/third_dataset/final3.txt": [
  "9631ab11bc36bd1f1731aea88b9ebdd3b2408d5aeaddb44f3029952949608e6b",
  54179
 ],
 "solver/third_dataset/frozen3.txt": [
  "2d14d0962c757f1b31340fed02f7b20f3be887a23fc0e45c8d927081dad20f09",
  634
 ],
 "solver/third_dataset/fvreader.py": [
  "8b846929da570b5ad461c3d1f0854797bddf5c2526e8b899840743314d813673",
  2777
 ],
 "solver/third_dataset/repeat3.py": [
  "56aa4cfb623ddb7df43dfbc893d78a28244113b44ca4f4d19b5ec6e8a637e1be",
  2191
 ],
 "solver/third_dataset/repeat3.txt": [
  "fd8748993d44afc049e2a15da0280b28c928e07c0aee6ba231f6fbe581db4009",
  722
 ],
 "solver/third_dataset/score3.py": [
  "0669e64844b00288389c459aa95b4d113aabdf50e5259e1ee88d2e9c79749d87",
  5423
 ],
 "solver/third_dataset/table3.py": [
  "15c1c8fc5ba5283e31e8a829ac97cb0b1f275a10823b1a409a790d2ca531cb9d",
  820
 ],
 "solver/third_dataset/table3.txt": [
  "29e789c5482d8104072c4f16789148fb787d8fc2adf6bc86dd40ba4d4aafe1d4",
  27741
 ]
}
# Directories that must reproduce a pinned git tree id from their bytes (git object format, SHA-1).
TREES = {"solver": "59a7f78e2a7bc7dca76743755104264b8194aa8f"}


class Fail(Exception):
    pass


def need(condition, message):
    """Explicit check. Never an assert statement, so python -O cannot remove it."""
    if not condition:
        raise Fail(message)


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def load_verified():
    """Read every file once, check the exact set, sizes and SHA-256 digests, and return the verified bytes."""
    found = {}
    for here, dirs, files in os.walk(ROOT, followlinks=False):
        for name in list(dirs):
            need(not os.path.islink(os.path.join(here, name)), "symbolic link directory: " + name)
        for name in files:
            path = Path(here) / name
            rel = path.relative_to(ROOT).as_posix()
            if rel == "replay.py":
                continue
            need(not path.is_symlink() and path.is_file(), "not a regular file: " + rel)
            found[rel] = path
    need(set(found) == set(MANIFEST), "file set differs from the manifest: missing %s, unexpected %s" % (
        sorted(set(MANIFEST) - set(found)), sorted(set(found) - set(MANIFEST))))
    data = {}
    for rel, (digest, size) in sorted(MANIFEST.items()):
        blob = found[rel].read_bytes()
        need(len(blob) == size, "size changed: " + rel)
        need(sha256(blob) == digest, "SHA-256 mismatch: " + rel)
        data[rel] = blob
    return data


def git_tree(data, prefix):
    """Git tree id of the files under prefix/ (all regular, mode 100644)."""
    def build(base):
        children = {}
        for rel in data:
            if rel.startswith(base):
                head, _, rest = rel[len(base):].partition("/")
                children.setdefault(head, bool(rest))
        entries = []
        for name, is_dir in children.items():
            if is_dir:
                entries.append((name + "/", b"40000 " + name.encode() + b"\0" + bytes.fromhex(build(base + name + "/"))))
            else:
                blob = data[base + name]
                oid = hashlib.sha1(b"blob %d\0" % len(blob) + blob).digest()
                entries.append((name, b"100644 " + name.encode() + b"\0" + oid))
        body = b"".join(e for _, e in sorted(entries, key=lambda t: t[0].encode()))
        return hashlib.sha1(b"tree %d\0" % len(body) + body).hexdigest()
    return build(prefix.rstrip("/") + "/")


def rows_of(data, rel):
    return list(csv.DictReader(io.StringIO(data[rel].decode("utf-8"))))


def jload(data, rel):
    return json.loads(data[rel].decode("utf-8"))


def close(a, b, tol, label):
    need(abs(a - b) <= tol, "%s: recomputed %r, recorded %r (tolerance %g)" % (label, a, b, tol))


def quantile(sorted_values, q):
    pos = q * (len(sorted_values) - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(sorted_values) - 1)
    return sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * (pos - lo)


def bootstrap_ci(values, reps=20000, seed=0):
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(reps))
    return quantile(means, 0.025), quantile(means, 0.975)

import gzip, re
S = "solver/"
EVIDENCE = {
    "evidence/ladder_rows.csv.gz": "results/ladder_rows.csv.gz", "evidence/ladder.json": "results/ladder.json",
    "evidence/datasize.json": "results/datasize.json", "evidence/final_rows.json": "results/final_rows.json",
    "evidence/new_material_final.json": "results/new_material_final.json", "evidence/model_bytes.json": "datasize/model_bytes.json",
    "evidence/result_locked.json": "final/result_locked.json", "evidence/locked.txt": "final/locked.txt",
    "evidence/LOCKED_RUN.json": "final/LOCKED_RUN.json", "evidence/CHOICE.txt": "final/CHOICE.txt", "evidence/ladder.txt": "ladder/ladder.txt",
    "evidence/ntrain_final_method_15.txt": "measurements/ntrain_final_method_15.txt", "evidence/final3.txt": "third_dataset/final3.txt",
}
RUNGS = ["mean curve", "mean + lines", "straight lines", "cubic spline", "learned, even points", "learned, chosen points"]


def percentile(values, q):
    return quantile(sorted(values), q / 100.0)


def run(data):
    for ev, src in EVIDENCE.items():
        need(data[ev] == data[S + src], ev + " differs from the pinned solver file")
    # 1. frozen-code digests named in the saved locked run
    locked = jload(data, "evidence/LOCKED_RUN.json")["modules"]
    need(sha256(data[S + "a/a1.py"]) == locked["a/a1"] and sha256(data[S + "b/b_even.py"]) == locked["b/b_even"], "locked module digests")
    choice = data["evidence/CHOICE.txt"].decode()
    need(sha256(data[S + "a/a.py"])[:16] in choice and sha256(data[S + "b/b.py"])[:16] in choice, "frozen a.py / b.py digests in CHOICE.txt")
    # 2. development-row ladder rebuilt from 126,000 saved per-curve rows
    text = gzip.decompress(data["evidence/ladder_rows.csv.gz"]).decode("utf-8")
    rows = list(csv.DictReader(io.StringIO(text)))
    need(len(rows) == 126000, "ladder row count")
    cell = {}
    for r in rows:
        cell.setdefault((int(r["points"]), r["rung"]), {})[int(r["curve_index"])] = (float(r["rmse"]), int(r["fold"]))
    need(len(cell) == 18 and all(len(v) == 7000 for v in cell.values()), "18 rungs x 7000 curves")
    lad = jload(data, "evidence/ladder.json")["development"]
    med = {k: statistics.median(e for e, _ in v.values()) for k, v in cell.items()}
    for (m, rung), v in med.items():
        close(v, lad[str(m)][rung], 0.0006, "ladder median %s %s" % (m, rung))
    base, chosen, even = cell[15, "straight lines"], cell[15, "learned, chosen points"], cell[15, "learned, even points"]
    need((round(med[15, "straight lines"], 2), round(med[15, "learned, chosen points"], 2)) == (5.70, 1.06), "development 15-point headline")
    wins = sum(chosen[j][0] < base[j][0] for j in base)
    folds = sum(statistics.median(chosen[j][0] for j in base if base[j][1] == k) < statistics.median(base[j][0] for j in base if base[j][1] == k) for k in range(7))
    need(folds == 7, "folds better than straight lines")
    ladder_txt = data["evidence/ladder.txt"].decode()
    need(re.search(r"15 of 150 points.*?learned, chosen points\s+1\.064\s+.*?7 of 7", ladder_txt, re.S) is not None, "ladder.txt fold count")
    p95 = percentile([e for e, _ in base.values()], 95)
    close(p95, 13.74, 0.01, "p95 of straight lines at 15 points")
    gain = med[15, "straight lines"] - med[15, "learned, chosen points"]
    learn = med[15, "straight lines"] - med[15, "learned, even points"]
    close(100 * learn / gain, lad["15"]["learning_share_pct"], 0.1, "learning share")
    # 3. the final-row headline: saved locked-run aggregates only (per-curve final rows were never saved)
    L = jload(data, "evidence/result_locked.json")
    F = jload(data, "evidence/final_rows.json")["Forward|15"]
    lock_lin, lock_ours = L["Forward|15|linear"]["rmse"][0], L["Forward|15|a/a1"]["rmse"][0]
    need((round(lock_lin, 2), round(lock_ours, 2)) == (7.21, 1.07), "final-row headline is not 7.21 -> 1.07")
    close(F["linear"]["rmse"][0], lock_lin, 1e-3, "final_rows linear"); close(F["ours"]["rmse"][0], lock_ours, 1e-3, "final_rows ours")
    fin15 = jload(data, "evidence/ladder.json")["final"]["15"]
    need((fin15["straight_lines"], fin15["final_method_chosen_points"]) == (lock_lin and round(lock_lin, 3), round(lock_ours, 3)), "ladder.json final block")
    need(jload(data, "evidence/datasize.json")["straight_lines_curve_error_final"] == round(lock_lin, 3), "datasize.json final baseline")
    lt = data["evidence/locked.txt"].decode()
    need(re.search(r"(?m)^Forward  15 linear\s+rmse\s+7\.214 ", lt) and re.search(r"(?m)^Forward  15 a/a1\s+rmse\s+1\.073 ", lt), "locked.txt lines")
    blocks = re.search(r"(?m)^\s+a/a1 - linear\s+rmse -5\.674 \[-10\.716,-4\.312\] better in 5/5", lt.split("Forward  15 b/b_qr")[1])
    need(blocks is not None, "5 of 5 blocks line at 15 points")
    need(F["even"]["rmse"][0] == round(L["Forward|15|b/b_even"]["rmse"][0], 3) or abs(F["even"]["rmse"][0] - L["Forward|15|b/b_even"]["rmse"][0]) < 1e-3, "kernel ridge even")
    # 4. data-size arithmetic rebuilt from bytes per curve
    ds = jload(data, "evidence/datasize.json"); mb = jload(data, "evidence/model_bytes.json")
    per = ds["bytes_per_curve"]
    need(per == {"raw": 302.0, "lossless": 166.0, "short": 32.0}, "bytes per curve")
    need(mb["final_method_total_bytes"] == 8 * (1 + 150 + 150 * 15) * 4 + 15 + 4 == 76851, "model bytes")
    n_map, checked = 10000, 0
    by = {}
    for r in ds["rows"]:
        by[(r["method"], r["calibration_curves"])] = r
        if r["method"].startswith(("raw", "ordinary", "straight")):
            continue
        c = r["calibration_curves"]
        need(r["total_bytes"] == c * 302 + (n_map - c) * 32 + r["model_bytes"], "total bytes %r" % (r["method"], ))
        need(r["total_bytes_calibration_lossless"] == c * 166 + (n_map - c) * 32 + r["model_bytes"], "lossless calibration total")
        checked += 1
    head = by[("final method", 7000)]
    need(head["total_bytes"] == 2286851 and head["total_bytes"] > n_map * 166, "headline model is larger than lossless")
    breakeven = (7000 * 302 - 7000 * 32 + 76851) / (166 - 32)
    need(round(breakeven) == head["break_even_curves_vs_lossless"] == 14678, "break-even curves")
    need([round(by[("final method", c)]["total_bytes"] / 1000) for c in (200, 1000, 5000, 7000)] == [451, 667, 1747, 2287], "kB table")
    nt = data["evidence/ntrain_final_method_15.txt"].decode()
    for c, v in ((200, 1.25), (1000, 1.12), (5000, 1.06)):
        need(round(float(re.search(r"m15 random n=\s*%d A1: rmse ([\d.]+)" % c, nt).group(1)), 2) == v == by[("final method", c)]["accuracy_curve_error_pct"], "calibration accuracy %d" % c)
    # 5. limitations from saved files
    nm = jload(data, "evidence/new_material_final.json")["runs"]
    zero, fifty = nm["+0 full curves"], nm["+50 full curves, draw 0"]
    need(zero["final"]["rmse"] > zero["lin"]["rmse"] and fifty["final"]["rmse"] < fifty["lin"]["rmse"], "new-material pattern")
    fails = len(re.findall(r"-> FAIL", data["evidence/final3.txt"].decode()))
    need(fails >= 1, "third-dataset failure lines")
    lines = [
        "1.14 sparse force-curve reconstruction: software subsampling of fully measured curves (15 of 150 points); no instrument recorded fewer points.",
        "Development rows 0-69 (7,000 saved per-curve rows per rung, recomputed): straight-line baseline %.2f %% -> learned with chosen points %.2f %% median curve error; learned beats lines on %d/7000 curves and in %d/7 folds; learning accounts for %.1f %% of the gain."
        % (med[15, "straight lines"], med[15, "learned, chosen points"], wins, folds, 100 * learn / gain),
        "Final rows 75-99 (scored once on 16 Dec 2026; per-curve rows were never saved, so these are saved aggregates, cross-checked across result_locked.json, final_rows.json, locked.txt, ladder.json and datasize.json): baseline %.2f %% -> %.2f %%, 5 of 5 row blocks better. Same map, neighbouring rows, not independent cases."
        % (lock_lin, lock_ours),
        "Data size (rebuilt from bytes per curve %d/%d/%d and model %d B): the 7,000-curve headline model needs %d bytes, larger than lossless %d bytes for a 10,000-curve map; it breaks even at %d curves; 1,000 calibration curves give 666,851 B at %.2f %%."
        % (302, 166, 32, mb["final_method_total_bytes"], head["total_bytes"], n_map * 166, round(breakeven), by[("final method", 1000)]["accuracy_curve_error_pct"]),
        "Limits from saved files: no new full curves -> final method %.2f %% vs straight lines %.2f %% on the new material (loses); with 50 full curves %.2f %% (wins); third-dataset planned main claim failed (final3.txt records %d FAIL lines across areas and sampling fractions); the replayed ladder uses development rows with some selection optimism (about 60 variants compared, as stated in the README)."
        % (zero["final"]["rmse"], zero["lin"]["rmse"], fifty["final"]["rmse"], fails),
        "Not shipped or recomputed: the Nanosurf SBS-PS example map (arrives with the nanosurf 2.0.7 package), model fitting, and any final-row rescoring.",
    ]
    return dict(
        scope="saved rows reproduce the development-row ladder (5.70 -> 1.06 %); locked final-row headline 7.21 -> 1.07 % and data-size totals match; pinned solver tree 59a7f78 matches; nothing was refit or rescored",
        counts=["126000 per-curve ladder rows", "18 rung x point cells of 7000 curves", "%d/7000 curves improved" % wins, "%d/7 folds" % folds,
                "%d data-size rows rebuilt" % checked, "%d solver files in git tree" % sum(1 for r in data if r.startswith("solver/")), "5/5 final row blocks (saved)"],
        lines=lines)


def main():
    try:
        data = load_verified()
        for prefix, tree in TREES.items():
            need(git_tree(data, prefix) == tree, "git tree of %s/ is not %s" % (prefix, tree))
        report = run(data)
    except (Fail, OSError, KeyError, ValueError, IndexError, ZeroDivisionError, UnicodeDecodeError) as err:
        print("FAIL %s: %s" % (TASK, err), file=sys.stderr)
        return 1
    me = sha256(Path(__file__).resolve().read_bytes())
    for line in report["lines"]:
        print(line)
    print("PASS %s: %s" % (TASK, report["scope"]))
    print("counts: " + "; ".join(report["counts"]))
    print("verified %d files, replay.py sha256 %s" % (len(MANIFEST), me))
    return 0


if __name__ == "__main__":
    sys.exit(main())
