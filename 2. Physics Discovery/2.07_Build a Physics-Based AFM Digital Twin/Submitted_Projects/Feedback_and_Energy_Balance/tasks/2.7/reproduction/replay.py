#!/usr/bin/env python3
"""Replay of MIC3 task 2.7 (AFM digital twin, contact and tapping mode) from saved results. Python 3.10+, standard library only, no arguments, any working directory."""
import csv, hashlib, io, json, math, os, random, statistics, sys
from pathlib import Path

if sys.version_info < (3, 10):
    sys.exit("FAIL needs Python 3.10 or newer")

ROOT = Path(__file__).resolve().parent
TASK = "2.7"
# Every file of this package except replay.py itself: relative path -> [sha256, size]. replay.py is the trust root;
# its own digest is printed on success and is quoted in README.md and in the hand-off message.
MANIFEST = {
 "README.md": [
  "176bbb20cfb7fa3fbb260de72bde4165595dd5ad8a70edfae18c3b90c01e5f7e",
  6854
 ],
 "SHA256SUMS": [
  "f9ddcea88765f060b8f6646ae7ffc165901962b9b50787be1b7988dedcf22775",
  13190
 ],
 "evidence/PREDECLARED.md": [
  "e2c343b8d31bef28fdba150fbeaca8ac66bd4b34b5f55bdd6a6738edcc466796",
  1703
 ],
 "evidence/before_after_energy_fix.json": [
  "82c16fa79fd432b62d55a2eb56abc4febfb6ba8dca57bfbf932311ca5a4faa99",
  4517
 ],
 "evidence/before_checks_tapping.json": [
  "86e20e53b63dcd8e8ac59705f8990098965c2e510591324ea26d96821d4357c5",
  79381
 ],
 "evidence/before_summary_pass_fail.json": [
  "e82f8fb3f3d2e53730a0149fd67397f272cad79400996db68eb44d4873ab5209",
  377
 ],
 "evidence/checks_energy_posthoc.json": [
  "9a02cde437b0122028ddb6559ff22abdc9378888bd85224da95ad1ef011d50ad",
  2476
 ],
 "evidence/checks_tapping.json": [
  "7da5eca3a340efcb81a022eab163562429797f1ca81db19da2df0eda997d7e25",
  79410
 ],
 "evidence/independent_report.txt": [
  "98ddc7bb77c1c91db2419fc015a3ca437cba0e89d518f71fbb6e6ba6fd579045",
  923
 ],
 "evidence/independent_results.json": [
  "5cce99c77f431d4114b8f6359ea1d9dbff37c1c50019571ae6fcb1e603540403",
  2855
 ],
 "evidence/results.sha256": [
  "92a6c85b29a648bca2959a483f43e0232c610c7e44fcbcc0a7f794ac8a592b47",
  65
 ],
 "evidence/summary_pass_fail.json": [
  "2188dc152cd5b2a63841d3ef326ecb609eae4c8c3e35e065d52d6dd64faed366",
  376
 ],
 "evidence/trends_contact.json": [
  "307b26ec572182677860d8309079d631e739cbe84497e9e50e24c03b53301fe3",
  7629
 ],
 "evidence/trends_tapping.json": [
  "a284880e2bf33c579aa52ea87106925c31c122bb46c22ee26e9d28d3bb4af539",
  4827
 ],
 "solver/.gitignore": [
  "df2c38157499810a7eaff87b3de29e3fb2a9b9fda409d8000cd7238f611ec73b",
  67
 ],
 "solver/README.md": [
  "604d1177b499992a8352e2f7954ad530333118a50f680e3eac3929ce697be25d",
  19422
 ],
 "solver/afm_twin/__init__.py": [
  "caadc9e6e0807ec38492c3b3122a680e215ecb8d63db61fd64d4b424b2fff52b",
  680
 ],
 "solver/afm_twin/_native.py": [
  "dc88cb984e857da6b3d6707768438c6c8bd4c0b6ae7e7095019c1de4c6bbb6a2",
  3187
 ],
 "solver/afm_twin/_pycontact.py": [
  "e448b82e87387ef22978355cf9c701c4141b3027f1b41f2f4d5d013c9c812fc8",
  4699
 ],
 "solver/afm_twin/c/contact_kernel.c": [
  "c70fd39e6d15936e43f3ab35980daf983cfdb68ea3a23fb9538d7a31695ce1c5",
  6431
 ],
 "solver/afm_twin/c/tapping_kernel.c": [
  "5a9f6497bad883f683bef2f2b55c59b9e1cf815fdf394df42957994666e98657",
  10847
 ],
 "solver/afm_twin/contact.py": [
  "2234891cf2476758212c7461af1de77add777c07eadb6777b8c0919e59c7cf03",
  4383
 ],
 "solver/afm_twin/core.py": [
  "c4791a38f7dc178006d10ba0eeb54c5283bee0c74e1d5bc2e374b580eadf2468",
  8896
 ],
 "solver/afm_twin/tapping.py": [
  "ae74ded40f8b77b2bd4cb3423ff3a753b1ae0df4adaae1c87712da67c00dec6a",
  6805
 ],
 "solver/diagnosis/FROZEN.md": [
  "4622399f93202ca9b8ff251c1a159858caa16db4fe5d11885267f2438e63fa8c",
  1052
 ],
 "solver/diagnosis/FROZEN3.md": [
  "470df27b2b22f7fad57d7b6e41b579e1b37a29c8657dcc8ca3e515f92a781dd6",
  845
 ],
 "solver/diagnosis/PLAN.md": [
  "80cf0c01810342d8ba510c547de9c486c68fd968aba4cbb4a94d0bbb04d3d9d5",
  5680
 ],
 "solver/diagnosis/PLAN2.md": [
  "d3b43fc7b0b77c519be311039e31aaba502fae1c1076c7df196a05e299796de1",
  6447
 ],
 "solver/diagnosis/PLAN3.md": [
  "8815bad20460cfa39662aaf64ad7bfa75ab0d76f422a9da042bb216793c0dc7e",
  3365
 ],
 "solver/diagnosis/README.md": [
  "dc4a3d043089ebe0691d62e284b02e332033e84dc01276ea7124f364bc6c3da1",
  2326
 ],
 "solver/diagnosis/REPORT.md": [
  "f1802faf015f1ed687ddb1141782430e716b76346120a2525730e5efb23fcea2",
  9243
 ],
 "solver/diagnosis/REPORT2.md": [
  "fd0d5504d073ec4352c69435898080b892feb48c344731594320810c22135848",
  6501
 ],
 "solver/diagnosis/active/evaluate_active.py": [
  "f17b4ce3da6b9c9a48fe532e1abf5db0c957a2b17262dae844222423548ef781",
  5240
 ],
 "solver/diagnosis/active/gen.py": [
  "7a78c3cc5935aadf504590870ea11c95b07103c59a9da7dc3ffa68a4135495aa",
  3855
 ],
 "solver/diagnosis/results/active_eval.json": [
  "aada3a37c57590c079ed7a8a581948bd333e8435b141d4339efe4dc6183511e5",
  2414
 ],
 "solver/diagnosis/results/checks.json": [
  "9cce66460be5a79c8ca31b7b3afb6366453033b43511139f8cac7ca24d5f06b1",
  5150
 ],
 "solver/diagnosis/results/checks2_dilation.json": [
  "0bbb4661f08e472241b3107655422b88647700a2f01473daa10929d46a6985f6",
  232
 ],
 "solver/diagnosis/results/checks2_ring_freq.json": [
  "711a06b18f54a18890dbcfce93b35104614bf970e277d28c213af383287d22cf",
  666
 ],
 "solver/diagnosis/results/fig1_examples.png": [
  "e5f0707b615420118155674d79bc6864ada8b9b0501f7d5146c3aa5a68e46401",
  256623
 ],
 "solver/diagnosis/results/fig2_height_error.png": [
  "e80768aaa19b1fea4d928a576a5ab35ed4db37c217f40ae619eca5fcd3da5b83",
  29255
 ],
 "solver/diagnosis/results/posthoc.json": [
  "704d368bef1db3be186388aea3fcf96806cf3ec012b63d4540f2787c42f8aa43",
  3511
 ],
 "solver/diagnosis/results/tuned.json": [
  "4b961400bf204618ae55a79b995341c37fc02efd7ed479e78c3a92d300b0af28",
  1462
 ],
 "solver/diagnosis/results/unseen_eval.json": [
  "873b7ba19c89bf35fa95b3e31f4a67974b9d370a19fe65072d7aa3c6b17cb87b",
  34216
 ],
 "solver/diagnosis/src/afm.py": [
  "44fa3c19f20627002364d745ed64afc619eb26b78b86aa2360e53aa31291db43",
  3998
 ],
 "solver/diagnosis/src/cases.py": [
  "e9ab0c4281b5adf2cd90587d7eefad15f4b7aaadd008063af1feaca07a3e4066",
  8247
 ],
 "solver/diagnosis/src/checks.py": [
  "0a440d9b1bd730bdf99903aacd9330078ae4afc2fb2223fc00f21c7e56700c48",
  6631
 ],
 "solver/diagnosis/src/checks2.py": [
  "fc44f7bdcc8cc85c262ad607815fd57064dd110298859c39472ea9f0ded6d762",
  2126
 ],
 "solver/diagnosis/src/devlib.py": [
  "5688ce7027ee5416ac435c589b9e810c466e6de9a50d5c86fce0b2da5acef9ee",
  416
 ],
 "solver/diagnosis/src/diag.py": [
  "c84820f367391a59b4527ab0b6fd35f702579e582daaa0fe706f191c7d7046e9",
  6023
 ],
 "solver/diagnosis/src/evaluate.py": [
  "80204b166751187243c038f3858051c95dd55de7c94ea83379d0b20fb41b1d80",
  6050
 ],
 "solver/diagnosis/src/figs.py": [
  "a712d8bb36ce88b4c3600d42bddbab5331840e1895efbf6886df3e33d93f5998",
  2128
 ],
 "solver/diagnosis/src/posthoc.py": [
  "d488210ab388d3c0982fda0e36b630b749a41fd9e50e2c3d8a27ebfa4bfe5d58",
  3321
 ],
 "solver/diagnosis/src/run_table.py": [
  "1eb7e2440baa8525a0d354be06877f8931c6ded86c89f36794f6042d0c0475f3",
  2277
 ],
 "solver/diagnosis/src/run_table2.py": [
  "53e53eccdd751bbb5a4f5b1c96e96e6bbcddca38969d72a1a561c40657726e89",
  800
 ],
 "solver/diagnosis/src/tune.py": [
  "56f52ad35d51fde63b20ff82e1a5a16e69818363dcc1b187af37168e8484fb7f",
  4605
 ],
 "solver/independent_check/PREDECLARED.md": [
  "e2c343b8d31bef28fdba150fbeaca8ac66bd4b34b5f55bdd6a6738edcc466796",
  1703
 ],
 "solver/independent_check/README.md": [
  "743643a80073f98a43c480d0d191b71603cf1667e8af5561dd866c8db5df73b8",
  1512
 ],
 "solver/independent_check/output_first_run.txt": [
  "65e7c0f3228be1360d0c0e0fffeac6f4349910aebf1a4b7397377ba34d040832",
  945
 ],
 "solver/independent_check/ref_tapping.py": [
  "a0fcfade5f2e7919667d396f0d6eca259d2b422066417c0979d70b8563f14255",
  3657
 ],
 "solver/independent_check/report.txt": [
  "98ddc7bb77c1c91db2419fc015a3ca437cba0e89d518f71fbb6e6ba6fd579045",
  923
 ],
 "solver/independent_check/results.json": [
  "5cce99c77f431d4114b8f6359ea1d9dbff37c1c50019571ae6fcb1e603540403",
  2855
 ],
 "solver/independent_check/run_check.py": [
  "ceb6847bc6c7baf33a758c1c1e8fbd670cee6455ba47cccd6d62aba4a10ee0e4",
  2536
 ],
 "solver/notebooks/01_afm_twin_cause_and_effect.ipynb": [
  "fe12968410ae46777b0794a7f9006fbe6ed75849b865e7afe248d5ff633b690e",
  291811
 ],
 "solver/page/afm_twin.html": [
  "bafa76ba8b7a6037959decf89fc09b328c2e6d4153059a50c72fc77c830e6b81",
  830502
 ],
 "solver/page/agree_node.js": [
  "f61d8d610bb7c6ff80000642932fb79b5d830935b0f764ef02d610bc6809eaad",
  1082
 ],
 "solver/page/build_html.py": [
  "27ca19cea50805bd36097409742b471abaa95fa3ea4e2e6f67737c256580ce0f",
  2708
 ],
 "solver/page/page_agreement.py": [
  "e255453addc98a64306f9b9494f835de90046d9e45179ed51a22820478c8da68",
  3024
 ],
 "solver/page/physics.js": [
  "08ff1e35d0a6ec3ef11a3215c929d515e1223778353694fb5be495341a89330d",
  8591
 ],
 "solver/page/template.html": [
  "e83e3da9d94c99d40f42cded32b60e7f00f96f46e92282eb2b8688b41f033b5a",
  20558
 ],
 "solver/page/ui_smoke.js": [
  "f917fe14b261a99d223064e0d284eebf06f36b464f043f351c2c05567e20ad3e",
  1987
 ],
 "solver/reproduce.py": [
  "3ccc45c90d305ce20d62da6a1caf0435ef51e12eaf9007354417b8b47312e1ad",
  5637
 ],
 "solver/requirements.txt": [
  "eb80e5f30a20163b64e6ccaf0fe1085ec24dfa39d33e530a7d0a9043f6ca4e95",
  161
 ],
 "solver/results/before_after.json": [
  "22c7bbbda777c92bb6addc1b2b85136dae03a17f402398e99a6db468590c4297",
  4508
 ],
 "solver/results/before_after_energy_fix.json": [
  "82c16fa79fd432b62d55a2eb56abc4febfb6ba8dca57bfbf932311ca5a4faa99",
  4517
 ],
 "solver/results/before_energy_fix/before_after.json": [
  "22c7bbbda777c92bb6addc1b2b85136dae03a17f402398e99a6db468590c4297",
  4508
 ],
 "solver/results/before_energy_fix/checks_contact.json": [
  "c9ca13ead682fa88437eb14556b0b2556919f2379de6af73b5865a416f578cb9",
  567
 ],
 "solver/results/before_energy_fix/checks_energy_posthoc.json": [
  "5b05588860f7fe4b7b81a982f0366f64119c12e40c37a63b62266d8d23ffbb14",
  1335
 ],
 "solver/results/before_energy_fix/checks_tapping.json": [
  "86e20e53b63dcd8e8ac59705f8990098965c2e510591324ea26d96821d4357c5",
  79381
 ],
 "solver/results/before_energy_fix/checks_tapping_posthoc.json": [
  "ab94653a2f26cadcff28888e2d1b4a5bfe857123ba422404b8eb955119bcee86",
  271
 ],
 "solver/results/before_energy_fix/compare_literature.json": [
  "aa323d9f4e2a21a6523478960cc6f5b5137b607a28b6626a0b6fa311ee68e82b",
  516845
 ],
 "solver/results/before_energy_fix/compare_literature_a0_0.3.json": [
  "95ee75c22acf8db6a61ae628c311a837ff56aeff6e9bab42ca64c779609283ee",
  516020
 ],
 "solver/results/before_energy_fix/page_agreement.json": [
  "f9d38d91171f855c5a161e57d293fb0832590566006512c22336ac0e1264c8ea",
  3235
 ],
 "solver/results/before_energy_fix/results.json": [
  "aa515787d5144bc7ae72718ddf1755595d9abef6ebc3681af8b6807d8cf8364d",
  1178920
 ],
 "solver/results/before_energy_fix/summary_pass_fail.json": [
  "e82f8fb3f3d2e53730a0149fd67397f272cad79400996db68eb44d4873ab5209",
  377
 ],
 "solver/results/before_energy_fix/trends_contact.json": [
  "307b26ec572182677860d8309079d631e739cbe84497e9e50e24c03b53301fe3",
  7629
 ],
 "solver/results/before_energy_fix/trends_tapping.json": [
  "e12bfa5742bc93144febb54ce7e5c5444f6a2e7ef8e3c1e08a295fd656987f62",
  4821
 ],
 "solver/results/before_review_fixes/checks_contact.json": [
  "2147e48e74909fc703b410c6f47987506c13e9414446fa599adf2a5c27f5d04d",
  566
 ],
 "solver/results/before_review_fixes/checks_energy_posthoc.json": [
  "5b05588860f7fe4b7b81a982f0366f64119c12e40c37a63b62266d8d23ffbb14",
  1335
 ],
 "solver/results/before_review_fixes/checks_tapping.json": [
  "791cef1bb5d102c8a7e95ebef85eb43813cf405ef96837f163eeccd295891c48",
  79381
 ],
 "solver/results/before_review_fixes/checks_tapping_posthoc.json": [
  "ab94653a2f26cadcff28888e2d1b4a5bfe857123ba422404b8eb955119bcee86",
  271
 ],
 "solver/results/before_review_fixes/compare_literature.json": [
  "2530464b340ee5e4adf5a9576fdd95d38854fc02cc6fd691dc560ad94b69dd0a",
  30383
 ],
 "solver/results/before_review_fixes/compare_literature_a0_0.3.json": [
  "da96cb81cd5700a8d6952ad4406864814f47c85a92303d634a0a3126b29c4be6",
  30289
 ],
 "solver/results/before_review_fixes/fig1_trends.png": [
  "0d1f222b1ec401fa5058c6b54cdc900097917d8fd5afac8d6ce3a3386d28d9de",
  161218
 ],
 "solver/results/before_review_fixes/fig2_tapping_checks.png": [
  "cd30c4f708fe6fbafcab33d43e2fa8d98ffb97fbe08a70e0a5a084549b957198",
  95776
 ],
 "solver/results/before_review_fixes/fig3_both_modes.png": [
  "64bcf0b144c4b3440215ca1d129546e939a2b133427b3dc3967277d76c84d4bc",
  114581
 ],
 "solver/results/before_review_fixes/page_agreement.json": [
  "d1e5d3dbcb5e60625e7523f42b251663e646958ec8b1dc10bd4a782085440b58",
  3244
 ],
 "solver/results/before_review_fixes/results.json": [
  "6d0a58a26427db73376179a2b5dda75c6da994997c7f8e55f9346d4949403853",
  164333
 ],
 "solver/results/before_review_fixes/results.sha256": [
  "6143fc07e91dcaf8e6df584cfec71a8817d3f1c27f67e133f709bbcdb53336f5",
  65
 ],
 "solver/results/before_review_fixes/summary_pass_fail.json": [
  "e82f8fb3f3d2e53730a0149fd67397f272cad79400996db68eb44d4873ab5209",
  377
 ],
 "solver/results/before_review_fixes/trends_contact.json": [
  "b482142d82b546b7c3109e6e6422109d74a0edade3af838a59b10d0df389e63c",
  7623
 ],
 "solver/results/before_review_fixes/trends_tapping.json": [
  "a469d40ab3a0631fb5c86567964a78fbe5315bef26b3799ac535ad84e6976e21",
  4816
 ],
 "solver/results/checks_contact.json": [
  "c9ca13ead682fa88437eb14556b0b2556919f2379de6af73b5865a416f578cb9",
  567
 ],
 "solver/results/checks_energy_posthoc.json": [
  "9a02cde437b0122028ddb6559ff22abdc9378888bd85224da95ad1ef011d50ad",
  2476
 ],
 "solver/results/checks_tapping.json": [
  "7da5eca3a340efcb81a022eab163562429797f1ca81db19da2df0eda997d7e25",
  79410
 ],
 "solver/results/checks_tapping_posthoc.json": [
  "d1e969c0fe9c13ce9a159ff1136b27c326258ab4aaa60cf77cbad7d8294d5043",
  273
 ],
 "solver/results/compare_literature.json": [
  "c09f35f20dce568c88cd093e1e5a381f21de46ccdbbac1f5897ca7ded956eb66",
  516745
 ],
 "solver/results/compare_literature_a0_0.3.json": [
  "58f81ce846100b275f4f5e8adb7f770e825d316707e35c3eccbe87c9a0856416",
  516062
 ],
 "solver/results/fig1_trends.png": [
  "dc5adc1f19b5d7b0b5f6b3bdf47fbaecffec23c413f503fe3e2e706cc7d399e2",
  160565
 ],
 "solver/results/fig2_tapping_checks.png": [
  "c110d84b08a856fe207bc5532ea6750738454cc551be0cff6928901e29ec3afe",
  95614
 ],
 "solver/results/fig3_both_modes.png": [
  "921dfd88b0425d17dab9ed5a324fb53b15e681ed0c60bc97587101d06f83d17d",
  114638
 ],
 "solver/results/page_agreement.json": [
  "31b845b49783207abc887c61cff95f8cbdfab4a7696a62f1642ea275661d4ae6",
  3235
 ],
 "solver/results/results.json": [
  "a3e977e4d986dc4c845705f4edc53839648c4a68b8c976d6148141cbcca47070",
  1184862
 ],
 "solver/results/results.sha256": [
  "92a6c85b29a648bca2959a483f43e0232c610c7e44fcbcc0a7f794ac8a592b47",
  65
 ],
 "solver/results/summary_pass_fail.json": [
  "2188dc152cd5b2a63841d3ef326ecb609eae4c8c3e35e065d52d6dd64faed366",
  376
 ],
 "solver/results/trends_contact.json": [
  "307b26ec572182677860d8309079d631e739cbe84497e9e50e24c03b53301fe3",
  7629
 ],
 "solver/results/trends_tapping.json": [
  "a284880e2bf33c579aa52ea87106925c31c122bb46c22ee26e9d28d3bb4af539",
  4827
 ],
 "solver/scripts/checks_contact.py": [
  "40bb3dbda041e0c402fcaa6ce2e4e3dbf8b369746f3436712ef3d53de7e45e30",
  2481
 ],
 "solver/scripts/checks_energy_posthoc.py": [
  "d8b2bf9180c831c77065a260962acdc23974152d747a9e0b576b44199c874e63",
  2369
 ],
 "solver/scripts/checks_tapping.py": [
  "92116bb5908698661809b50824618cce5f6167ce6be12df111a7d485346d1a81",
  7974
 ],
 "solver/scripts/checks_tapping_posthoc.py": [
  "fd303778341cd413c6d6f090698412b8123781269b5059cdae72644d4f9c3468",
  1937
 ],
 "solver/scripts/compare_before_after.py": [
  "a392671923d66a96d340c5850782d5b30aef21c2a3a110cf7b7ea26b8f5bd37a",
  4609
 ],
 "solver/scripts/compare_literature.py": [
  "5979f76cba774b3eeaa29552d76bdd988dc7fe50b64acaba7c075d2c284d5312",
  4812
 ],
 "solver/scripts/figs.py": [
  "882cf4e762846ae4518c70e2f0d5e1d965d476d1684cb98a95bb7e4121e46ca8",
  5941
 ],
 "solver/scripts/make_notebook.py": [
  "d33c7879a2d20a9e3ee96f808de9799b9d6cb535355dddb9cea0b01a4b83e59a",
  9743
 ],
 "solver/scripts/trends.py": [
  "53f400b19873f05f55b95777235a942f0d06c254ac40b00a8b2aad29453ca64a",
  15371
 ],
 "solver/tests/test_documents.py": [
  "e4c81f9018ebc9b009ca5ddeab8e086fee15bfc22456d1af0b5ea221b57a2f88",
  3054
 ],
 "solver/tests/test_energy_conservation.py": [
  "24159d6541c0645fc60d9719f3985fbb1b0fb0a75115c4868ec94420fc108bc4",
  2803
 ],
 "solver/tests/test_package.py": [
  "9d60a7e5e18d7e62bc1c90e95c7820554aeaceecb43d664f21635f47649542f6",
  7260
 ],
 "solver/tests/test_review_fixes.py": [
  "192b9e7e190df1cb2de16f131cac4f993764c754335777443e3f6f01a2b9a81f",
  6232
 ]
}
# Directories that must reproduce a pinned git tree id from their bytes (git object format, SHA-1).
TREES = {"solver": "5b31fbb8e6c3a750c75cd426751496d454f58b13"}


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

import math
S = "solver/"
EVIDENCE = {
    "evidence/summary_pass_fail.json": "results/summary_pass_fail.json",
    "evidence/before_summary_pass_fail.json": "results/before_energy_fix/summary_pass_fail.json",
    "evidence/before_after_energy_fix.json": "results/before_after_energy_fix.json",
    "evidence/checks_tapping.json": "results/checks_tapping.json",
    "evidence/before_checks_tapping.json": "results/before_energy_fix/checks_tapping.json",
    "evidence/checks_energy_posthoc.json": "results/checks_energy_posthoc.json",
    "evidence/independent_results.json": "independent_check/results.json",
    "evidence/independent_report.txt": "independent_check/report.txt",
    "evidence/PREDECLARED.md": "independent_check/PREDECLARED.md",
    "evidence/trends_contact.json": "results/trends_contact.json",
    "evidence/trends_tapping.json": "results/trends_tapping.json",
    "evidence/results.sha256": "results/results.sha256",
}
EXPECTED_MISSES = ["A3", "A5", "A6", "C6", "T4"]
ENERGY_LIMIT = 1e-3   # nN nm per cycle, written before the run (diagnosis/PLAN2.md)


def run(data):
    for ev, src in EVIDENCE.items():
        need(data[ev] == data[S + src], ev + " differs from the pinned solver file")
    need(sha256(data[S + "results/results.json"]) == data["evidence/results.sha256"].decode().strip(), "results.json digest")
    # 1. the 25 written checks, before and after the tapping-kernel energy fix
    after = jload(data, "evidence/summary_pass_fail.json")
    before = jload(data, "evidence/before_summary_pass_fail.json")
    ba = jload(data, "evidence/before_after_energy_fix.json")
    need(len(after) == len(before) == len(ba["items"]) == 25 and set(after) == set(before), "25 items")
    n_after, n_before = sum(after.values()), sum(before.values())
    misses = sorted(k for k, v in after.items() if not v)
    need((n_before, n_after) == (19, 20) and misses == EXPECTED_MISSES, "20 of 25 met; misses %r" % misses)
    changed = sorted(k for k in after if after[k] != before[k])
    need(changed == ["T3"], "only T3 changes status")
    need((ba["count_before"]["pass_"], ba["count_after"]["pass_"], ba["changed_status"]) == (19, 20, ["T3"]), "recorded counts")
    need(all((it["before"] == "pass") == before[it["item"]] and (it["after"] == "pass") == after[it["item"]] for it in ba["items"]), "item table")
    # 2. headline: conservative energy balance at the default 256 steps per period, per-case saved rows
    rows_after = jload(data, "evidence/checks_tapping.json")["T3"]["conservative"]
    rows_before = jload(data, "evidence/before_checks_tapping.json")["T3"]["conservative"]
    need(len(rows_after) == len(rows_before) == 7 and [r["zc"] for r in rows_after] == [r["zc"] for r in rows_before], "paired T3 sweep")
    e_before = max(abs(r["E_dis"]) for r in rows_before)
    e_after = max(abs(r["E_dis"]) for r in rows_after)
    need(e_before > ENERGY_LIMIT >= e_after, "limit crossing")
    need((round(e_before, 8), round(e_after, 8)) == (0.01258884, 0.00001374), "headline 0.01258884 -> 0.00001374 nN nm")
    t3 = next(it for it in ba["items"] if it["item"] == "T3")
    close(t3["value_before"][0], e_before, 1e-15, "T3 before"); close(t3["value_after"][0], e_after, 1e-15, "T3 after")
    better = sum(abs(a["E_dis"]) < abs(b["E_dis"]) for a, b in zip(rows_after, rows_before))
    sin_err = max(abs(r["sin_phi_sim"] - r["sin_phi_theory"]) for r in rows_after)
    # 3. old kernel on finer time steps is the baseline the fix is compared with
    ph = jload(data, "evidence/checks_energy_posthoc.json")
    old = {r["steps_per_period"]: r["conservative_max_abs_Edis"] for r in ph["post_hoc_fine_steps_old_kernel"]}
    new = {r["steps_per_period"]: r["conservative_max_abs_Edis"] for r in ph["post_hoc_steps_fixed_kernel"]}
    close(old[256], e_before, 1e-15, "old kernel 256"); close(new[256], e_after, 1e-15, "fixed kernel 256")
    need(old[256] > ENERGY_LIMIT and old[512] > ENERGY_LIMIT and old[1024] <= ENERGY_LIMIT and new[256] < old[2048], "step sweep")
    # 4. independent DOP853 reference: limits written before the first run (PREDECLARED.md)
    ind = jload(data, "evidence/independent_results.json")
    verdict = {}
    for case in ("C1", "C2", "C3", "V1"):
        k, r = ind[case]["kernel"], ind[case]["reference"]
        amp = abs(k["A"] - r["A"]) / r["A"]
        phase_deg = abs(k["phase"] - r["phase"]) * 180 / math.pi
        force_grid = abs(k["F_peak"] - r["F_peak_grid"]) / r["F_peak_grid"]
        force_true = abs(k["F_peak"] - r["F_peak_true"]) / r["F_peak_true"]
        de = abs(k["E_dis"] - r["E_dis"])
        energy_ok = (de / abs(r["E_dis"]) <= 1e-2) if case == "V1" else (de <= 1e-4)
        verdict[case] = (amp <= 5e-4 and phase_deg <= 0.05 and force_grid <= 1e-3 and force_true <= 2e-2 and energy_ok, energy_ok)
        need(verdict[case][0] == ind[case]["within_limits"] and verdict[case][1] == ind[case]["energy_within_limit"], "recomputed verdict differs for " + case)
    need([c for c, v in verdict.items() if v[0]] == ["C1", "C2", "V1"] and not verdict["C3"][1], "3 of 4 independent cases within limits, stiff case misses energy")
    steps = ind["C3_steps"]
    e = {int(n): abs(v["E_dis"]) for n, v in steps.items()}
    need(e[256] > 1e-4 >= e[512] > e[1024] and 3.5 < e[256] / e[512] < 4.5, "stiff-case energy scales with the step")
    # 5. misses that are not numerical, from saved trend tables
    ct, tt = jload(data, "evidence/trends_contact.json"), jload(data, "evidence/trends_tapping.json")
    t4 = next(it for it in ba["items"] if it["item"] == "T4")["value_after"]
    need(t4[0] < 0.95 and t4[1] < 0.2, "T4 values")
    slope = ct["C6"]["loglog_slope_low_gain"]
    need(not (-1.3 <= slope <= -0.7), "C6 slope outside the predicted band")
    phases = [r["phase_deg"] for r in tt["A5"]["rows"]]
    need(max(phases) - min(phases) < 0.01 and not tt["A5"]["pass"] and not tt["A3"]["pass"] and not tt["A6"]["pass"], "A3/A5/A6")
    lines = [
        "2.7 AFM digital twin (contact + tapping): SIMULATION ONLY; no instrument, micrograph or measured amplitude/phase-distance data; no new run of any solver.",
        "Written checks: %d of 25 met (was %d of 25 before the 17 Dec tapping-kernel energy fix); only T3 changed status; still missed: %s." % (n_after, n_before, ", ".join(misses)),
        "Headline T3, conservative energy balance at the default 256 steps per period, 7 saved cases: max |E_dis| %.8f nN nm (old kernel, baseline) -> %.8f nN nm (fixed kernel), limit %g; lower in %d/7 cases; max sin(phase) error %.5f."
        % (e_before, e_after, ENERGY_LIMIT, better, sin_err),
        "Old-kernel baseline needs finer steps: %.5f at 256, %.5f at 512, %.5f at 1024, %.5f at 2048 steps; the fixed kernel gives %.8f already at 256." % (old[256], old[512], old[1024], old[2048], new[256]),
        "Independent scipy DOP853 check (limits written first): 3 of 4 cases within limits; stiff SiO2 case C3 misses the own energy limit 1e-4 nN nm at 256 steps (%.2e), %.2e at 512, %.2e at 1024; the limit was not moved." % (e[256], e[512], e[1024]),
        "Not numerical misses: T4 branch agreement %.4f (needs 0.95) and hysteresis %.3f (needs 0.2); C6 gain slope %.2f (predicted -1.3 to -0.7); A5 phase stays at %.2f deg because with no loss sin(phase) = A/A0 (wrong prediction); A3 and A6 plateau and adhesion trends missed."
        % (t4[0], t4[1], slope, phases[0]),
        "Not recomputed here: any simulation, the page, the notebook, the two earlier failed diagnosis studies (kept as recorded), literature comparisons and the review-fix before/after.",
    ]
    return dict(
        scope="saved results reproduce 20 of 25 checks met and the T3 energy error 0.01258884 -> 0.00001374 nN nm; independent 3/4; pinned solver tree 5b31fbb matches; nothing was simulated",
        counts=["25 check items", "%d met, %d missed" % (n_after, len(misses)), "14 saved T3 cases (7 old kernel, 7 fixed kernel)", "4 independent cases", "%d solver files in git tree" % sum(1 for r in data if r.startswith("solver/"))],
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
