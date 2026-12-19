"""Put all 3,155 train examples into one vector space for retrieval (train split only).

vector = [ sqrt(W_COMP) * composition_unit_vector  ;  sqrt(W_IMG) * image_embedding_unit_vector ]
so cosine(query, item) = W_COMP * cos(composition) + W_IMG * cos(image).
 - composition: element fractions over Z=1..103 from the formula in the question (known at test time)
 - image: DINOv2-small CLS embedding of the STEM image
Composition carries most weight (formula-based retrieval was the main gain in the few-shot runs);
the image term ranks polymorphs that share a formula.
Saves index.npz with train vectors, test query vectors and train ids.
"""
import re, numpy as np, torch
from datasets import load_dataset
from transformers import AutoImageProcessor, AutoModel
SYMBOLS = ("H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr "
           "Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb "
           "Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr").split()
Z = {s: i for i, s in enumerate(SYMBOLS)}

W_COMP, W_IMG = 0.7, 0.3
ds = load_dataset("knc6/microscopygpt-c2db-stem")
dev = "cuda" if torch.cuda.is_available() else "cpu"
proc = AutoImageProcessor.from_pretrained("facebook/dinov2-small")
enc = AutoModel.from_pretrained("facebook/dinov2-small").to(dev).eval()

def formula(q):
    return re.search(r"formula is (\S+?)\. Generate", q).group(1)

def comp_vec(f):
    v = np.zeros(103)
    for el, n in re.findall(r"([A-Z][a-z]?)(\d*)", f):
        v[Z[el]] += int(n) if n else 1
    return v / np.linalg.norm(v)

@torch.no_grad()
def img_vecs(split):
    out = []
    for i in range(0, len(split), 64):
        imgs = [im.convert("RGB") for im in split[i:i + 64]["image"]]
        x = proc(images=imgs, return_tensors="pt").to(dev)
        e = enc(**x).last_hidden_state[:, 0].float().cpu().numpy()
        out.append(e / np.linalg.norm(e, axis=1, keepdims=True))
    return np.concatenate(out)

def vectors(split):
    c = np.stack([comp_vec(formula(q)) for q in split["question"]])
    im = img_vecs(split)
    return np.concatenate([np.sqrt(W_COMP) * c, np.sqrt(W_IMG) * im], axis=1).astype(np.float32)

tr_v, te_v = vectors(ds["train"]), vectors(ds["test"])
np.savez("index.npz", train=tr_v, test=te_v, train_ids=np.array(ds["train"]["id"]),
         test_ids=np.array(ds["test"]["id"]), w=np.array([W_COMP, W_IMG]))
print("index", tr_v.shape, te_v.shape)
