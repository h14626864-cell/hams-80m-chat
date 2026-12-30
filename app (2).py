import os
import pickle
import urllib.request

import numpy as np
import streamlit as st
import sentencepiece as spm

REPO = "hamza-talal/hams-80m-sft-chat"
HERE = os.path.dirname(os.path.abspath(__file__))
ID_USER, ID_ASSIST, ID_END, ID_BOS = 3, 4, 6, 1


def _fetch(name):
    path = os.path.join(HERE, name)
    if not os.path.exists(path):
        urllib.request.urlretrieve(f"https://huggingface.co/{REPO}/resolve/main/{name}", path)
    return path


@st.cache_resource(show_spinner="بنجهز الموديل...")
def load_model():
    with open(_fetch("hams_sft_fp16.pkl"), "rb") as f:
        blob = pickle.load(f)
    cfg = blob["cfg"]
    P = {k: np.asarray(v, dtype=np.float32) for k, v in blob["params"].items() if not isinstance(v, list)}
    P["blocks"] = [{kk: np.asarray(vv, dtype=np.float32) for kk, vv in b.items()} for b in blob["params"]["blocks"]]
    sp = spm.SentencePieceProcessor(model_file=_fetch("spm64k.model"))
    return cfg, P, sp


CFG, P, SP = load_model()
D, H, HD, EPS = CFG["n_embd"], CFG["n_head"], CFG["n_embd"] // CFG["n_head"], CFG["norm_eps"]
INV = 1.0 / (CFG["rope_base"] ** (np.arange(0, HD, 2, dtype=np.float32) / HD))


def rms(x, g):
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + EPS) * g


def rope(t, T):
    ang = np.arange(T, dtype=np.float32)[:, None] * INV[None, :]
    cos, sin = np.cos(ang)[None, :, None, :], np.sin(ang)[None, :, None, :]
    x1, x2 = t[..., 0::2], t[..., 1::2]
    return np.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], -1).reshape(t.shape)


def logits_last(idx):
    T = len(idx)
    x = P["wte"][idx]
    mask = np.tril(np.ones((T, T), dtype=bool))
    for b in P["blocks"]:
        h = rms(x, b["ln1"])
        q = rope((h @ b["wq"]).reshape(T, H, HD), T).transpose(1, 0, 2)
        k = rope((h @ b["wk"]).reshape(T, H, HD), T).transpose(1, 0, 2)
        v = (h @ b["wv"]).reshape(T, H, HD).transpose(1, 0, 2)
        s = (q @ k.transpose(0, 2, 1)) / np.sqrt(HD)
        s = np.where(mask, s, -1e9)
        a = np.exp(s - s.max(-1, keepdims=True))
        a /= a.sum(-1, keepdims=True)
        x = x + (a @ v).transpose(1, 0, 2).reshape(T, D) @ b["wo"]
        h2 = rms(x, b["ln2"])
        g = h2 @ b["fc"]
        g = 0.5 * g * (1.0 + np.tanh(0.7978845608 * (g + 0.044715 * g ** 3)))
        x = x + g @ b["proj"]
    return rms(x, P["ln_f"])[-1] @ P["wte"].T


def generate(history, prompt, max_new=40, temp=0.7, top_p=0.9):
    ids = [ID_BOS]
    for u, a in list(history) + [(prompt, None)]:
        ids += [ID_USER] + SP.encode(u)
        ids += [ID_ASSIST] + (SP.encode(a) + [ID_END] if a else [])
    ids = ids[-1024:]
    rng = np.random.RandomState(0)
    out = []
    for _ in range(max_new):
        lg = logits_last(ids).astype(np.float64)
        z = lg / temp
        z -= z.max()
        p = np.exp(z)
        p /= p.sum()
        order = np.argsort(-p)
        c = np.cumsum(p[order])
        k = int(np.searchsorted(c, top_p)) + 1
        keep = order[:k]
        q = np.zeros_like(p)
        q[keep] = p[keep]
        q /= q.sum()
        nxt = int(rng.choice(len(q), p=q))
        if nxt in (ID_END, SP.eos_id()):
            break
        ids.append(nxt)
        out.append(nxt)
    return SP.decode(out).strip()


st.set_page_config(page_title="همس", page_icon="🌙")
st.title("همس")
st.caption("موديل مصري صغير 80 مليون بارامتر. الردود بتاخد ثواني لأنه شغال على CPU، ولسه صغير فممكن يخرج عن الموضوع.")

if "msgs" not in st.session_state:
    st.session_state.msgs = []

for m in st.session_state.msgs:
    with st.chat_message(m["role"]):
        st.write(m["content"])

if prompt := st.chat_input("اكتب رسالتك"):
    st.session_state.msgs.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.write(prompt)
    hist = [(a["content"], b["content"]) for a, b in zip(st.session_state.msgs[::2], st.session_state.msgs[1::2]) if a["role"] == "user"]
    with st.chat_message("assistant"):
        import time as _t
        box = st.empty()
        t0 = _t.time()
        with st.status("بيفكر... (الموديل صغير وبطيء على CPU)", expanded=False):
            reply = generate(hist[:-1], prompt) or "(مافيش رد)"
        dt = _t.time() - t0
        box.write(reply)
        st.caption(f"اتولد في {dt:.1f} ثانية")
    st.session_state.msgs.append({"role": "assistant", "content": reply})
