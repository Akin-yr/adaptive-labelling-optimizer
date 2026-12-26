"""Run B: LF rules vs independent MiniLM zero-shot; thresholds on valid, one pass on test."""
import csv, hashlib, json, logging, os, sys, time
from pathlib import Path
import numpy as np
import torch
from safetensors.torch import load_file
from tokenizers import Tokenizer
from transformers import BertConfig, BertModel
from sklearn.metrics import f1_score
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.common import *
from src.strategies import MajorityVoteStrategy, TemperatureCalibrator
from src.triage import Votes, Diagnostic, TriageRouter, LabelSpec, min_n_for_certificate
logging.disable(logging.INFO)

# Written once, before the first Run B execution; not tuned on any split.
# Two phrasings per class: [0] is used for prediction, [1] only by the DefinitionSwap diagnostic.
D = {
 "semeval": [("one thing causes another","an event or effect produced by a cause"),("a part of a larger whole","a component that belongs to an object"),("something stored inside a container","an object held within a receptacle"),("something moving into a destination","an entity put or sent to a place"),("something coming from an origin","an entity taken away from its source"),("an agent using an instrument","a tool used by a person"),("a member of a group","one item belonging to a collection"),("a message about a topic","a text or speech discussing a subject"),("a producer making a product","something manufactured or created by someone")],
 "trec": [("a question asking for a description, definition or reason","what does it mean, why or how"),("a question asking for a thing, animal, product or other entity","what object, food, language or work"),("a question asking about a person or group of people","who is it, which organization"),("a question asking what an abbreviation or acronym means","what do these initials stand for"),("a question asking for a location or place","where is it, which city or country"),("a question asking for a number, date or quantity","how many, how much or when")],
 "agnews": [("world news about international politics and conflicts","government, diplomacy, war and foreign affairs"),("sports news about games, teams and athletes","matches, championships and players"),("business news about companies, markets and the economy","finance, stocks, trade and earnings"),("science and technology news","computers, software, internet, space and research")],
 "youtube": [("a normal comment about the video or music","a viewer reacting to the song"),("a spam comment advertising a link, channel or product","a message asking people to subscribe, click or buy")],
 "sms": [("a normal personal text message between friends or family","an everyday private chat message"),("a spam text message offering prizes, offers or paid services","an unsolicited advertisement asking to call, text or claim")],
 "chemprot": [("a chemical is part of a protein","the compound is a structural component of the protein"),("a chemical regulates a protein","the compound controls the protein"),("a chemical upregulates or activates a protein","the compound increases protein activity or expression"),("a chemical downregulates or inhibits a protein","the compound decreases protein activity or expression"),("a chemical is an agonist of a receptor","the compound binds and activates the receptor"),("a chemical is an antagonist of a receptor","the compound binds and blocks the receptor"),("a chemical modulates a protein","the compound alters how the protein behaves"),("a chemical is a cofactor of an enzyme","the compound is required for the enzyme to work"),("a chemical is a substrate or product of an enzyme","the enzyme converts or produces the compound"),("no relation between the chemical and the protein","the two are mentioned without any interaction")],
}
MODEL = Path(os.environ.get("MINILM_DIR", ROOT.parent / "models/package/model"))


class Encoder:
    def __init__(self):
        torch.set_num_threads(1); torch.manual_seed(0)
        self.tok = Tokenizer.from_file(str(MODEL / "tokenizer.json"))
        self.tok.enable_truncation(128)
        self.tok.no_padding()
        self.net = BertModel(BertConfig(**json.loads((MODEL / "config.json").read_text())), add_pooling_layer=False)
        sd = {k.removeprefix("bert."): v.float() if v.is_floating_point() else v
              for k, v in load_file(MODEL / "model.fp16.safetensors").items()}
        miss = self.net.load_state_dict(sd, strict=False)
        assert not [k for k in miss.missing_keys if "position_ids" not in k], miss.missing_keys
        self.net.eval()

    @torch.no_grad()
    def __call__(self, texts, bs=64):
        ids = [e.ids for e in self.tok.encode_batch(list(texts))]
        order = sorted(range(len(ids)), key=lambda i: len(ids[i]))
        out = np.zeros((len(ids), 384), dtype=np.float32)
        for a in range(0, len(ids), bs):
            b = order[a:a + bs]; n = max(len(ids[i]) for i in b)
            x = torch.zeros(len(b), n, dtype=torch.long); m = torch.zeros_like(x)
            for r, i in enumerate(b):
                x[r, :len(ids[i])] = torch.tensor(ids[i]); m[r, :len(ids[i])] = 1
            h = self.net(input_ids=x, attention_mask=m).last_hidden_state
            v = (h * m[..., None]).sum(1) / m.sum(1, keepdim=True)
            out[b] = torch.nn.functional.normalize(v, dim=1).numpy()
        return out


def text_of(d):
    t = d["text"]
    return f"{d['entity1']} and {d['entity2']}. {t}" if "entity1" in d else t


def softmax(z):
    z = z - z.max(1, keepdims=True); e = np.exp(z); return e / e.sum(1, keepdims=True)


def main(ds, enc):
    d = load(ds); K = d["K"]
    for split in ["valid", "test"]:  # CPU budget: fixed random subsample, label-independent
        n = len(d[split]["y"])
        if n > 2000:
            i = np.sort(np.random.default_rng(0).choice(n, 2000, replace=False))
            d[split] = {"L": d[split]["L"][i], "y": d[split]["y"][i], "data": [d[split]["data"][j] for j in i]}
    specs = [LabelSpec(n, D[ds][i]) for i, n in enumerate(d["names"])]
    proto = [enc([s.descriptions[j] for s in specs]) for j in (0, 1)]
    mv = MajorityVoteStrategy(K); lm = fit_lm(d["train"]["L"], K, 500, 42)
    S = {}
    for split in ["valid", "test"]:
        L, texts = d[split]["L"], [text_of(x) for x in d[split]["data"]]
        e = enc(texts)
        edit = enc([" ".join("".join(c if c.isalnum() else " " for c in t.lower()).split()) for t in texts])
        counts = np.stack([(L == c).sum(1) for c in range(K)], 1)
        S[split] = {"p": {"MV": mv.predict_proba(L), "LM": lm.predict_proba(L), "ZS": softmax(20 * e @ proto[0].T)},
                    "vote": (L != -1).any(1), "unique": (counts == counts.max(1, keepdims=True)).sum(1) == 1,
                    "edit": (edit @ proto[0].T).argmax(1), "swap": (e @ proto[1].T).argmax(1), "y": d[split]["y"]}
    cals = {n: TemperatureCalibrator().fit(p, S["valid"]["y"]) for n, p in S["valid"]["p"].items()}

    def build(split):
        s = S[split]; out = {}
        cal = {n: cals[n].transform(p) for n, p in s["p"].items()}
        for n, p in s["p"].items():
            elig = np.ones(len(s["y"]), bool) if n == "ZS" else s["vote"]
            for tag, q in [("raw", p), ("ts", cal[n])]:
                out[f"conf_{tag}_{n}"] = Votes(p.argmax(1), q.max(1), elig)
        for n in ["MV", "LM"]:
            lab = s["p"][n].argmax(1)
            agree = s["vote"] & (lab == s["p"]["ZS"].argmax(1)) & (s["unique"] if n == "MV" else True)
            rows = np.arange(len(lab))
            out[f"agree_only_{n}"] = Votes(lab, np.ones(len(lab)), agree)
            out[f"agree_conf_{n}"] = Votes(lab, (cal[n][rows, lab] + cal["ZS"][rows, lab]) / 2, agree)
        return out

    V, T = build("valid"), build("test")
    yv, yt = S["valid"]["y"], S["test"]["y"]
    crit = []  # (name, votes_valid, votes_test, per_class)
    for name in V:
        if name.startswith("agree_only"):
            crit.append((name, V[name], T[name], False))
            continue
        crit.append((name + "|global", V[name], T[name], False))
        crit.append((name + "|perclass", V[name], T[name], True))
    for n in ["MV", "LM"]:
        base = f"agree_conf_{n}"
        for diag, key in [("SurfaceEdit", "edit"), ("DefinitionSwap", "swap")]:
            vv, tt = [Diagnostic(diag, S[s][key] == S[s]["p"]["ZS"].argmax(1)).apply(x[base]) for s, x in [("valid", V), ("test", T)]]
            crit.append((f"{base}+{diag}|perclass", vv, tt, True))
    res = {}
    for certified in (True, False):
        for name, vv, tt, pc in crit:
            r = TriageRouter(K, per_class=pc, certified=certified).fit(vv, yv)
            ev = r.evaluate(tt, yt)
            ev["valid_coverage"] = float(r.route(vv).mean())
            res[("certified|" if certified else "empirical|") + name] = ev
    src = {n: {"test_macro_f1": f1_score(yt, p.argmax(1), average="macro", zero_division=0),
               "test_accuracy": float((p.argmax(1) == yt).mean()), "T": cals[n].temperature_}
           for n, p in S["test"]["p"].items()}
    return {"K": K, "n_valid": len(yv), "n_test": len(yt), "min_n_certificate": min_n_for_certificate(),
            "max_certifiable_classes_on_valid": int(min(K, len(yv) // 59)), "sources": src, "results": res}


if __name__ == "__main__":
    out = ROOT / "results" / "run_b"; out.mkdir(parents=True, exist_ok=True)
    enc = None
    for ds in sys.argv[1:] or DATASETS:
        if (out / f"{ds}.json").exists():
            continue
        t = time.time(); enc = enc or Encoder()
        r = main(ds, enc); r["seconds"] = time.time() - t
        (out / f"{ds}.json").write_text(json.dumps(r, indent=1))
        print(ds, round(r["seconds"]), {k: round(v["test_accuracy"], 3) for k, v in r["sources"].items()}, flush=True)
