Short answer: I couldn’t find a single, end-to-end tutorial that covers **O\*NET-SOC autocoding with a small transformer (e.g., ModernBERT) + LoRA + serverless inference**. There are good pieces you can reuse—O\*NET data docs, ModernBERT usage, PEFT/LoRA guides, and serverless inference how-tos—but nothing that stitches them together for this task. ([O\*NET OnLine][1], [Hugging Face][2], [Amazon Web Services, Inc.][3])

Below is a compact, copy-pastable tutorial that does.

---

# Tutorial: Build a tiny, cheap O\*NET autocoder (ModernBERT + LoRA + serverless)

## What you’ll build

A two-stage classifier that maps job titles/descriptions to **O\*NET-SOC 2019** codes:

1. **Bi-encoder retriever** (ModernBERT + LoRA) → CPU-fast, returns top-K codes
2. **Optional reranker** (cross-encoder) only for low-confidence cases (can run on serverless GPU)

You’ll train from the O\*NET database (titles, alternate titles, descriptions) and export to ONNX for **CPU-only** serving (Lambda/Containers). ([O\*NET Resource Center][4])

---

## 0) Prereqs

```bash
# Python 3.10+
pip install "transformers>=4.41" datasets peft accelerate torch scikit-learn \
            onnx onnxruntime onnxruntime-tools optimum \
            faiss-cpu pgvector psycopg[binary]
```

* Model family: **ModernBERT-base** (encoder-only, 8k context; great for classification). ([Hugging Face][5])
* LoRA/PEFT: tiny adapter files, fast fine-tuning. ([Hugging Face][6])

---

## 1) Get & shape the O\*NET label set

Download the O\*NET database (current 29.x) and pick the files you need:

* **Occupation Data**: code, title, description
* **Alternate Titles**: lay titles per O\*NET-SOC code

(You can also export CSVs from O\*NET OnLine “Details” pages if you prefer.) ([O\*NET OnLine][1], [O\*NET Resource Center][4])

Create a compact “label text” per code:

```python
import csv, json, collections

desc_by_code = {}
with open("Occupation Data.txt", newline="", encoding="utf-8") as f:
    for row in csv.DictReader(f, delimiter="\t"):
        code = row["O*NET-SOC Code"]
        desc_by_code[code] = row["Description"]

alts = collections.defaultdict(list)
with open("Alternate Titles.txt", newline="", encoding="utf-8") as f:
    for row in csv.DictReader(f, delimiter="\t"):
        alts[row["O*NET-SOC Code"]].append(row["Alternate Title"])

labels = []
with open("Occupation Data.txt", newline="", encoding="utf-8") as f:
    for row in csv.DictReader(f, delimiter="\t"):
        code = row["O*NET-SOC Code"]
        title = row["Title"]
        text = f"{code} | {title}\n{desc_by_code.get(code,'')}\nALT: {', '.join(alts[code][:12])}"
        labels.append({"code": code, "title": title, "text": text})

with open("labels.jsonl","w",encoding="utf-8") as out:
    for x in labels:
        out.write(json.dumps(x, ensure_ascii=False) + "\n")
```

> Tip: if you also have **Sample of Reported Titles**, include a handful per code as additional “ALT” text. ([O\*NET Resource Center][4])

---

## 2) Build training pairs

Use positive pairs from (title/description → correct code). To keep it simple, synthesize job texts from O\*NET fields; later, you can add real job text.

```python
import random, json

pos_pairs, neg_pairs = [], []
by_code = {x["code"]: x for x in map(json.loads, open("labels.jsonl"))}
codes = list(by_code)

def mk_job_text(lbl):
    # simple synthetic: use title + one alt + first sentence of desc
    alt = (lbl["text"].split("ALT: ",1)[1].split(", ")[0]
           if "ALT:" in lbl["text"] else "")
    short = lbl["text"].split("\n",1)[1][:280]
    title = lbl["title"]
    return f"{title} {alt}\n{short}"

for code in codes:
    lbl = by_code[code]
    for _ in range(8):  # 8 variants each
        job_text = mk_job_text(lbl)
        pos_pairs.append({"job": job_text, "code": code})
        # hard negative from same major/minor if you have the hierarchy; else random:
        neg_code = random.choice([c for c in codes if c != code])
        neg_pairs.append({"job": job_text, "code": neg_code})

json.dump({"pos":pos_pairs,"neg":neg_pairs}, open("train_pairs.json","w"))
```

(For production, add real job postings you’re allowed to use, and mine **hard negatives** within the same minor/broad group.)

O\*NET taxonomy + crosswalk resources if you need grouping: ([O\*NET Resource Center][7])

---

## 3) Train a ModernBERT bi-encoder with **LoRA**

We’ll train a *contrastive* bi-encoder: one encoder for job text, one for label text; similarity = dot product.

```python
from transformers import AutoTokenizer, AutoModel
from peft import LoraConfig, get_peft_model
import torch, torch.nn as nn, json, random

MODEL = "answerdotai/ModernBERT-base"  # encoder-only
tok = AutoTokenizer.from_pretrained(MODEL)
enc_jobs = AutoModel.from_pretrained(MODEL)
enc_lbls = AutoModel.from_pretrained(MODEL)

# LoRA on q,v + MLP projections
peft_cfg = LoraConfig(
    r=16, lora_alpha=32, target_modules=["query","value","intermediate.dense","output.dense"]
)
enc_jobs = get_peft_model(enc_jobs, peft_cfg)
enc_lbls = get_peft_model(enc_lbls, peft_cfg)

def mean_pool(last_hidden_state, attn_mask):
    mask = attn_mask.unsqueeze(-1).float()
    return (last_hidden_state * mask).sum(1) / mask.sum(1).clamp(min=1e-9)

def embed_texts(model, texts, max_len=512):
    batch = tok(texts, padding=True, truncation=True, max_length=max_len, return_tensors="pt").to("cuda")
    out = model(**batch).last_hidden_state
    return mean_pool(out, batch["attention_mask"])

pairs = json.load(open("train_pairs.json"))
train = pairs["pos"] + pairs["neg"]
random.shuffle(train)

opt = torch.optim.AdamW(list(enc_jobs.parameters())+list(enc_lbls.parameters()), lr=2e-4)
loss_f = nn.CrossEntropyLoss()

for step in range(1500):
    # small batch with in-batch negatives
    batch = random.sample(pairs["pos"], 16)
    jobs = [x["job"] for x in batch]
    codes = [x["code"] for x in batch]
    lbl_texts = [by_code[c]["text"] for c in codes]

    ej = embed_texts(enc_jobs.cuda(), jobs)       # [B, D]
    el = embed_texts(enc_lbls.cuda(), lbl_texts)  # [B, D]
    logits = ej @ el.T                            # [B, B]
    labels = torch.arange(len(batch), device=logits.device)
    loss = loss_f(logits, labels)
    loss.backward(); opt.step(); opt.zero_grad()
```

ModernBERT notes & docs. ([Hugging Face][5])
PEFT/LoRA overview. ([Hugging Face][6])

---

## 4) Export **ONNX** + **INT8** quantization (CPU-fast)

```python
from transformers import AutoModel
import torch, onnx

# export a single encoder (use one for both sides at inference)
enc = enc_jobs.merge_and_unload().eval().to("cpu")  # drop LoRA into base weights
dummy = tok("sample text", return_tensors="pt", padding=True)
torch.onnx.export(
    enc, (dummy["input_ids"], dummy["attention_mask"]),
    "modernbert_retriever.onnx",
    input_names=["input_ids","attention_mask"],
    output_names=["last_hidden_state"],
    dynamic_axes={"input_ids":{0:"batch",1:"seq"}, "attention_mask":{0:"batch",1:"seq"},
                  "last_hidden_state":{0:"batch",1:"seq"}}
)

# Post-training dynamic quantization
from onnxruntime.quantization import quantize_dynamic, QuantType
quantize_dynamic("modernbert_retriever.onnx", "modernbert_retriever.int8.onnx",
                 weight_type=QuantType.QInt8)
```

ONNX/ORT on CPU is ideal for Lambda or small containers. ([GitHub][8], [becominghuman.ai][9])

---

## 5) Precompute label embeddings + ANN index

```python
import onnxruntime as ort, numpy as np, json
sess = ort.InferenceSession("modernbert_retriever.int8.onnx",
                            providers=["CPUExecutionProvider"])

def embed(texts, max_len=512):
    batch = tok(texts, padding=True, truncation=True, max_length=max_len, return_tensors="np")
    outs = sess.run(["last_hidden_state"],
                    {"input_ids":batch["input_ids"], "attention_mask":batch["attention_mask"]})[0]
    # mean pool
    mask = np.expand_dims(batch["attention_mask"], -1)
    return (outs * mask).sum(1) / np.clip(mask.sum(1),1,1e9)

labels = [json.loads(l) for l in open("labels.jsonl")]
L = np.vstack([embed([x["text"]]) for x in labels])
np.save("label_embeds.npy", L)
json.dump([x["code"] for x in labels], open("label_codes.json","w"))
```

Use FAISS or pgvector for fast top-K lookup. (pgvector how-tos abound.) ([DataCamp][10])

---

## 6) Minimal inference API (CPU-only)

**FastAPI + ONNXRuntime + FAISS** (or pgvector). Example with FAISS:

```python
# app.py
import faiss, numpy as np, json
from fastapi import FastAPI
from pydantic import BaseModel
import onnxruntime as ort
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("answerdotai/ModernBERT-base")
sess = ort.InferenceSession("modernbert_retriever.int8.onnx", providers=["CPUExecutionProvider"])
codes = json.load(open("label_codes.json"))
L = np.load("label_embeds.npy")
index = faiss.IndexFlatIP(L.shape[1]); faiss.normalize_L2(L); index.add(L)

def embed(text):
    batch = tok([text], padding=True, truncation=True, max_length=512, return_tensors="np")
    out = sess.run(["last_hidden_state"],
                   {"input_ids":batch["input_ids"], "attention_mask":batch["attention_mask"]})[0]
    mask = np.expand_dims(batch["attention_mask"], -1)
    v = (out * mask).sum(1) / np.clip(mask.sum(1),1,1e9)
    faiss.normalize_L2(v)
    return v.astype("float32")

class Req(BaseModel): text: str; k: int = 10

app = FastAPI()
@app.post("/predict")
def predict(r: Req):
    v = embed(r.text)
    sims, idxs = index.search(v, r.k)
    result = [{"code": codes[i], "score": float(s)} for i, s in zip(idxs[0], sims[0])]
    return {"candidates": result}
```

---

## 7) **Serverless** deployment options

* **AWS Lambda** (container image ≤10GB): perfect for the ONNX CPU path. Use a slim Python base, add ORT and your model; concurrency/WCU as needed. ([edureka.co][11])
* **Amazon SageMaker Serverless Inference**: one-click deploy for Hugging Face models; great for a lightweight **cross-encoder reranker** endpoint that scales to zero. ([Amazon Web Services, Inc.][3], [philschmid.de][12])

**Lambda Dockerfile (sketch)**

```dockerfile
FROM public.ecr.aws/lambda/python:3.11
# Install runtime libs
RUN pip install fastapi uvicorn onnxruntime faiss-cpu transformers
# Add model + app
COPY modernbert_retriever.int8.onnx /var/task/
COPY label_embeds.npy label_codes.json /var/task/
COPY app.py /var/task/
# Lambda handler via Mangum or use Lambda Function URL + ASGI wrapper
RUN pip install mangum
CMD ["app.handler"]
```

(If you prefer plain HTTP in containers, deploy the same image on Fargate with **scale to zero** via provider of choice.)

**Reranker (serverless GPU)**
Stand up a tiny **cross-encoder** (e.g., bge-reranker or ModernBERT as cross-encoder) on **SageMaker Serverless** or similar; call it only when the retriever’s top-1 score < τ. ([Hugging Face][13])

---

## 8) Evaluation

* Metrics: **Top-1/Top-3** at detailed O\*NET-SOC; **hierarchical** accuracy if you propagate to minor/broad/major.
* Calibration: temperature scaling on a held-out set to pick the confidence threshold for reranker routing.
* Baselines: classic autocoders and ISCO/O\*NET research show transformers outperform rules with the right data. ([occautocoder.com][14], [SpringerLink][15])

---

## 9) Optional upgrades

* **Add NAICS** as a short side input (e.g., “\[NAICS: 522110 | Commercial Banking] …” prepended to the job text); research and practice show industry boosts accuracy. (O\*NET pages and NIOCCS/AutoCoder docs highlight industry helpfulness.) ([occautocoder.com][14])
* **ModernBERT SetFit few-shot** if you want to bootstrap with tiny labeled sets, then distill into the retriever. ([Medium][16])
* **Distill** a reranker into your retriever to reduce GPU calls over time. ([Hugging Face][17])

---

## References you’ll likely open while following this

* O\*NET DB & docs (taxonomy, data files, alternate titles, downloads). ([O\*NET OnLine][1], [O\*NET Resource Center][4])
* ModernBERT model & docs. ([Hugging Face][5])
* PEFT/LoRA (Hugging Face). ([Hugging Face][6])
* Serverless inference (SageMaker Serverless + HF, Lambda ONNX). ([Amazon Web Services, Inc.][3], [philschmid.de][12], [becominghuman.ai][9])
* FAISS/pgvector tutorials. ([DataCamp][10])

---

### Want me to turn this into a starter repo (data prep script, training loop, ONNX export, Lambda Dockerfile + Makefile) so you can run it end-to-end?

[1]: https://www.onetonline.org/help/onet/database?utm_source=chatgpt.com "O*NET OnLine Help: The Database"
[2]: https://huggingface.co/docs/transformers/en/model_doc/modernbert?utm_source=chatgpt.com "ModernBERT"
[3]: https://aws.amazon.com/blogs/machine-learning/host-hugging-face-transformer-models-using-amazon-sagemaker-serverless-inference/?utm_source=chatgpt.com "Host Hugging Face transformer models using ..."
[4]: https://www.onetcenter.org/dictionary/27.0/excel/?utm_source=chatgpt.com "O*NET 27.0 Data Dictionary"
[5]: https://huggingface.co/answerdotai/ModernBERT-base?utm_source=chatgpt.com "answerdotai/ModernBERT-base"
[6]: https://huggingface.co/blog/peft?utm_source=chatgpt.com "Parameter-Efficient Fine-Tuning using 🤗 PEFT"
[7]: https://www.onetcenter.org/taxonomy.html?utm_source=chatgpt.com "O*NET-SOC Taxonomy at O*NET Resource Center"
[8]: https://github.com/onnx/tutorials?utm_source=chatgpt.com "Tutorials for creating and using ONNX models"
[9]: https://becominghuman.ai/onnx-inference-with-python-in-aws-lambda-f09d08530e87?utm_source=chatgpt.com "ONNX Inference with Python in AWS Lambda"
[10]: https://www.datacamp.com/tutorial/pgvector-tutorial?utm_source=chatgpt.com "pgvector Tutorial: Integrate Vector Search into PostgreSQL"
[11]: https://www.edureka.co/community/304526/write-script-deploy-foundation-model-lambda-optimization?utm_source=chatgpt.com "Write a script to deploy a foundation model like GPT or ..."
[12]: https://www.philschmid.de/sagemaker-serverless-huggingface-distilbert?utm_source=chatgpt.com "Serverless Inference with Hugging Face's Transformers, ..."
[13]: https://huggingface.co/BAAI/bge-m3?utm_source=chatgpt.com "BAAI/bge-m3"
[14]: https://www.occautocoder.com/static/paper/occupation_autocoding_May2024.pdf?utm_source=chatgpt.com "Using Neural Language Models to Code Job Data Lynda ..."
[15]: https://link.springer.com/article/10.1007/s44163-023-00050-y?utm_source=chatgpt.com "Automated occupation coding with hierarchical features"
[16]: https://moshewasserblat.medium.com/new-results-on-setfit-modernbert-for-text-classification-with-few-shot-training-53c154df7c0e?utm_source=chatgpt.com "SetFit ModernBERT for text classification with few-shot training!"
[17]: https://huggingface.co/blog/train-reranker?utm_source=chatgpt.com "Training and Finetuning Reranker Models with Sentence ..."
