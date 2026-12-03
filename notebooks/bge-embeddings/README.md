# Text embeddings with BGE and OpenVINO

[BGE](https://huggingface.co/BAAI/bge-base-en-v1.5) (BAAI General Embedding) is a family of text embedding
models. An embedding model maps a sentence to a fixed-size vector so that semantically similar texts
land close together, which is the building block of semantic search, retrieval-augmented generation
(RAG) and clustering.

`BAAI/bge-base-en-v1.5` is a 110M-parameter BERT encoder that produces 768-dimensional embeddings. The
embedding is the final hidden state of the `[CLS]` token, L2-normalized, so cosine similarity reduces
to a dot product.

```
text -> tokenizer -> input_ids, attention_mask, token_type_ids  [1, 512]
     -> BERT encoder (OpenVINO IR) -> last_hidden_state  [1, 512, 768]
     -> [CLS] token -> L2 normalize -> embedding  [768]
```

## Notebook contents

The tutorial consists of the following steps:

- Install requirements
- Convert the PyTorch model to a static-shape OpenVINO IR with `ov.convert_model` and `ov.save_model`
  (no Optimum Intel needed)
- Compute embeddings and run a small semantic search demo
- Validate the OpenVINO model against the PyTorch reference on the STS Benchmark
- Measure latency

On the STS Benchmark test split, the OpenVINO model scores a Spearman correlation of 86.42 on an Intel Arc
B60 GPU and 86.41 on an Intel Xeon CPU (PyTorch FP32: 86.42), with a worst-case embedding cosine similarity
to the PyTorch output of 0.9998 and 0.9993, respectively.

## Requirements

- OpenVINO 2025.0 or newer
- PyTorch 2.6 or newer
- `transformers==4.57.*`, `huggingface-hub<1.0`
- About 6 GB of RAM and 2.5 GB of disk space (including the notebook virtual environment)

## Installation instructions
This is a self-contained example that relies solely on its own code.</br>
We recommend running the notebook in a virtual environment. You only need a Jupyter server to start.
For details, please refer to [Installation Guide](../../README.md).

<img referrerpolicy="no-referrer-when-downgrade" src="https://static.scarf.sh/a.png?x-pxid=5b5a4db0-7875-4bfb-bdbd-01698b5b1a77&file=notebooks/bge-embeddings/README.md" />
