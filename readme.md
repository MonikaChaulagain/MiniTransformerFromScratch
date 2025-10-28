# Mini Transformer from Scratch

A **tiny decoder-only Transformer** implemented from scratch in PyTorch and Lightning, demonstrating **QKV attention, positional encodings**, and **sequence modeling** on a small English corpus.



## Features

* Decoder-only Transformer architecture
* Scaled Dot-Product Attention
* Positional Encoding
* Text generation with greedy decoding
* Educational, minimal example for learning Transformer internals


## Requirements

* Python 3.10+
* PyTorch
* PyTorch Lightning

Install dependencies:

pip install torch lightning


## Corpus Example

"What is Transformer <EOS>"
"Transformer is Attention <EOS>"
"Attention is important <EOS>"
"Deep learning is fun <EOS>"
"What is Attention <EOS>"
"Transformer uses Attention <EOS>"


## Quick Usage

### Training

from miniTransformer import Decoder_only_Transformer, dataloader, DEVICE, max_len
import lightning as L
import torch

model = Decoder_only_Transformer(num_tokens=len(token_to_id), d_model=32, max_len=max_len).to(DEVICE)
trainer = L.Trainer(max_epochs=30)
trainer.fit(model, train_dataloaders=dataloader)

torch.save({
    "model_state": model.state_dict(),
    "vocab": token_to_id,
    "d_model": model.d_model,
    "max_len": max_len
}, "mini_transformer.pt")


### Text Generation

from miniTransformer import generate

print(generate(model, "What is Transformer"))
print(generate(model, "Transformer is"))
print(generate(model, "Attention"))


Sample output:

Generated Output 1: What is Transformer
Generated Output 2: Transformer is Attention
Generated Output 3: Attention



## Notes

* Toy example for educational purposes.
* Memorizes sequences due to small dataset.
* Illustrates core Transformer concepts in a minimal setup.
