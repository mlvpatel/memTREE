---
name: embeddings-setup
description: local embeddings via Ollama or fastembed
---
# embeddings-setup

Two backends behind one `embed(texts)->list[vec]` interface: Ollama (`POST /api/embed`, model nomic-embed-text, 768d) or fastembed (in-process ONNX, bge-small-en-v1.5, 384d). Store model+dim with every row; refuse to mix dims in one DB.
