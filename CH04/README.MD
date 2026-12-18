# Chapter 4: Depth Pruning: Building Smaller and Faster Models

This directory contains the notebooks for Chapter 4, where we dive deep into systematic depth pruning strategies. Building on the hands-on introduction from Chapter 2, you'll now master advanced techniques for identifying which layers to remove and understand the trade-offs between model size, speed, and performance. By the end of this chapter, you'll understand that depth pruning is not just about removing layers from the end, but about analyzing your model's behavior with your specific data to identify which layers you can safely remove.

## Notebooks

### 1. [CH04_NB01_lmeval.ipynb](https://github.com/peremartra/Rearchitecting-LLMs/blob/main/CH04/CH04_NB01_lmeval.ipynb)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/peremartra/Rearchitecting-LLMs/blob/main/CH04/CH04_NB01_lmeval.ipynb) [![nbviewer](https://raw.githubusercontent.com/jupyter/design/master/logos/Badges/nbviewer_badge.svg)](https://nbviewer.org/github/peremartra/Rearchitecting-LLMs/blob/main/CH04/CH04_NB01_lmeval.ipynb)
- **LLM**: `Qwen/Qwen3-0.6B`
- **Dataset**: `allenai/winogrande` (`winogrande_xl`)
- **Description**: Main notebook for Chapter 4. Compares static position-based pruning, magnitude-based pruning, and data-driven cosine-similarity pruning (with and without protection heuristics) on `Qwen3-0.6B`, evaluating all pruned models with `lm-evaluation-harness` across `arc_easy`, `winogrande`, `hellaswag`, and `lambada_openai`.

### 2. [CH04_NB02_wiki.ipynb](https://github.com/peremartra/Rearchitecting-LLMs/blob/main/CH04/CH04_NB02_wiki.ipynb)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/peremartra/Rearchitecting-LLMs/blob/main/CH04/CH04_NB02_wiki.ipynb) [![nbviewer](https://raw.githubusercontent.com/jupyter/design/master/logos/Badges/nbviewer_badge.svg)](https://nbviewer.org/github/peremartra/Rearchitecting-LLMs/blob/main/CH04/CH04_NB02_wiki.ipynb)
- **LLM**: `Qwen/Qwen3-0.6B`
- **Dataset**: `wikitext` (`wikitext-2-raw-v1`) and `sms_spam`
- **Description**: Companion notebook exploring how the choice of calibration dataset (`WikiText-2` vs. `SMS Spam`) affects layer importance scores computed via cosine similarity, comparing perplexity, benchmark accuracy, and inference performance across domains.
