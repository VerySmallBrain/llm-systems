# LLM Systems

To preview on your computer:

    pip install -r requirements.txt
    sphinx-build -b html . _build/html

Then open `_build/html/index.html`.

- One folder per course. Courses are listed in `index.md`; each course's parts and chapters are listed in its own `index.md`, one captioned `toctree` per part. The sidebar shows every course, always open.
- To add a course: make a folder with an `index.md`, then add `folder/index` to the list at the bottom of the main `index.md`.
- Site name and options: `conf.py`. Colours: `_static/custom.css`.
- Concept charts: copy a `sketch-chart` block from `post-training/policy-gradient/foundations.md`. Each `row` holds one or two `box`es; the boxes and arrows draw themselves.
- Excalidraw drawings: export as SVG, save it next to the chapter, and add `![What it shows](drawing.svg)`.
- Publishing: push to `main`, then set Settings > Pages > Source to "GitHub Actions" once.

## Licence

Notes: CC BY-NC-SA 4.0 (`LICENSE-NOTES`). Code: MIT (`LICENSE-CODE`). Fonts: SIL Open Font License. KaTeX: MIT. nano-vLLM source quoted in `nano-vllm/`: MIT (`LICENSE-nano-vllm`). Unsloth source quoted in `unsloth/`: Apache 2.0 (`LICENSE-unsloth`). tinygrad and nano-vLLM source quoted in `gpu-compilers/`: MIT (`LICENSE-tinygrad`, `LICENSE-nano-vllm`). CUTLASS source quoted in `gpu-kernels/`: BSD-3-Clause (`LICENSE-cutlass`). SGEMM_CUDA source quoted in `gpu-kernels/boehm.md`: MIT (`LICENSE-sgemm-cuda`). sgemm.cu source quoted in `gpu-kernels/salykov.md`: MIT (`LICENSE-sgemm-cu`). fast.cu source quoted in `gpu-kernels/pranjal-h100*` and `gpu-kernels/pranjal-nvfp4*`: MIT (`LICENSE-fast-cu`). gau-nernst's learn-cuda has no licence, so `gpu-kernels/gau-nernst*` links to it and quotes CUTLASS instead. Lei Mao's CUDA-GEMM-Optimization source quoted in `gpu-kernels/cuda-gemm/`: MIT (`LICENSE-leimao`). Rough.js: MIT. Shiki (VS Code colours): MIT.
