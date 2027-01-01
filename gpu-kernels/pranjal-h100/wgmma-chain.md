# From CUDA C++ to `wgmma`

```{image} wgmma-chain.svg
:class: full-page
:alt: Two columns zoom in side by side, from the matrix C to the outputs one thread writes. On the left is CUDA C++, where thread 101 finds its block tile, warp, layer, place in the layer and row of its register tile, and the five jumps add up to row 1546, column 1508. On the right is one wgmma m64n256k16 instruction, which covers the whole 64 by 256 block tile, so every warp, layer, thread and register tile is coloured.
:target: ../../_images/wgmma-chain.svg
```
