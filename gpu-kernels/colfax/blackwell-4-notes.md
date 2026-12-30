# Blackwell 4: my notes

Notes on Colfax Research's [Blackwell 4 article on hardware-supported block scaling](https://research.colfax-intl.com/cutlass-tutorial-hardware-supported-block-scaling-with-nvidia-blackwell-gpus/). The diagrams that the answers refer to are in the article and in the [PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/)'s section on `tcgen05.mma`.

:::{admonition} Question
:class: question

**For the PTX `tcgen05.mma` `.kind::mxf8f6f4` case with `block32`, `.scale_vec::1X`, `atom_K = 32`, and an MMA A operand of shape `M × K = 128 × 32`, explain the TMEM scale-factor-A layout shown in the NVIDIA PTX diagram. What do `M0 SF0`, lanes 0–31, columns `X` through `X+3`, bit ranges `[0:7]` through `[24:31]`, and `SFA_ID` mean? How much TMEM is required for SFA, and how does this relate to the larger CTA `bK` and to SFB?**
:::

For `.kind::mxf8f6f4`, the UMMA atom has `atom_K = 32` and uses `block32` scaling. Thus each 32-element K vector has one scale factor: `atom_SFK = atom_K / sf_vec_size = 32 / 32 = 1`.

PTX expresses this as **`.scale_vec::1X`**, for which `scale_A` has shape **`M × 1`** and `scale_B` has shape **`1 × N`**. Therefore, for an `M=128` A operand, one UMMA operation requires **128 SFA values: one scale factor for each of the 128 A rows**. PTX defines `.scale_vec_size` precisely in terms of the number of columns of `scale_A` and rows of `scale_B`.

`M0 SF0` means **scale-factor element 0 for A row M0**. It scales the 32 A elements belonging to that row over this UMMA's K extent. Likewise, `M1 SF0` applies to row M1, through `M127 SF0` for row M127. They are all called `SF0` because `.scale_vec::1X` gives only one scale-factor element along K per row. If this were `2X` or `4X`, the scale matrix would instead have two or four scale-factor elements along this dimension.

The diagram shows only **32 TMEM lanes**, numbered 0–31. Consequently, one TMEM column can place the scale factors for 32 M rows across those lanes. Since `M=128`, `128 / 32 = 4`, so SFA spans **four TMEM columns**: column `X` contains M0–M31, `X+1` contains M32–M63, `X+2` contains M64–M95, and `X+3` contains M96–M127. Thus the useful SFA data shown in the diagram occupies 32 lanes across four TMEM columns. In the broader TMEM address space, this is only **4 of the 512 available TMEM columns**; despite the diagram showing scale-factor values on only 32 lanes, the remaining lanes of those allocated columns should not be regarded as freely reusable storage in this scale-factor allocation.

Each scale factor is an **8-bit value**, whereas a TMEM lane/column location provides a **32-bit word**. Consequently, four independent byte positions exist within each location: `[0:7]`, `[8:15]`, `[16:23]`, and `[24:31]`. This explains why the diagram appears to repeat `M0 SF0` four times. They are **not four scale factors consumed by one `.scale_vec::1X` UMMA**. They are four independently selectable byte-aligned scale-factor sets packed into the same 32-bit TMEM locations. PTX uses selector information to choose which scale-factor elements are consumed; for the `1X` case, one byte selected from the scale-factor data contributes the scale factor.

The two-bit **`SFA_ID`** selects one of these byte sub-columns. Conceptually, `SFA_ID=00` selects one complete color/sub-column across columns `X...X+3`, `01` selects another, and likewise for `10` and `11`. Once one `SFA_ID` is selected, the UMMA obtains exactly the required **128 × 1 SFA matrix**: 32 selected bytes from each of four TMEM columns, giving `32 × 4 = 128` scale factors. The other three colors represent three other independently selectable SFA matrices. They are **not additional scale factors consumed by the same `1X` UMMA**; each UMMA still selects only one of the four SFA matrices.

This can be related to the CTA's **`bK`**, although the PTX layout itself does not require a particular mapping. For `mxf8f6f4`, one UMMA atom has `atom_K=32`. If the kernel chooses `bK=128`, then the CTA's K tile contains `bK / atom_K = 128 / 32 = 4` UMMA K-depth steps. Each of those four UMMA operations requires its own `128 × 1` SFA matrix for its particular 32-element K range. **The four independently selectable SFA matrices provided by `SFA_ID=00, 01, 10, 11` could therefore be used for those four successive K steps**—for example, one SFA matrix for `K=0...31`, another for `K=32...63`, and so on. However, `SFA_ID` itself simply specifies which byte sub-column is used to form the SFA matrix; PTX does not inherently define the four `SFA_ID` values as the four `bK/atom_K` iterations.

Finally, **the scale factor B matrix follows the corresponding Tensor Memory layout**, with its extent determined by `N`. For `.scale_vec::1X/block32`, the scale factors occupy **1-byte aligned sub-columns of Tensor Memory**, with `SFB_ID` selecting the **byte offset in the Tensor Memory word**. In the tutorial's `bM=128`, `bN=8...256` example, `scale_A` occupies `4` such 32-lane column regions and `scale_B` occupies `1...8`, for a maximum of `12`. The PTX diagrams show only these `32` lanes; Tensor Memory itself has `128` lanes per column.

:::{admonition} Question
:class: question

**For Blackwell block-scaled `tcgen05.mma`, how do `atom_K`, `block16`/`block32`, and `.scale_vec::1X/2X/4X` relate? For the `.kind::mxf4nvf4`, `atom_K=64`, `.scale_vec::4X/block16` case, explain the `scale_A` Tensor Memory layout shown in the PTX diagram, including `M0SF0...M0SF3`, the `4` groups across M, and why only `SFA_ID=00` is valid.**
:::

PTX defines `.scale_vec_size` as specifying the number of columns of the `scale_A` matrix and the number of rows of the `scale_B` matrix. Thus, `.scale_vec::1X`, `2X`, and `4X` mean that one MMA operation consumes `1`, `2`, or `4` scale factors along its K extent for each A row and B column.

The number of values covered by each scale factor is determined by the block-scaling granularity. `block32` means that one scale factor applies to `32` operand elements along K, while `block16` means that one scale factor applies to `16` elements. Therefore: `number of scale factors = atom_K / scale block size`.

For `.kind::mxf8f6f4`, `atom_K=32`. With `block32`, `32 / 32 = 1`, so the operation uses `.scale_vec::1X`.
For `.kind::mxf4`, `atom_K=64`. With `block32`, `64 / 32 = 2`, so the operation uses `.scale_vec::2X`: `[32 elements × SF0] [32 elements × SF1]`.
For `.kind::mxf4nvf4`, `atom_K` is still `64`, but `block16` is also supported. Then `64 / 16 = 4`, so the operation uses `.scale_vec::4X`: `[16 × SF0] [16 × SF1] [16 × SF2] [16 × SF3]`. Thus, **changing from `2X` to `4X` does not change `atom_K`**. The MMA K extent remains `64`; the scale-factor granularity changes from `2` block32 scale factors to `4` block16 scale factors.

In the `.scale_vec::4X` Tensor Memory diagram, **each row of the `scale_A` matrix therefore has `4` scale factors**. `M0SF0`, `M0SF1`, `M0SF2`, and `M0SF3` are the `4` scale factors for row `M0`, corresponding respectively to the `4` consecutive block16 vectors within that UMMA's `K=64` extent. The same applies to every other M row through `M127`.

The diagram shows the `M=128` rows in four groups of 32: `M0...M31`, `M32...M63`, `M64...M95`, and `M96...M127`. These correspond to four TMEM columns. Within each occupied lane/column word, the four bytes contain that M row's `SF0...SF3`. Thus the PTX diagram represents the complete logical `scale_A` matrix for one UMMA: `128 × 4 = 512` one-byte SF values. The CUTLASS interleaved GMEM layout is arranged so that this TMEM-compatible organization can be loaded efficiently, but GMEM and TMEM layout should not be conflated.

For `1X`, the SF occupies a 1-byte-aligned TMEM sub-column, so four byte offsets are selectable. For `2X`, the two SFs occupy a 2-byte-aligned sub-column, so two halfword positions are selectable. For `4X`, the four SFs occupy the entire 4-byte-aligned TMEM word, so there is no alternative sub-column position: `SFA_ID` must be `00`.

This diagram still represents only **1 UMMA K step**. If the mainloop uses `bK=256`, then `bK / atom_K = 256 / 64 = 4`, so the complete A mainloop tile contains `4` UMMA K-depth steps. Since each step needs its own `128 × 4` scale-factor matrix, the complete `bK` tile logically requires `4 × (128 × 4) = 128 × 16` A scale factors.

In other words, **to represent the scale factors for the entire `bK=256` A tile, you need `4×` the logical scale-factor data shown in this diagram**. Each copy corresponds to another `K=64` UMMA step: `K=0...63 → M × 4 SFs`, `K=64...127 → M × 4 SFs`, `K=128...191 → M × 4 SFs`, `K=192...255 → M × 4 SFs`; whole `bK=256 → M × 16 SFs`.

For `bM=128`, this leads to a **16-column SFA requirement** for the complete mainloop tile. `scale_B` follows the corresponding Tensor Memory layout along N; at the largest `bN` considered, SFB requires up to `32` such column regions, giving a maximum of `48` for SFA and SFB together.

:::{admonition} Question
:class: question

**How do the `.scale_vec::4X` scale-factor layout and the SF tensor address diagram relate for `bM=128`, `atom_K=64`, and `bK=256`? Why does the complete SFA tile require `16` Tensor Memory columns?**
:::

The **`.scale_vec::4X` SFA Tensor Memory layout diagram** shows the **SFA layout required for 1 UMMA atom**. With `.scale_vec::4X/block16` and `atom_K=64`, each A row requires `4` 1-byte scale factors, since each scale factor applies to `16` K-elements. With `bM=128`, 1 UMMA atom therefore requires `128 × 4 = 512` 1-byte scale factors.

The `.scale_vec::4X` SFA Tensor Memory layout diagram places these scale factors across `4` Tensor Memory columns. Each column contains the scale factors for `32` of the `128` M rows: the `4` columns correspond to `M0...M31`, `M32...M63`, `M64...M95`, and `M96...M127`. Thus, **1 UMMA atom requires `4` Tensor Memory columns for its `128 × 4 = 512` SFA values**.

The SF tensor address diagram should not be interpreted as a TMEM-column address diagram. It depicts the **GMEM tiling** of the 512-byte basic interleaved SFA tile. One `K=64` UMMA requires `128 × 4 = 512` one-byte SFs, so one such basic GMEM tile corresponds to the SFA data for one UMMA K-depth step. With `bK=256`, four K=64 UMMA steps are required, so one CTA needs four consecutive 512-byte tiles, or `2048 B = 128 × 16` SFs, which remain contiguous in GMEM and can be loaded together by TMA.

Separately, when these scale factors are arranged in **TMEM**, one UMMA's SFA occupies four TMEM columns: the four SFs for each M row occupy the four byte positions of a 32-bit TMEM cell, while the 128 M rows are distributed as four groups of 32 across four TMEM columns. Since the mainloop tile contains four K=64 UMMA steps, the complete SFA allocation requires `4 × 4 = 16` TMEM columns.

Therefore, the two appearances of `512` must not be conflated. `512 B` in the SF tensor address diagram is the **size of one basic GMEM SFA tile** (`128 × 4` one-byte SFs). It is not the address stride between TMEM columns. The fact that a complete physical TMEM column also contains `128 × 32 bits = 512 B` is a separate property and should not be used to interpret the GMEM `StartAddr` values.

:::{admonition} Question
:class: question

How are the strides derived for the block16 broadcasted scale-factor layout `(((32, 4), REST_M), ((16, 4), REST_K)) : (((16, 4), 512 * REST_K), ((0, 1), 512))`?
:::

On the K side, `((16, 4), REST_K) : ((0, 1), 512)`, the `16` mode is the block16 broadcast dimension. One scale factor applies to 16 consecutive operand values along K, so those 16 logical positions all reference the same scale factor and the stride is `0`. The following `4` mode selects `SF0...SF3` **for each M row within one `atom_K = 64` UMMA interval**. Since the four 8-bit scale factors are consecutive, this mode has stride `1`.

Advancing `REST_K` moves to the **next `atom_K=64` scale-factor tile along K**. One such tile contains four SFs for each of all 128 M rows, so it contains `128 × 4 = 512` one-byte SF elements. Therefore `REST_K` has stride `512`. In a `bK=256` mainloop tile there are four such `REST_K` positions, one for each `K=64` UMMA step.

On the M side, `((32, 4), REST_M) : ((16, 4), 512*REST_K)`, the `(32,4)` factorization represents the 128 M rows in the interleaved order `M0,M32,M64,M96`, then `M1,M33,M65,M97`, and so on. For a fixed position of the `32` mode, each M row contributes the four consecutive bytes `SF0...SF3`. Moving from `M0` to `M32`, for example, therefore skips four SF elements, giving the M-side extent-4 mode stride `4`.

After traversing those four interleaved M groups, advancing the extent-32 coordinate moves from `M0/M32/M64/M96` to `M1/M33/M65/M97`. The preceding four rows each contributed four SF elements, so this move is `4 × 4 = 16` SF elements. Hence the extent-32 mode has stride `16`. This `16` is purely an M-side storage/interleaving stride and is unrelated to the block16 K extent.

The corresponding TMEM interpretation is that one `128 × 4` SFA matrix uses 32 relevant lane positions across four TMEM columns: one column for each 32-row M group, with each used lane holding the four bytes `SF0...SF3`. Thus the four columns collectively hold the 512 **useful** SF bytes for one UMMA's SFA tile. A complete physical TMEM column also has `128 × 32 bits = 512 bytes` of capacity, but that is a different meaning of 512 and should not be used to interpret the GMEM `REST_K` stride.

Finally, `REST_M` advances to the next block of 128 M rows. Each `REST_K` position occupies 512 SF elements, and all `REST_K` positions for the current M block are stored before the next M block. Therefore the `REST_M` stride is `512 * REST_K`.

**Compact derivation**
**K:** `16:0` = broadcast one SF over block16; `4:1` = four SFs per M row for one K=64 UMMA; `REST_K:512` = next `128×4` UMMA-SF tile.
**M:** `4:4` = next interleaved 32-row M group; `32:16` = next lane position after four 4-byte SF groups; `REST_M:512*REST_K` = next 128-row outer M tile.

```py
def interleave_sf_tensor(sf: torch.Tensor) -> torch.Tensor:
    M, SF_K = sf.shape
    REST_M = M // 128
    REST_K = SF_K // 4
    # Reshape M -> (REST_M, 4, 32), SF_K -> (REST_K, 4)
    out = sf.reshape(REST_M, 4, 32, REST_K, 4)
    # Permute to (REST_M, REST_K, 32, 4, 4)
    # and make contiguous to get right strides
    out = out.permute(0, 3, 2, 1, 4).contiguous()
    # Permute to (32, 4, REST_M, 4, REST_K)
    out = out.permute(2, 3, 0, 4, 1)
    return out
```

:::{admonition} Question
:class: question

Explain what the `interleave_sf_tensor` function does, including the meaning of `REST_M` and `REST_K`, the purpose of each `reshape`, `permute`, and `contiguous()` call, and how the final PyTorch tensor corresponds to the CuTe scale-factor layout `(((32, 4), REST_M), ((16, 4), REST_K)) : (((16, 4), 512*REST_K), ((0, 1), 512))`.
:::

The input `sf` is an ordinary contiguous tensor of shape `(M, SF_K)`. For NVFP4, one `K=64` UMMA requires **four scale factors per M row**, since `64 / sf_vec_size(16) = 4`. The function therefore factors M into blocks of 128 rows and the scale-factor K dimension into groups of four: `REST_M = M/128` and `REST_K = SF_K/4`. Thus `reshape(REST_M, 4, 32, REST_K, 4)` interprets an M index as `m = rest_m*128 + m4*32 + m32`, so the four M groups correspond to rows `0–31`, `32–63`, `64–95`, and `96–127`; the final extent `4` is `SF0…SF3` for one K=64 scale-factor group.

The first permutation changes the logical order to `(REST_M, REST_K, 32, 4, 4)`. Calling `.contiguous()` **physically rewrites the tensor in this order**. This is the crucial interleaving operation. Within one `REST_M, REST_K` tile, memory now runs as `M0[SF0..3], M32[SF0..3], M64[SF0..3], M96[SF0..3], M1[SF0..3], M33[SF0..3], ...`. Since each SF is one byte, the resulting contiguous strides are `(512*REST_K, 512, 16, 4, 1)`: the next SF is `+1`, the next interleaved 32-row M group is `+4`, the next lane is `+16`, and the next `REST_K` group is `+512`. One `REST_K` group therefore occupies `128 × 4 = 512` SF bytes.

The second `permute(2, 3, 0, 4, 1)` changes only the **view**, not the physical memory order, producing shape `(32, 4, REST_M, 4, REST_K)` with strides `(16, 4, 512*REST_K, 1, 512)`. Grouping those modes conceptually gives `((32,4),REST_M)` for M and `(4,REST_K)` for the scale-factor K dimension.

CuTe additionally represents the block-16 broadcast explicitly. PyTorch does not group modes or add that broadcast mode here, so the missing extent `16` with stride `0` is supplied conceptually inside the kernel. Adding it turns the PyTorch view into the full CuTe layout: `(((32,4),REST_M), ((16,4),REST_K)) : (((16,4),512*REST_K), ((0,1),512))`.

Thus, **the first `reshape` exposes the 128-row and four-SF structure; `permute(...).contiguous()` performs the actual GMEM interleaving; and the final `permute` merely presents that physical storage in the axis order corresponding to the CuTe layout.** The extent-4 K mode is the four SFs per M row for one K=64 UMMA, while `REST_K` advances between successive such 512-byte scale-factor tiles.

:::{admonition} Question
:class: question

For the NVFP4 scale-factor layout `(((32, 4), REST_M), ((16, 4), REST_K)) : (((16, 4), 512*REST_K), ((0, 1), 512))`, why does the GMEM diagram have row starts at addresses `0, 16, 32, ...`, while groups such as `M0`, `M32`, `M64`, and `M96` are four bytes apart within a row? What do the strides `4`, `16`, `0`, and `1` actually represent?
:::

The key is the K-side mode `(16,4):(0,1)`. For NVFP4, one UMMA has `atom_K = 64` and uses block-16 scaling, so **each M row needs four one-byte scale factors for that single UMMA**: `SF0`, `SF1`, `SF2`, and `SF3`, covering the four consecutive 16-element portions of K. The extent-16 mode has **stride 0** because each SF is reused across its 16 FP4 values, while the extent-4 mode has **stride 1** because moving along it selects `SF0 → SF1 → SF2 → SF3`.

Therefore the first bytes in GMEM are `M0SF0, M0SF1, M0SF2, M0SF3` at offsets `0,1,2,3`. The M-side `(32,4):(16,4)` then explains the interleaving of the 128 M rows. Advancing the M-side extent-4 coordinate has **stride 4**, so the next four-byte group is `M32SF0...M32SF3` at offsets `4..7`, followed by `M64` at `8..11` and `M96` at `12..15`. Advancing the extent-32 coordinate has **stride 16**, so the next lane begins with `M1SF0...M1SF3` at `16..19`, then `M33` at `20..23`, and so on.

So the first 16 bytes are conceptually `M0[SF0..3], M32[SF0..3], M64[SF0..3], M96[SF0..3]`. Each SF is still only one byte. The **stride 4** moves between the four interleaved M groups, and the **stride 16** moves down to the next lane within those groups.

Finally, these modes should not be confused with the kernel's separate `mma_inst_tile_k = 4`. The inner K-side extent `4` means **four SFs per M row within one `K=64` UMMA**. If the kernel uses four such UMMA K-steps to cover `bK=256`, those successive K=64 steps are represented by the outer `REST_K` mode, whose stride is **512** because one complete `128 × 4` SFA matrix contains `128 × 4 = 512` one-byte scale factors.

In short: **K stride 1 = next SF within one K=64 UMMA; K stride 0 = broadcast that SF over 16 K values; M stride 4 = next 32-row M group; M stride 16 = next lane; REST_K stride 512 = next K=64 UMMA step.**

## Constructing the Block-Scaled Tiled MMA

```py
tiled_mma = sm100_utils.make_blockscaled_trivial_tiled_mma(
    self.a_dtype,
    self.a_major_mode,
    self.b_major_mode,
    self.sf_dtype,
    self.sf_vec_size,
    self.cta_group,
    self.mma_inst_shape_mn,
)
```

The result, `tiled_mma`, is **not an A tensor view, a source-memory view, or merely an `M×N×K` layout**. It is a CuTe `TiledMma`: an object describing **which Blackwell MMA operation will be executed and how that operation maps participating threads and values onto the logical MMA coordinates**.

CuTe makes an important distinction here. An **MMA operation** identifies a particular hardware instruction family and its properties. An **MMA atom** wraps that operation together with the smallest indivisible thread/value participation pattern required to execute it. A **`TiledMma`** can then replicate or permute MMA atoms across M, N, and K. NVIDIA describes an atom as the smallest collection of threads and data that must participate together in a hardware operation, while `make_tiled_mma` builds the corresponding tiled thread/value mapping.

In this helper the word **`trivial`** matters. `make_tiled_mma` normally accepts an `atom_layout_mnk` specifying how multiple atoms are replicated across M, N, and K. Its default is `(1, 1, 1)`. Therefore this helper is essentially constructing **one natural block-scaled UMMA atom as a `TiledMma`**, rather than making a larger replication of several instruction atoms at this point.

```py
if ab_dtype in {Float8E4M3FN, Float8E5M2}:
    mma_op = MmaMXF8Op(
        ab_dtype,
        (*mma_tiler_mn, 32),
        cta_group,
        a_source,
        a_leading_mode,
        b_leading_mode,
    )

elif ab_dtype == Float4E2M1FN:
    if sf_vec_size == 32:
        mma_op = MmaMXF4Op(
            (*mma_tiler_mn, 64),
            cta_group,
            a_source,
        )

    elif sf_vec_size == 16:
        mma_op = MmaMXF4NVF4Op(
            sf_dtype,
            (*mma_tiler_mn, 64),
            cta_group,
            a_source,
        )

return cute.make_tiled_mma(
    cute.make_mma_atom(mma_op, loc=loc, ip=ip),
    loc=loc,
    ip=ip,
)
```

The `make_blockscaled_trivial_tiled_mma` helper chooses one of three closely related Blackwell MMA operation classes, based primarily on the operand datatype and the scale-factor vector size. Each class corresponds to a particular block-scaled `tcgen05.mma` configuration, so the constructor fields reflect which properties are fixed by that instruction family and which remain configurable.

For **MXF8**, when `ab_dtype` is `Float8E4M3FN` or `Float8E5M2`, the helper constructs `MmaMXF8Op`. Its instruction shape is `(*mma_tiler_mn, 32)`, so for `mma_tiler_mn=(128,256)` one UMMA is `128×256×32`; the K extent is therefore `atom_K=32`. With `block32` scaling, that K=32 interval uses one scale factor per row/column, i.e. `.scale_vec::1X`. The constructor also receives `cta_group`, selecting 1-CTA or 2-CTA UMMA, `a_source`, selecting the supported A source, and both `a_leading_mode` and `b_leading_mode`, because this MXF8 family allows the operand major modes to be specified.

For **MXF4**, `ab_dtype` is `Float4E2M1FN` and `sf_vec_size==32`, so the helper constructs `MmaMXF4Op((*mma_tiler_mn,64), cta_group, a_source)`. One instruction therefore has `atom_K=64`; with one scale factor covering 32 K elements, the instruction consumes `64/32=2` scale factors, corresponding to `.scale_vec::2X/block32`. The constructor is shorter because the operand type is already implied by the MXF4 operation, the scale-factor type is fixed for this family, and the operands are required to be K-major, so separate A/B leading-mode fields are unnecessary.

For **MXF4NVF4**, the operand is still `Float4E2M1FN`, but `sf_vec_size==16`, so the helper instead constructs `MmaMXF4NVF4Op`. Its instruction shape is again `(*mma_tiler_mn,64)`, giving `atom_K=64`, but now each scale factor covers only 16 K elements. One UMMA therefore needs `64/16=4` scale factors—`SF0` through `SF3`—corresponding to `.scale_vec::4X/block16`. Here `sf_dtype` must be supplied explicitly because this family permits either the supported E8M0 or E4M3 scale-factor type; `cta_group` and `a_source` remain configurable, while A/B major modes remain fixed to K-major.

After selecting the appropriate `mma_op`, the helper passes it through `cute.make_mma_atom(...)` and then `cute.make_tiled_mma(...)`. Thus the branch selects the exact Blackwell hardware MMA operation and its instruction-level parameters; the final two calls wrap that operation as the CuTe MMA atom and `TiledMma` used by the rest of the kernel.

```py
mma_inst_shape_k = cute.size(tiled_mma.shape_mnk, mode=[2])
mma_inst_tile_k = 4
self.mma_tiler = (
    self.mma_inst_shape_mn[0],
    self.mma_inst_shape_mn[1],
    mma_inst_shape_k * mma_inst_tile_k,
)
```

The third snippet takes the instruction-level K extent from `tiled_mma.shape_mnk` and expands it into the kernel’s larger mainloop K tile. `mode=[2]` selects the K dimension of the MMA shape, so for NVF4 `mma_inst_shape_k = 64`. The kernel then sets `mma_inst_tile_k = 4`, meaning four K=64 UMMA steps are grouped together, giving `bK = 64 × 4 = 256`. Thus, for a `128×256` M/N instruction shape, `self.mma_tiler` becomes `(128, 256, 256)`. For NVF4 this can also be read as `256 = 16 × 4 × 4`: 16 K values per scale factor, 4 scale factors per UMMA, and 4 UMMA K steps per mainloop tile.

```py
a_op = sm100_utils.cluster_shape_to_tma_atom_A(
    self.cluster_shape_mn, tiled_mma.thr_id
)
a_smem_layout = cute.slice_(self.a_smem_layout_staged, (None, None, None, 0))
tma_atom_a, tma_tensor_a = cute.nvgpu.make_tiled_tma_atom_A(
    a_op,
    a_tensor,
    a_smem_layout,
    self.mma_tiler,
    tiled_mma,
    self.cluster_layout_vmnk.shape,
)
```

This code uses the previously constructed `tiled_mma` to define the **TMA load for operand A**. This is different from constructing the MMA itself: `tiled_mma` describes the UMMA operation and how its participating threads/CTAs consume A, whereas the TMA objects describe how the corresponding A tile is transferred from GMEM into the SMEM layout required by that MMA.

`cluster_shape_to_tma_atom_A(...)` chooses the appropriate A-side TMA copy operation from `self.cluster_shape_mn` and `tiled_mma.thr_id`. The cluster shape describes how CTAs are arranged across M and N, while `thr_id` describes the logical participant identity/layout of the tiled MMA. For a multi-CTA UMMA, this distinguishes the participating CTA roles within the MMA group. It should not be confused with the hardware `%cluster_ctarank`; rather, it gives CuTe the within-group participation structure that can be combined with the cluster geometry. This is particularly important for **TMA multicast**: CTAs separated along N may consume the same `(M,K)` A tile, so the helper can select a TMA operation that loads A once and multicasts it to the appropriate peer CTAs.

`cute.slice_(self.a_smem_layout_staged, (None, None, None, 0))` extracts the SMEM layout for a single pipeline stage by fixing the stage coordinate to `0`. This does not allocate storage or move data; it simply removes the pipeline-stage dimension so that the TMA construction sees the layout of one A buffer.

`make_tiled_tma_atom_A(...)` then combines the GMEM source `a_tensor`, the one-stage `a_smem_layout`, the larger kernel tile `self.mma_tiler`, the instruction-level `tiled_mma`, and the cluster topology. The distinction between `mma_tiler` and `tiled_mma` remains important: for the NVF4 example, `mma_tiler = (128,256,256)` describes the full mainloop tile, whereas `tiled_mma` describes the underlying `128×256×64` UMMA operation used repeatedly across that K extent. The TMA construction therefore knows both **how much A data must be loaded** and **how the MMA will consume it**.

The two return values should also be kept distinct. `tma_atom_a` is the **tiled TMA copy description** used to perform the GMEM→SMEM transfer, including the appropriate cluster/multicast behavior. `tma_tensor_a` is the corresponding **TMA-coordinate view of the GMEM A tensor**. It is not another copy of A; it is the coordinate representation through which `tma_atom_a` addresses and tiles the original GMEM tensor.

```py
# (bM, bK, RestM, RestK, RestL)
gSFA_mkl = cute.local_tile(
    mSFA_mkl, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None)
)
```

On the host, `tma_tensor_sfa` is constructed and passed into the kernel, where it is received as `mSFA_mkl`. `mSFA_mkl` is a CuTe tensor view of the complete SFA scale-factor data already stored in GMEM. It carries the pointer and layout needed to interpret those existing scale factors; constructing or manipulating this tensor does not allocate another buffer or move any data.

`gSFA_mkl = cute.local_tile(mSFA_mkl, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None))` takes that complete GMEM tensor and expresses it as CTA-sized logical tiles. The resulting shape is `(bM, bK, RestM, RestK, RestL)`: `(bM,bK)` is the tile used by one CTA, while `(RestM,RestK,RestL)` identifies which such tile is being referenced in the full problem. `gSFA_mkl` is still just another view of the same GMEM data; nothing has been copied.

The `(bM,bK)` portion of `gSFA_mkl` is a **logical `(M,K)` view**, not a physically dense `bM×bK` array of distinct scale factors. For the NVFP4 example with `bM=128`, `bK=256`, `atom_K=64`, and block16 scaling, the physical SFA data for one K=64 UMMA step consists of a `128×4` set of scale factors. There are four K=64 steps in `bK=256`, so the complete CTA tile contains four successive `128×4` SF tiles, or `128×16` distinct one-byte scale factors in total. The K layout `(16,4):(0,1)` aliases each stored SF over the 16 logical K positions that it scales. Thus the `128×16` distinct SF values can be viewed logically as a `128×256` `(M,K)` tensor.

```py
# (MMA, MMA_M, MMA_SFK, RestM, RestK, RestL)
tCgSFA = thr_mma.partition_A(gSFA_mkl)
```

`tCgSFA = thr_mma.partition_A(gSFA_mkl)` takes this logical `(bM,bK)` view and expresses its inner coordinates according to the tiled MMA's A-operand decomposition. The outer `(RestM,RestK,RestL)` coordinates are preserved, while the inner tile becomes `(MMA, MMA_M, MMA_SFK)`. `thr_mma` is not a tensor containing SFA data; it supplies the coordinate mapping defined by the tiled MMA. `partition_A` can be applied to SFA because SFA has first been given the same logical `(M,K)` coordinate space as A.

For `bM=128` and `bK=256`, with a UMMA K extent of `64`, there is one MMA position across the CTA's M tile and four successive MMA positions along K. Those four K positions correspond to the four physical `128×4` SF tiles described above. Again, `partition_A` only changes how the existing GMEM tensor is indexed; it does not move any data.

Before calling `tma_partition`, `cute.group_modes(..., 0, 3)` bundles the MMA-oriented inner modes `(MMA, MMA_M, MMA_SFK)` into a **single hierarchical leading mode**. Conceptually, the transformation is `(MMA, MMA_M, MMA_SFK, RestM, RestK, RestL) → ((MMA, MMA_M, MMA_SFK), RestM, RestK, RestL)`. This grouping is needed because `tma_partition` expects the copy domain to be presented as one leading `TMATile`-like mode followed by the remaining outer modes. `group_modes` does not move or reorder data; it only changes the hierarchy of the tensor view.

```py
# ((atom_v, rest_v), RestM, RestK, RestL)
tAsSFA, tAgSFA = cute.nvgpu.cpasync.tma_partition(
    tma_atom_sfa,
    block_in_cluster_coord_vmnk[2],
    sfa_cta_layout,
    cute.group_modes(sSFA, 0, 3),
    cute.group_modes(tCgSFA, 0, 3),
)
```

`tAsSFA, tAgSFA = cute.nvgpu.cpasync.tma_partition(...)` repartitions the grouped MMA-oriented copy domain according to the TMA copy geometry. `tma_atom_sfa` supplies the TMA copy operation that was constructed earlier from the SFA GMEM tensor, the corresponding SMEM layout, the MMA tiler, and the cluster configuration.

`sfa_cta_layout` describes how CTAs participate in the A/SFA TMA mapping within the cluster. `block_in_cluster_coord_vmnk[2]` supplies this CTA's relevant cluster coordinate—in this kernel, its **N-coordinate**. An earlier interpretation incorrectly identified this as the K-coordinate. That was a mistake: the `vmnk` ordering makes index `2` the N mode. This N-coordinate is used because A and SFA are independent of the output N tile and can therefore be multicast across CTAs that differ in N; **the successive K tiles remain represented separately by `RestK`**.

Conceptually, the inner domain changes from **`(MMA, MMA_M, MMA_K)` → one grouped copy domain → `(atom_v, rest_v)`**. `atom_v` and `rest_v` are not renamed MMA modes; they are a new decomposition of the same grouped data domain according to the TMA copy geometry. `atom_v` corresponds to the value domain covered by the TMA atom, while `rest_v` represents any repetitions needed to cover the remainder of that grouped domain.

The resulting GMEM source view `tAgSFA` has shape `((atom_v, rest_v), RestM, RestK, RestL)`, while the corresponding SMEM destination view `tAsSFA` has shape `((atom_v, rest_v), STAGE)`. `tma_partition` only constructs these source and destination views; the scale-factor values are not transferred until the later `cute.copy`.

```py
tAsSFA = cute.filter_zeros(tAsSFA)
tAgSFA = cute.filter_zeros(tAgSFA)
```

`tAsSFA = cute.filter_zeros(tAsSFA)` and `tAgSFA = cute.filter_zeros(tAgSFA)` remove the zero-stride **aliases** that were necessary while SFA was represented in A's logical `(M,K)` coordinate space. In the block16 K layout `(16,4):(0,1)`, the extent-16 mode has stride `0`, meaning that 16 logical K positions all refer to the same physical SF address. Those aliases allowed `partition_A` to reason about SFA using the same MMA decomposition as A, but they are unnecessary for the actual physical copy. `filter_zeros` therefore collapses away those redundant coordinates so that TMA copies each distinct SF only once. It does not remove scale factors whose numerical value happens to be zero.

After these calls, `tAgSFA` is the filtered TMA-ready view of the distinct SFA values in GMEM, and `tAsSFA` is the corresponding filtered destination view in SMEM. The source and destination still match one another; the only thing removed is the logical stride-zero replication. At this point no SFA data has moved yet.

```py
# after assignment of worktiles:
# ((atom_v, rest_v), RestK)
tAgSFA_slice = tAgSFA[
    (None, mma_tile_coord_mnl[0], None, mma_tile_coord_mnl[2])
]
```

After the persistent scheduler assigns the CTA a concrete work tile, `tAgSFA_slice = tAgSFA[(None, mma_tile_coord_mnl[0], None, mma_tile_coord_mnl[2])]` narrows the already TMA-partitioned GMEM SFA view to that work tile.

Before this slice, `tAgSFA` has shape `((atom_v, rest_v), RestM, RestK, RestL)`, so it still describes SFA data for **all CTA tiles in M, all K tiles, and all L/batch tiles**, but already arranged in the geometry required by TMA. The first `None` preserves the `((atom_v, rest_v))` transfer modes, `mma_tile_coord_mnl[0]` selects the scheduler-assigned M tile, the second `None` deliberately leaves `RestK` unsliced, and `mma_tile_coord_mnl[2]` selects the assigned L/batch tile.

The resulting shape is `((atom_v, rest_v), RestK)`. Thus `tAgSFA_slice` contains the SFA data for **this M/L work tile together with all of its successive K chunks**. The mainloop will later index `RestK` to select one K tile at a time as it progresses through the K dimension. As before, this slicing only creates a narrower GMEM view; it does not move any data.

```py
cute.copy(
    tma_atom_sfa,
    tAgSFA_slice[(None, ab_producer_state.count)],
    tAsSFA[(None, ab_producer_state.index)],
    ...
)
```

Finally, `cute.copy(tma_atom_sfa, tAgSFA_slice[(None, ab_producer_state.count)], tAsSFA[(None, ab_producer_state.index)], ...)` performs the actual SFA transfer from GMEM to SMEM. At this point, the persistent scheduler has already assigned the CTA its M/L work tile, while `tAgSFA_slice` still retains all successive `RestK` tiles needed by the mainloop.

`ab_producer_state.count` selects the **current K tile** from the `RestK` sequence associated with the scheduler-assigned M/L work tile, while `ab_producer_state.index` selects the **SMEM pipeline stage** into which that tile is written. The two fields therefore track different quantities: `count` advances through the remaining K tiles of the mainloop, whereas `index` advances through the finite set of SMEM stages and wraps when those stages are reused.

`ab_producer_state` combines the two pieces of bookkeeping needed by the multistage producer mainloop: **which logical K tile is being produced** and **which physical SMEM stage will receive it**. In the earlier C++ formulation, these roles were typically tracked separately by a K-loop counter and a circular write-stage variable such as `smem_pipe_write`. Here they are carried together in one `PipelineState`. After `reset_count()` at the start of a work tile, each call to `advance()` increments `count`, which tracks logical progress through the `RestK` tiles, while `index` advances through the finite SMEM stage ring and wraps when the circular buffer is reused. The pipeline state also maintains the phase needed to distinguish successive uses of the same stage after wraparound. Thus, for the SFA TMA load, `count` selects **which K tile** to copy and `index` selects **which SMEM stage** to copy it into.

`tma_atom_sfa` is the **TMA copy atom for SFA**. It describes the TMA copy operation later used by `cute.copy` to transfer the selected scale-factor tile from GMEM into the selected SMEM pipeline stage. Its transfer geometry is established when the TMA object is constructed from the SFA GMEM tensor, the corresponding SMEM layout, the MMA tiler, and the cluster configuration, so its exact dimensions generally do not need to be memorized independently.

The compute-side counterpart is `tiled_mma`, created in this file by `sm100_utils.make_blockscaled_trivial_tiled_mma(...)`. It describes the block-scaled `tcgen05.mma` geometry used by the kernel. For the NVFP4 path, the underlying UMMA instruction has `atom_K = 64`; with block16 scaling, that K=64 extent requires four scale factors per A row and per B column.

```py
# MXF8
# sfa_smem_layout_staged:
# (((sf_tile_M, rest_atom_M), (sf_vec_K, rest_atom_K)), MMA_M, MMA_K, STAGE)
((((32,4),1),(32,1)),1,4,4):((((16,4),0),(0,0)),0,1,512)

# sfb_smem_layout_staged:
# (((sf_tile_N, rest_atom_N), (sf_vec_K, rest_atom_K)), MMA_N, MMA_K, STAGE)
((((32,4),2),(32,1)),1,4,4):((((16,4),512),(0,0)),0,1,1024)
```

The M layout `(32,4):(16,4)` represents the 128 scale-factor rows as four interleaved groups of 32 rows. The stride `4` moves to the corresponding row in the **next 32-row group**. Thus `M0 → M32 → M64 → M96` corresponds to byte offsets `0 → 4 → 8 → 12`. The stride `16` moves to the **next row position** within this interleaved arrangement. Thus `M0 → M1` moves from byte offset `0` to byte offset `16`; similarly, `M32 → M33` moves from `4` to `20`. The physical ordering is therefore interleaved rather than simply `M0, M1, M2, ...`.

The K layout `(32,1):(0,0)` describes the scale-factor aliasing within one MXF8 MMA atom. A single MXF8 scale factor applies to 32 consecutive A values in the K direction. Consequently, the 32 logical K positions all refer to the **same physical scale-factor byte**. The stride for that extent-32 mode is therefore `0`: moving logically from `K0` to `K1`, through to `K31`, does not move the physical address. These are 32 logical aliases of one stored scale factor, not 32 separately stored scale factors.

The trailing extent `1` in `(32,1):(0,0)` simply says there is only one distinct scale factor within the K extent of this particular MXF8 MMA atom. The separate `MMA_K = 4:1` mode handles repetition across four K=32 MMA atoms. Its stride `1` means moving to the next MMA atom moves one byte to the next distinct scale factor. Thus, within an MMA atom the 32 K values alias one SF through stride `0`, while moving to the next MMA atom selects the next SF through stride `1`.

```py
# NVF4
# sfa_smem_layout_staged:
# (((sf_tile_M, rest_atom_M), (sf_vec_K, rest_atom_K)), MMA_M, MMA_K, STAGE)
((((32,4),1),(16,4)),1,4,3):((((16,4),0),(0,1)),0,512,2048)

# sfb_smem_layout_staged:
# (((sf_tile_N, rest_atom_N), (sf_vec_K, rest_atom_K)), MMA_N, MMA_K, STAGE)
((((32,4),2),(16,4)),1,4,3):((((16,4),2048),(0,1)),0,512,4096)
```

The M-side scale-factor tile `sf_tile_M = (32,4):(16,4)` describes the 128 SFA rows associated with one MMA's M extent. It factors those rows into four interleaved groups of 32. The stride `4` moves to the corresponding row in the next 32-row group, so `M0 → M32 → M64 → M96` occurs at byte offsets `0 → 4 → 8 → 12`. The stride `16` moves to the next row position, so `M0 → M1` moves from offset `0` to offset `16`. In this configuration `rest_atom_M = 1` and `MMA_M = 1`, so this 128-row SF tile also spans the full CTA M tile.

The K-side decomposition within one MMA atom is `(sf_vec_K, rest_atom_K) = (16,4):(0,1)`. Here `sf_vec_K = 16` is the block-scaling extent: one SF applies to 16 consecutive K values, so this mode has stride `0` because those 16 logical K positions alias the same stored SF. `rest_atom_K = 4` counts the four such scale-factor blocks required to span the MMA atom's `atom_K = 64`, with stride `1` selecting `SF0 → SF1 → SF2 → SF3`. Thus `K0–15 → SF0`, `K16–31 → SF1`, `K32–47 → SF2`, and `K48–63 → SF3`.

The M-side SF tile and the within-atom K decomposition combine so that the four SFs required by one row of one K=64 MMA occupy four adjacent bytes. `M0` therefore occupies offsets `0–3`; the M-group stride `4` places `M32`, `M64`, and `M96` at `4–7`, `8–11`, and `12–15`; and the M-row-position stride `16` then places `M1` at `16–19`.

The separate `MMA_K = 4:512` mode operates **one level above `atom_K`**. `rest_atom_K = 4` described the four block16 SFs *inside one K=64 MMA atom*; `MMA_K = 4` describes four complete K=64 MMA atoms across the mainloop K tile. For NVF4, the GMEM SF representation and corresponding SMEM layout group the complete `128 × 4 = 512` SF bytes required by one MMA into one interleaved 512-byte tile. Advancing `MMA_K` therefore moves 512 bytes to the SF tile for the next K=64 MMA atom.

This contrasts with MXF8. There, one K=32 MMA atom needs only one SF per M row, so the four byte positions of the 32-bit SF word can hold SFs from four successive `MMA_K` atoms; consequently `MMA_K` can have stride `1`. For NVF4, those four byte positions are already the four block16 SFs belonging to the **same** K=64 MMA atom. Under the chosen GMEM/SMEM organization, the next MMA therefore begins in the next 512-byte SF tile rather than in the next byte.

Finally, `STAGE = 3:2048` is outside the MMA geometry entirely. There are four `MMA_K` positions per mainloop tile, each occupying 512 SF bytes, so one complete SFA pipeline stage occupies `4 × 512 = 2048` bytes. The extent `3` means three SMEM pipeline stages, separated by a stride of `2048`.

**Terminology**

**`sf_tile_M` for `(32,4)`, `sf_vec_K` for the block16 extent, `rest_atom_K` for the four SF blocks inside one `atom_K=64`, and `MMA_K` for repetition of whole MMA atoms along the mainloop K tile**

```py
# block32
# sfa_smem_layout_staged:
# (((sf_tile_M, rest_atom_M), (sf_vec_K, rest_atom_K)), MMA_M, MMA_K, STAGE)
((((32,4),1),(32,2)),1,(2,2),4):((((16,4),0),(0,1)),0,(2,512),1024)

# sfb_smem_layout_staged:
# (((sf_tile_N, rest_atom_N), (sf_vec_K, rest_atom_K)), MMA_N, MMA_K, STAGE)
((((32,4),2),(32,2)),1,(2,2),4):((((16,4),1024),(0,1)),0,(2,512),2048)
```

tbc

:::{admonition} Question
:class: question

If a CTA uses a 3-stage SMEM pipeline, but the number of `bK` mainloop iterations for one `bM × bN` output tile is only around 3–4, how useful is the pipeline? Can a persistent CTA compensate by moving on to another `bM × bN` work tile and overlapping the next tile’s loads with the previous tile’s final MMA work, or are the pipeline stages normally used only to overlap `bK` iterations within the current output tile?
:::

The ordinary mainloop pipeline overlaps different `bK` iterations belonging to the **same** `bM × bN` output tile. A 3-stage pipeline is most useful when `K/bK` is substantially larger than 3, because the kernel then spends most of its time in a steady state where one stage is being consumed while later stages are being filled. If there are only about 3–4 `bK` iterations, much of the execution consists of filling and draining the pipeline, so the benefit of three stages is limited.

A persistent CTA may later receive another `bM × bN` work tile, but persistence by itself does not imply that the mainloop pipeline overlaps the two output tiles. Normally, the CTA finishes the reduction and accumulator work for the current tile, then reuses the same SMEM buffers for the next tile. Overlapping the final `bK` iterations of one output tile with the initial loads of the next would require an explicit **cross-work-tile pipelining** design; it is not automatically provided by either the `STAGE` pipeline or the persistent scheduler.

```py
# Accumulator TMEM tensor
acc_tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
# (MMA, MMA_M, MMA_N, STAGE)
# ((128,256),1,1,1):((65536,1),0,0,0)
tCtAcc_base = cute.make_tensor(acc_tmem_ptr, tCtAcc_fake.layout)

# SFA TMEM tensor
sfa_tmem_ptr = cute.recast_ptr(
    acc_tmem_ptr + tcgen05.find_tmem_tensor_col_offset(tCtAcc_base),
    dtype=self.sf_dtype,
)
tCtSFA_layout = blockscaled_utils.make_tmem_layout_sfa(
    tiled_mma,
    self.mma_tiler,
    self.sf_vec_size,
    cute.slice_(sfa_smem_layout_staged, (None, None, None, 0)),
)
tCtSFA = cute.make_tensor(sfa_tmem_ptr, tCtSFA_layout)
# Construction of tCtSFB is similar
```

## mxf8 GEMM with 128×256 tile size

```py
# mxf8 GEMM with 128×256 tile size

# tCtSFA:
# (((atom_M, multicast_M), (sf_vec_K, rest_atom_K)), MMA_M, MMA_K)
((((32,4),4),(32,1)),1,4):((((262144,4),8388608),(0,0)),0,1)
# tCtSFB:
# (((atom_N, multicast_N), (sf_vec_K, rest_atom_K)), MMA_N, MMA_K)
((((32,8),4),(32,1)),1,4):((((262144,4),8388608),(0,0)),0,1)
```

```text
# TMEM layout for mxf8 GEMM with 128×256 tile size
  Tiled Copy
  Tiler MN:        (512:1,1:0,4:1)
  TV Layout tiled: (1,(32,(4,4),4)):(0,(1,(512,32),128))
Copy Atom
  ThrID:           1:0
  TV Layout Src:   (1,(4,128,4)):(0,(1,4,0))
  TV Layout Dst:   (1,2048):(0,1)
  Value type:      f8E8M0FNU
```

For `tCtSFA`, `((((32,4),4),(32,1)),1,4):((((262144,4),8388608),(0,0)),0,1)`, the familiar `(32,4)` M decomposition is now expressed in **TMEM coordinates**. The important new number is the lane stride `262144`.

In TMEM, neighboring lanes are encoded `2^16 = 65536` apart. Because the scale factors are byte-sized, CUTLASS adds two low bits to address the four bytes within each 32-bit TMEM cell. The byte-granular lane stride therefore becomes `4 × 65536 = 262144`. Thus `32:262144` means: stay at the same TMEM column and byte position, but move to the next physical TMEM lane. The accompanying `4:4` moves across the four TMEM columns needed to represent the 128 M rows.

The K-side `(32,1):(0,0)` represents one MXF8 MMA atom with `atom_K = 32`: all 32 logical K positions alias the same SF, so the stride is `0`, and `rest_atom_K = 1` because there is only one distinct SF per MMA atom. The CTA has `bK = 128 = 4 × 32`, so `MMA_K = 4:1` selects the four successive MMA atoms. Each uses one byte, allowing the four `MMA_K` scale factors to occupy the four byte positions of the same 32-bit TMEM cell.

The remaining mode, `multicast_M = 4:8388608`, duplicates this 32-lane SFA layout across all four TMEM lane partitions. Since one partition spans 32 lanes, the stride to the corresponding location in the next partition is `32 × 262144 = 8388608`. This is the `tcgen05.cp ... .multicast::warpx4` replication, not TMA multicast.

So the compact picture is: `(32,4)` maps the 128 M rows onto 32 TMEM lanes × 4 columns; `(32,1):(0,0)` aliases one SF across the K=32 MMA atom; `MMA_K = 4:1` packs the four K=32 MMA steps into the four bytes of each TMEM cell; and `multicast_M = 4:8388608` replicates that layout across the four 32-lane TMEM partitions.

:::{admonition} Question
:class: question

Why does the NVFP4 M stride change from `16` in GMEM/SMEM to `262144` in TMEM?
:::

In GMEM/SMEM, `(32,4):(16,4)` is a compact byte layout. Four SF bytes are stored per row, so `M0 → M32 → M64 → M96` advances by `4` bytes, and after those four interleaved groups, `M0 → M1` advances by `16` bytes.

In TMEM, the same logical M structure is mapped onto hardware `(lane, column)` coordinates. The four M groups still move across TMEM columns with stride `4`, but `M0 → M1` now changes the physical TMEM lane. TMEM encodes neighboring lanes `2^16 = 65536` apart, and CUTLASS's byte-granular addressing multiplies this by `4`, giving the stride `262144`.

So `16` is a compact GMEM/SMEM byte stride, while `262144` is an encoded TMEM lane stride.

:::{admonition} Question
:class: question

In the NVFP4 scale-factor layout, which parts are physically stored in GMEM and which parts are logical aliases? Specifically, what do `(32,4):(16,4)` and `(16,4):(0,1)` represent?
:::

For NVFP4, the scale-factor bytes are physically interleaved in GMEM according to the M-side layout `(32,4):(16,4)`. For one K=64 MMA atom, each M row has four stored SF bytes, and the physical order is `M0[SF0..3], M32[SF0..3], M64[SF0..3], M96[SF0..3], M1[SF0..3], ...`.

The K-side layout `(16,4):(0,1)` is partly logical. The `4:1` selects the four physically stored bytes `SF0–SF3`. The `16:0` then aliases each SF across the 16 consecutive K values that it scales. Thus the four stored bytes are viewed logically as `16 × SF0, 16 × SF1, 16 × SF2, 16 × SF3`, giving the full `atom_K = 64` extent.

So the M interleaving describes **how the SF bytes are physically arranged in GMEM**, while the zero-stride K mode describes **how each stored SF is logically broadcast over the operand values it scales**.

:::{admonition} Question
:class: question

**How are scale factors multicast into TMEM, and how are successive `bK` tiles arranged relative to the 32-lane extent?**
:::

The **scale factors themselves are multicast** from SMEM into TMEM. `tcgen05.cp` with `.multicast::warpx4` takes the SF data organized as the familiar `32 lanes × 4 columns` pattern and physically replicates that same pattern across the four 32-lane TMEM partitions.

This is why the multicast mode has **extent `4`** in the TMEM layout. Each step of this mode moves to the next 32-lane partition. With the byte-granular lane stride `262144`, the multicast stride is `32 × 262144 = 8388608`. Thus `4:8388608` means **four copies of the same SF pattern, separated by 32 TMEM lanes**.

Successive `bK`/MMA-K tiles are separate from this multicast dimension. They do **not** move the SFs to another 32-lane partition. The lane coordinate continues to represent the same 32 interleaved M-row positions, while successive K-side SF data occupies successive positions within that same 32-lane extent. Conceptually, successive `32×4` SF blocks can therefore represent successive `bK` tiles over the same 32 lanes, while the multicast mode `4:8388608` replicates the required SF organization across the four 32-lane TMEM partitions.

:::{admonition} Question
:class: question

**What are the two uses of zero-stride aliasing in the block-scaled SF layouts and the SF multicast copy?**
:::

Both cases use the same CuTe mechanism: an extent with **stride `0`** means that changing that logical coordinate does not change the physical source address, so the same SF is referenced repeatedly. They differ in what the repetition represents.

For **block scaling**, an extent such as `16:0` or `32:0` expresses that the same SF applies to a block of 16 or 32 operand values. This is logical aliasing of one SF across the values it scales.

For **TMEM multicast**, the final `4:0` in the MXF8 copy source layout `(4,128,4):(1,4,0)` expresses that the same `128×4` SFA source tile is reused for four multicast destinations. The source address does not move along this mode; the corresponding TMEM destinations are distinct.

Thus, **block16/block32 zero strides alias one SF across operand values, while the multicast zero stride aliases the same SF source across multiple TMEM destinations.**

:::{admonition} Question
:class: question

**In the MXF8 TMEM diagram, how should the original SFA `32×4` tile and the multicast region be interpreted?**
:::

For MXF8, the SFA is stored in TMEM as a **`32 lanes × 4 columns` SF tile**. The 32 lanes hold the interleaved M-row positions, while the four columns contain the SFs for the four successive `K=32` MMA atoms making up the `bK=128` tile.

With `.multicast::warpx4`, this same `32×4` SF tile must be present across **four 32-lane TMEM partitions**. The first `32×4` instance is the original SF storage shown at the top of the diagram; the multicast region below contains the **three additional `32×4` copies**, or `3×32` additional lanes.

## nvf4 GEMM with 128×256 tile size

```py
# nvf4 GEMM with 128×256 tile size

# (((atom_M, multicast_M), (sf_vec_K, rest_atom_K)), MMA_M, MMA_K)
((((32,4),4),(16,4)),1,4):((((262144,4),8388608),(0,1)),0,16)
# (((atom_N, multicast_N), (sf_vec_K, rest_atom_K)), MMA_N, MMA_K)
((((32,8),4),(16,4)),1,4):((((262144,4),8388608),(0,1)),0,32)
```

For NVF4, the lane and multicast structure is interpreted the same way as for MXF8. The `32:262144` mode walks across the 32 physical TMEM lanes, while the adjacent `4:4` for SFA or `8:4` for SFB walks across the TMEM columns associated with those lanes. The multicast mode `4:8388608` then replicates that same lane/column pattern across four 32-lane TMEM partitions, since `8388608 = 32 × 262144`.

The difference from MXF8 is on the K side. MXF8 has `(32,1):(0,0)`, so one scale factor is aliased across all 32 K elements of the MMA atom. There is no inner K-side progression, and successive `MMA_K` tiles advance with stride `1`.

NVF4 instead has `(16,4):(0,1)`, so each scale factor is aliased across 16 K elements. An NVF4 `K=64` MMA atom therefore requires four scale factors. The `4:1` mode walks through those four scale factors at consecutive TMEM byte positions.

For SFA, those four K-side scale factors are interleaved across four M-side TMEM columns. One MMA K-tile therefore occupies `4 × 4 = 16` byte-address positions, so successive `MMA_K` tiles have stride `16`.

For SFB, there are eight N-side TMEM columns, so one MMA K-tile occupies `8 × 4 = 32` byte-address positions. Successive `MMA_K` tiles therefore have stride `32`.

For NVF4, the SFA and SFB layout uses the same 32-lane TMEM organization as before, but each `K=64` MMA atom needs four scale factors per lane because each SF covers only 16 K elements. Those four SFs are represented by the K-side `(16,4):(0,1)` mode: `16:0` aliases one SF across 16 K elements, while `4:1` moves through the four byte-sized SFs for that MMA atom.

The `4` written above each SFA or SFB block in the diagram refers to **four physical TMEM columns**. For SFA, the 128 M positions are distributed across 32 TMEM lanes and four interleaved columns, so SFA occupies `32 lanes × 4 columns`. The M-side `4:4` moves between those four physical columns, while the K-side `4:1` moves between the four SF bytes within each cell.

This is why the diagram shows **4 columns** for SFA rather than 16. The value `16` only appears when the same footprint is viewed in byte-address coordinates: four physical TMEM columns × four bytes per cell gives a 16-byte span. That is why successive SFA `MMA_K` atoms have stride `16`.

SFB follows the same rule. The 256-wide N dimension is split into two 128-wide regions, each requiring four TMEM columns, so SFB uses `4 + 4 = 8` physical columns per MMA atom. Since each of those columns again contains four SF bytes, the corresponding byte-address span is `8 × 4 = 32`, giving the SFB `MMA_K` stride of `32`.

So one NVF4 MMA atom occupies **4 SFA columns + 8 SFB columns = 12 physical TMEM columns**. In the diagram, the first 12 columns hold the scale factors for MMA atom 0, while the remaining 36 columns hold the scale factors for MMA atoms 1–3, giving `12 + 36 = 48` total physical columns for the full `bK=256` tile.

With `.multicast::warpx4`, this same 32-lane SF organization is replicated across **four 32-lane TMEM partitions**. The first 32-lane region is the original SF storage shown at the top of the diagram, while the multicast region below contains the **three additional copies**, or `3×32` additional lanes. The multicast dimension replicates the complete SF layout; it does not advance K.

:::{admonition} Question
:class: question

What data exists in GMEM when `dense_blockscaled_gemm_persistent.py` launches the GEMM, and how are the scale factors stored?
:::

At launch, **A, B, reordered SFA, reordered SFB, and the output C allocation reside in GMEM**. A and B are stored according to their selected datatype and matrix layout; in FP4 cases, two 4-bit operand values are packed into one byte.

Before launch, the logical scale-factor tensors are passed through `create_and_reorder_scale_factor_tensor(...)`, which **physically rearranges** their values into the blocked/interleaved representation expected by the kernel. The resulting `sfa_reordered` and `sfb_reordered` are the scale-factor GMEM allocations actually supplied to the GEMM.

This GMEM interleaving should not be confused with the eventual TMEM layout. **GMEM remains a linear, byte-addressed memory space with no concept of TMEM lanes or columns.** The scale-factor bytes are simply stored in an order chosen to support the later GMEM→SMEM→TMEM data path.

Later CuTe operations such as `make_tensor`, `local_tile`, `partition_A`, and `filter_zeros` change the **coordinate view** of this existing storage; they do not perform the original physical scale-factor interleaving.

:::{admonition} Question
:class: question

How are SFA/SFB prepared, exposed as GMEM pointers, and passed to the kernel?
:::

`sfa` and `sfb` are PyTorch tensors containing the logical scale-factor data, with shapes approximately `(M, ceil(K / sf_vec_size), L)` and `(N, ceil(K / sf_vec_size), L)`. The calls `sfa_reordered = create_and_reorder_scale_factor_tensor(...)` and `sfb_reordered = ...` create new tensors whose scale-factor values are **physically rearranged into the blocked/interleaved format expected in GMEM by the kernel**. Thus `sfa_reordered` and `sfb_reordered` contain the same logical scale-factor information, but in the physical storage order required for the GEMM.

The host then calls `construct_cute_pointers(a, b, sfa_reordered, sfb_reordered, c, ...)`. For SFA, `sfa_reordered.data_ptr()` gives the CUDA device address of the reordered GMEM allocation, and `make_ptr(sf_dtype, ..., cute.AddressSpace.gmem, assumed_align=32)` wraps that address as the typed CuTe pointer `sfa_ptr`. The same process creates `a_ptr`, `b_ptr`, `sfb_ptr`, and `c_ptr`.

These pointers are passed to `compiled_gemm(...)`. Inside `__call__`, `cute.make_tensor(ptr, layout)` places tensor coordinates over each existing GMEM allocation. **The physical SFA/SFB reordering happens before kernel launch; `make_ptr(...)` and `cute.make_tensor(...)` only expose that existing storage through typed pointers and tensor coordinate views.**

```py
for k_tile in range(k_tile_cnt):
    if is_leader_cta:
        # Conditionally wait for AB buffer full
        ab_pipeline.consumer_wait(
            ab_consumer_state, peek_ab_full_status
        )
        # Copy SFA/SFB from smem to tmem
        s2t_stage_coord = (
            None,
            None,
            None,
            None,
            ab_consumer_state.index,
        )
        tCsSFA_compact_s2t_staged = tCsSFA_compact_s2t[s2t_stage_coord]
        tCsSFB_compact_s2t_staged = tCsSFB_compact_s2t[s2t_stage_coord]
        cute.copy(
            tiled_copy_s2t_sfa,
            tCsSFA_compact_s2t_staged,
            tCtSFA_compact_s2t,
        )
        cute.copy(
            tiled_copy_s2t_sfb,
            tCsSFB_compact_s2t_staged,
            tCtSFB_compact_s2t,
        )
        # tCtAcc += (tCrA * tCrSFA) @ (tCrB * tCrSFB)
        num_kblocks = cute.size(tCrA, mode=[2])
        for kblock_idx in cutlass.range(num_kblocks, unroll_full=True):
            kblock_coord = (
                None,
                None,
                kblock_idx,
                ab_consumer_state.index,
            )
            # Set SFA/SFB tensor to tiled_mma
            sf_kblock_coord = (None, None, kblock_idx)
            tiled_mma.set(
                tcgen05.Field.SFA,
                tCtSFA[sf_kblock_coord].iterator,
            )
            tiled_mma.set(
                tcgen05.Field.SFB,
                tCtSFB_mma[sf_kblock_coord].iterator,
            )
            cute.gemm(
                tiled_mma,
                tCtAcc,
                tCrA[kblock_coord],
                tCrB[kblock_coord],
                tCtAcc,
            )
            # Enable accumulate on tCtAcc after first kblock
            tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
        # Async arrive AB buffer empty
```

:::{admonition} Question
:class: question

**What is `tCrA` in the Blackwell mainloop, and what happens when the kernel evaluates `tCrA[kblock_coord]`?**
:::

`tCrA` is the **MMA-facing view of the current A tile already resident in SMEM**. It is created from `sA` with `tCrA = tiled_mma.make_fragment_A(sA)` and has shape `(MMA, MMA_M, MMA_K, STAGE)`. Creating `tCrA` does **not** copy A anywhere; it gives the same underlying SMEM A data a coordinate decomposition suitable for `tcgen05.mma`.

At a given outer `k_tile` iteration, one SMEM pipeline stage contains the current `bM × bK` A tile. `tCrA` represents that whole staged tile in MMA coordinates. The code then forms `kblock_coord = (None, None, kblock_idx, ab_consumer_state.index)`. Indexing `tCrA[kblock_coord]` fixes the current `MMA_K` block and the current SMEM `STAGE`, leaving the `(MMA, MMA_M)` portion needed by one UMMA operation.

For example, if `bK = 256` and `atom_K = 64`, `MMA_K` has four positions. Successive `kblock_idx` values select the four K=64 portions of the current `bM × 256` SMEM tile. These are views only; no A values move when `tCrA` is created or indexed. The later `cute.gemm(...)` causes `tcgen05.mma` to consume A directly from SMEM through that selected view.

:::{admonition} Question
:class: question

**What are `tCsA` and `tCsSFA`, and why does the SFA path acquire extra names such as `compact`, `s2t`, and `staged` while the A path ultimately uses `tCrA`?**
:::

`tCsA` and `tCsSFA` are both **views of data in SMEM**. By this point, TMA has already brought the current CTA mainloop tile from GMEM into a reusable SMEM pipeline stage. Thus they do not represent the full problem-wide A or SFA tensors; they concern the current staged tile.

For A, the current SMEM stage contains roughly the CTA's `bM × bK` A tile. The kernel constructs the MMA-facing view `tCrA` from this same SMEM storage. `tCrA` has shape `(MMA, MMA_M, MMA_K, STAGE)`. This is only a change in coordinates: **A is not copied from `tCsA` into `tCrA`**. Later, `tCrA[kblock_coord]` selects one `MMA_K` portion and the current `STAGE`, and `tcgen05.mma` reads the corresponding A data directly from SMEM.

`tCsSFA` is likewise a **view of the SFA tile already staged in SMEM**, but scale factors have an additional requirement: `tcgen05.mma` expects SFA/SFB in **TMEM**, so SFA needs an explicit SMEM→TMEM copy that A does not need. The kernel therefore derives additional views of the same SMEM SFA bytes.

First, `tCsSFA_compact` is a compact view in which the stride-zero/broadcast aliases of the scale-factor layout have been filtered out. This does not remove numerical zero values and does not move data; it leaves the uniquely stored SF elements that actually need to be copied.

Next, `tCsSFA_compact_s2t` partitions those same SMEM elements according to the geometry required by the `tcgen05.cp` SMEM→TMEM copy. Its shape is approximately `((ATOM_V, REST_V), Rest_Tiler, MMA_M, MMA_K, STAGE)`. The new `ATOM_V`, `REST_V`, and `Rest_Tiler` modes describe **how the copy instruction tiles the physical SF values**; they do not represent a new allocation or a new set of scale factors.

Finally, `tCsSFA_compact_s2t_staged` is obtained by fixing the final `STAGE` coordinate to `ab_consumer_state.index`. It is therefore the S2T-copy view of **the current SMEM pipeline stage only**. Again, indexing the stage does not move anything. The actual movement occurs only when `cute.copy(tiled_copy_s2t_sfa, tCsSFA_compact_s2t_staged, tCtSFA_compact_s2t)` executes, which copies those scale factors from SMEM into TMEM.

So the key contrast is: **A stays in SMEM and is merely re-viewed as `tCrA` for MMA, whereas SFA starts in SMEM but must be compacted and partitioned into an S2T copy view before an explicit `tcgen05.cp` transfers it into TMEM.**

:::{admonition} Question
:class: question

**Why do some CuTe tensor views use names such as `MMA`, `MMA_M`, and `MMA_K`, while others use names such as `ATOM_V`, `REST_V`, and `Rest_Tiler`?**
:::

They are coordinate decompositions associated with **different operations**.

For compute operations such as `tcgen05.mma`, CuTe commonly expresses the tensor in **MMA-oriented coordinates**, such as `MMA`, `MMA_M`, and `MMA_K`. These modes describe how the matrix-multiply-accumulate operation consumes the operand. For example, `MMA_K` identifies the successive K-depth portions consumed by individual UMMA operations.

For data-movement operations such as the `tcgen05.cp` SMEM→TMEM copy, CuTe instead partitions the tensor according to the **copy atom and its tiling**. This produces modes such as `ATOM_V`, `REST_V`, and `Rest_Tiler`. `ATOM_V` describes the portion handled by one copy atom, while the `REST` modes describe the repetitions needed for that copy operation to cover the tensor.

Therefore, the same underlying data can be given different coordinate decompositions depending on which operation is about to use it. An MMA-oriented view describes **how the data is consumed for computation**, whereas a copy-oriented view describes **how the data is moved**. Constructing these different views does not itself move the underlying data.

:::{admonition} Question
:class: question

**What does `tiled_mma.set(tcgen05.Field.SFA/SFB, ptr)` change, and why is there a special `tCtSFB_mma` view?**
:::

It does **not** change the orientation, shape, or decomposition of the MMA atoms. `tcgen05.Field.SFA` and `Field.SFB` are enum selectors saying **which runtime MMA pointer field to update**, and `.iterator` supplies the TMEM address to put into that field. The MMA atom/layout was already established by `tiled_mma`.

SFB needs `tCtSFB_mma` because for special N sizes such as 64/192, SFB is packed/shared in TMEM such that some work tiles must **shift the SFB base address** to the correct portion before MMA consumes it. Thus `tCtSFB_mma` is the MMA-facing view/address of the same SFB data; it does not repack or move the data.

:::{admonition} Question
:class: question

**What does it mean that each CTA in a 2-CTA UMMA pair has a “distinct half of SFA”?**
:::

The “half” is relative to the **pair-wide SFA tile**. CTA0 holds the full SFA tile needed for its half of M, while CTA1 holds the full SFA tile needed for the other half of M. So each CTA has its complete CTA-local SFA data; the two CTA-local tiles together make the full pair-wide SFA tile.

:::{admonition} Question
:class: question

**Why does CUTLASS construct a fake `tiled_mma_sfb` for the B scale factors, and why does this make the `bN=192` SFB layout match the `bN=256` case?**
:::

PTX ISA 9.3 defines the block-scaled `tcgen05.mma` `scale_B` Tensor Memory layout in 128-wide N regions. CUTLASS therefore constructs an auxiliary fake MMA tile, `tiled_mma_sfb`, specifically for SFB layout and copy generation, rounding its N extent up to the next multiple of 128. This produces an SFB organization compatible with the required SMEM→TMEM `tcgen05.cp` transfer and Tensor Memory layout. Consequently, `bN=192` and `bN=256` use the same SFB `g2s` transfer size, per-stage shared-memory allocation, and `s2t` transfer size.

The B operand itself remains 192 columns wide, so its per-stage shared-memory footprint is smaller. Because the mainloop depth is limited by how many complete `A + B + SFA + SFB` stage buffers fit in the CTA’s shared-memory allocation, the reduced B footprint permits an additional pipeline stage.
