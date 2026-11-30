<!--
The pinned LiteParse engine's own Markdown for the ruled-table page, recorded
with `lit parse table.png --format markdown` (LiteParse 44ceb6ab, ONNX Runtime
CPU) at the time of the ablation. The page itself is rendered by
`make_table.py` (deterministic; only the font varies by machine) and is not
committed. The odd cells (`N` for a `2`, `1 1`) are the engine's reads of that
rendering's glyphs; re-rendering with a different font can change them, which is
why the e2e test checks the table structure and the unambiguous words. Kept as
the layer-2 target: the ablation in ../../layout-plan.md §8 reproduces this
table's structure (4 rows x 3 columns, header row) from OCR units alone, with
the projection signals set to None.
-->
| Item | Qty | Price |
|---|---|---|
| Coffee | N | 12.50 |
| Bread | 1 | 4.20 |
| Oil | 1 1 | 8.90 |
