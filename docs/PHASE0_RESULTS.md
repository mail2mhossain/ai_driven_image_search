# Smriti — Phase 0 results

Started 2026-12-07. Machine: RTX 3050 Ti Laptop (4 GB), i7-11800H, 32 GB RAM, Windows 11.
This file records what was measured. Anything not listed here is still unmeasured.

Status: **part A done, apart from real iPhone HEIC files.** Done: runtime, DINOv2, RF-DETR Small, SigLIP 2 B/16 (image and
text towers), Florence-2-base (caption, text reading, grounding), Bengali keyword search, the
350,000-item index, the Tauri window. BGE-M3, the Florence-2 decoder variants and SigLIP 2 So400m (both towers) are done too. HEIC decoding,
photo decoding, load times and idle CPU timings are done as well. **Part A is complete except for
one thing: real iPhone HEIC files.** Part B is not started.

## Caveats on the numbers below

- All timings are model time only (no image decode or preprocessing), on one test image.
- The first timings were taken while other programs were compiling on all cores. The DirectML
  figures in the tables are from that run; repeated on a quieter machine, DINOv2 FP16 at 224 px
  took 7.2 ms (139 images per second). CPU timings were repeated on an idle machine; use the
  table "CPU timings on an idle machine" near the end, not the CPU figures in earlier tables.
- The test images are 48 pictures taken out of two PDF articles, not real photos.

## Setup

| Item | Result |
|---|---|
| `ort` `=2.0.0-rc.15`, features `load-dynamic`, `directml`, `api-24` | Builds and runs |
| ONNX Runtime | Microsoft's DirectML build 1.24.4, the same DLLs Dobhashi ships, copied to `third_party/onnxruntime-directml/` and loaded by full path with `ort::init_from` |
| DirectML registration | Works, with `error_on_failure()`, high-performance adapter preference, memory pattern off, sequential execution |
| Spike code | `spikes/probe` (Rust), `spikes/py` (reference and comparison scripts) |
| Python reference environment | `third_party/pyenv` (Python 3.11, CPU PyTorch, transformers, onnxruntime): installed |
| Tauri CLI | 2.13.0 installed |

## Finding 1: input shapes must be fixed for DirectML

The exported models declare every input dimension as dynamic. Run that way, DirectML is barely
faster than a busy CPU. With the dimensions fixed when the session is created
(`with_dimension_override`), the same model is about 25 times faster.

| DINOv2-base, 224 px, batch 1, DirectML | ms per image |
|---|---|
| FP32, dynamic shapes | 489 |
| FP32, fixed shapes | 19.0 |
| FP16, fixed shapes | 8.6 |

Consequence for the design: every session is created with fixed shapes, so one session serves
one batch size and one input size. Batching did not help throughput (8.3 ms per image at batch
8, 9.2 at batch 16), so batch 1 or a small fixed batch is enough.

## Finding 2: DINOv2 at 518 px is ten times slower than at 224 px

| DINOv2-base, FP16, DirectML, fixed shapes | ms per image | images per second |
|---|---|---|
| 224 px, batch 1 | 8.6 | 116 |
| 224 px, batch 8 | 8.3 | 120 |
| 518 px, batch 1 | 87.2 | 11.5 |
| 518 px, batch 4 | 122.6 | 8.2 |

For a 50,000-photo folder (about 400,000 DINOv2 calls in pass 1b), by multiplication: about
1 hour at 224 px against about 10 hours at 518 px, model time only. The Python app used 518 px.
Whether 224 px loses retrieval quality has not been measured; that needs the gold set.

Peak graphics memory seen while these ran: 772 MiB (518 px, batch 4).

## Output agreement, DINOv2-base (same Rust preprocessing, one image)

| Compared with CPU FP32 | Cosine similarity | Largest difference in one value |
|---|---|---|
| DirectML FP32 | 1.000000 | 0.00000 |
| DirectML FP16 | 0.999921 | 0.00135 |

So DirectML gives the same answer as the CPU for this model, and FP16 is safe for it.

## Preprocessing parity, DINOv2-base

Rust pipeline (the `image` crate's Catmull-Rom resize, FP16 model, DirectML) against the model's
own Hugging Face image processor (PIL bicubic) with the FP32 model on the CPU, four images:

| Image | Cosine similarity |
|---|---|
| 2107 x 1371 | 0.999899 |
| 346 x 482 | 0.999492 |
| 1280 x 992 | 0.999830 |
| 2101 x 1143 | 0.999808 |

The hand-written preprocessing is close enough to the reference. Both sides ran the same ONNX
export, so this does not yet check the export against the original PyTorch weights.

## RF-DETR Small (detector), 512 px, batch 1

| Variant | Provider | Result | ms per image |
|---|---|---|---|
| FP32 | CPU | Correct (person, score 0.94) | 230 to 420 (machine busy) |
| FP32 | DirectML, fixed shapes | Correct, same boxes as CPU | 29 |
| FP16 | DirectML, fixed shapes | **Does not load** ("parameter is incorrect" in DirectML graph fusion) | n/a |
| FP16 | DirectML, dynamic shapes or graph fusion off | Loads but **wrong output** (top score 0.23, wrong box) | n/a |

Consequence: the detector ships as **FP32** (115 MB instead of 58 MB). More generally, FP16 is
decided per model, and every model and provider pair is checked against the CPU FP32 output
before it is trusted. A fast wrong answer is the failure to guard against, so the app's
first-run self-test compares a known image against stored reference outputs.

## SigLIP 2 B/16-256 (the light profile's joint model)

Image tower, one image, fixed shapes:

| Variant | Provider | ms per image | Cosine with CPU FP32 |
|---|---|---|---|
| FP32 | CPU | 179 | 1 |
| FP32 | DirectML | 20.7 | 1.000000 |
| FP16 | DirectML | 8.8 (114 images per second) | 0.999984 |
| FP16 | CPU | 299 | 0.999998 |

Text tower (FP16 file, sequence length 64):

| Provider | ms per query | Cosine with CPU |
|---|---|---|
| CPU | 90 | 1 |
| DirectML | 3.2 (8.5 s to load) | 0.999995 |

So the text tower can stay on the CPU, as planned: 90 ms per query is not noticeable.

- **Tokenizer:** the Rust `tokenizers` crate gives the same token ids as the Hugging Face
  tokenizer, for English and for Bengali (lower-cased, padded to 64 with id 0).
- **Preprocessing parity** (Rust squash to 256 x 256 with a triangle filter, against the model's
  Hugging Face processor), four images: cosine 0.99990 to 0.99999.

### Thumbnails: embed from pixels, not from the saved JPEG

Pass 1a planned to embed the 512 px thumbnail. Compared with the vector from the full image:

| Source of the pixels | Cosine with the full-image vector (3 images) |
|---|---|
| 512 px, Lanczos, lossless | 0.984 to 0.999 |
| 512 px, bilinear, lossless | 0.983 to 0.998 |
| 512 px, saved as JPEG quality 85 | 0.922 to 0.949 |
| 1024 px, saved as JPEG quality 85 | 0.997 to 0.998 |

The resize is harmless; the JPEG re-compression of a small image is what moves the vector.
Text-to-image scores moved by at most 0.02 and the top result changed for one weak query out of
six. Consequence: pass 1a decodes the photo once, and from that one decode both writes the
thumbnail file and feeds the model the resized pixels directly. The saved thumbnail is for
display only. This costs nothing extra.

### Text-to-image check, English and Bengali (6 images, small sample)

| Query | Best image | Correct? |
|---|---|---|
| a woman sitting on a rooftop | the rooftop photo (0.086; next 0.085) | Yes, by a hair |
| a science fiction movie poster with a planet | the poster (0.131; next 0.007) | Yes |
| ছাদে বসে থাকা একজন নারী (same, Bengali) | a woman in a bath (0.073); the rooftop photo scored 0.031 | **No** |
| একটি গ্রহের ছবিসহ বিজ্ঞান কল্পকাহিনির পোস্টার (same, Bengali) | the poster (0.093; next 0.033) | Yes |
| সোনার কানের দুল (gold earring, a small detail of the rooftop photo) | none stands out (all under 0.015) | No |

Six images prove nothing about quality, but the direction matches the known weakness: the B/16
model is noticeably weaker in Bengali than in English. This is the light profile. The same test
on So400m (the standard profile) is pending its download. If Bengali stays weak there too, the
planned fallback stands: translate the Bengali query to English during query understanding and
search with both.

## SigLIP 2 So400m/16-256 (the standard profile's joint model): image tower

Only the FP16 file was downloaded (856 MB), so DirectML is compared with the same file on the CPU.

| Provider | ms per image | Cosine with CPU |
|---|---|---|
| CPU, FP16 | 1,161 | 1 |
| DirectML, FP16, fixed shapes | 24.0 (41.6 images per second) | 0.999933 |

FP16 on DirectML is correct for this model. It is 2.7 times slower than B/16 (8.8 ms). On a PC
with no usable GPU it takes over a second per image, so the light profile is the only
practical one there.

Text tower (FP16 file, 1,416 MB, sequence length 64):

| Provider | ms per query | Cosine with CPU |
|---|---|---|
| CPU | 372 | 1 |
| DirectML | 10.4 | 0.999993 |

Loading the 1.4 GB text tower took 53 to 58 s in these runs (first read from disk; not yet
repeated warm). That is the wait before the first text search after the app starts, so the
app must start loading it in the background at launch, and this number needs a warm and a
cold measurement of its own.

### English and Bengali queries, So400m against B/16 (38 images)

Seven queries, each written in English and in Bengali, each aimed at one known image among
the 38 taken from the article. The number is the rank of that image (1 = top result).

| Query | So400m English | So400m Bengali | B/16 English | B/16 Bengali |
|---|---|---|---|---|
| a woman sitting on a rooftop | 1 | **33** | 3 | 27 |
| a person running in a dark alley at night | 1 | 1 | 1 | 2 |
| a science fiction movie poster with a planet | 1 | 1 | 1 | 1 |
| a woman lying in a bathtub of milk | 1 | 1 | 1 | 1 |
| a group of people in black dresses dancing | 1 | 1 | 1 | 4 |
| gold earring (a small detail) | 1 | 8 | 4 | 11 |
| a screenshot of a web page (other screenshots are in the set, so 2 to 6 is not wrong) | 3 | 6 | 2 | 5 |
| **Top result correct** | **6 of 7** | **4 of 7** | **4 of 7** | **2 of 7** |

- **So400m is better than B/16 in both languages**, so it stays the standard model.
- **Bengali is weaker than English on both.** Where Bengali was right its winning margin was
  small (for example 0.072 against 0.057), where English won by a wide one (0.191 against
  0.060). One plain Bengali query (ছাদে বসে থাকা একজন নারী) failed completely on both models.
- Consequence: searching the English version of a Bengali query as well is **needed, not
  optional**, for good Bengali results. With every default left local and rule-based there is
  no translator, so Bengali search then leans on BGE-M3 over captions (which handled these
  same scene descriptions well) and is noticeably weaker before pass 2 has run. A small local
  Bengali-to-English translation step is worth testing in part B alongside the in-app
  language model.
- 38 images and 7 queries are still a small sample. The gold set decides the final numbers.

## Pass 1 together: memory and projected time

The detector (FP32), So400m image tower (FP16) and DINOv2 (FP16) loaded at the same time used
**1,366 MiB** of graphics memory, well inside 4 GB. (They ran as three separate programs for
this check, which makes them fight for the GPU, so the timings from that run are not used.)

Projected model time for a 50,000-photo folder, by multiplying the single-model timings
(about 8 objects per photo; no file reading, decoding or database writes included):

| Step | Calls | Standard profile (So400m) | Light profile (B/16) |
|---|---|---|---|
| Pass 1a: whole-image SigLIP 2 | 50,000 | 20 min | 7 min |
| Pass 1b: detector, 29 ms | 50,000 | 24 min | 24 min |
| Pass 1b: SigLIP 2 on crops | 400,000 | 2 h 40 min | 59 min |
| Pass 1b: DINOv2 at 224 px, 8 ms, whole image and crops | 450,000 | 1 h | 1 h |
| **Pass 1 total** | | **about 4 h 25 min** | **about 2 h 30 min** |
| Pass 2: short captions (FP32 decoder) | 50,000 | about 9 h | about 9 h (7 h with the 8-bit decoder) |

Text search over whole photos is therefore available after about 20 minutes of model time,
and everything in pass 1 after about four and a half hours. Decoding 50,000 photos from disk
is extra and is not measured yet.

## Florence-2-base (captions, text reading, grounding)

Spike: `spikes/probe/src/florence.rs`. Four ONNX files (image encoder, token embedding, encoder,
decoder), a greedy decoding loop with the key/value cache and the model's no-repeat rule, all
on raw `ort`. The reference uses beam search with three beams; the spike uses greedy decoding.

**The generation loop works from Rust.** Results judged by eye against the test images:

| Task | Image | Output | Time |
|---|---|---|---|
| Caption | Woman on a rooftop | "A woman in a tan bikini sitting on a ledge." | 1.6 s |
| More detailed caption | Same | Six accurate sentences, including the gold hoop earrings and the city behind (one wrong detail: it says her eyes are closed, and she is seen from behind) | 7.6 s, 102 tokens |
| Detailed caption | Person running in a night alley | Two sentences, correct but says "walking" | 4.1 s, 49 tokens |
| Text reading | Screenshot of an English web page | The whole page text, correct apart from one doubled digit | 6.5 s, 85 tokens |
| Text reading | Poster with Chinese text | Garbage | n/a |
| Text reading | Bengali and English lines (`spikes/data/bn_text.png`) | English line correct; **the two Bengali lines came out as meaningless Devanagari** | 4.2 s |
| Grounding | "a woman. gold earring. the sun." | Correct boxes for the woman and the earring; no box for the sun, which is not visible as an object | 2.0 s |
| Grounding | "a person running. neon sign." | Correct boxes for both | 1.9 s |

Where the time goes (FP16 files, image encoder on DirectML, the rest on the CPU):

| Part | Time |
|---|---|
| Image encoder, 768 px, DirectML FP16 | 110 to 160 ms (2.7 s on the CPU) |
| Encoder, CPU | 370 to 470 ms |
| Decoder, CPU | 68 to 95 ms per token |
| Loading the four files | 4 to 11 s |

Findings:

- **The repository's FP16 merged decoder file is malformed** and ONNX Runtime 1.24 refuses to
  load it (the two branches declare outputs under names nothing produces). `spikes/py/fix_merged.py`
  repairs it by renaming 25 outputs per branch. The product must ship either a repaired file
  of its own or a different variant; it cannot download this file as it is.
- **Encoder and decoder in FP16 on DirectML give garbage text**, with no error. This is the
  second fast-and-wrong case after RF-DETR. The image encoder in FP16 on DirectML is fine (same
  caption as on the CPU).
- **Florence-2 does not read Bengali.** Confirmed; Bengali text in photos needs another route
  (part B).
- **The FP16 decoder on the CPU is the slow one; other variants are three to six times
  faster.** See the next table. The first timings above (68 to 95 ms per token) also included
  a fault of the spike itself, which copied unchanging inputs at every step; with those passed
  by reference the FP16 decoder takes about 45 ms per token.

### Decoder and encoder variants (CPU, image encoder FP16 on DirectML)

Text compared with the FP16 decoder's output on the same images. Whole-photo times include
reading the file, the image encoder, the encoder and the decoder.

| Decoder file | Size | ms per token | Short caption, whole photo | Same text as FP16 |
|---|---|---|---|---|
| FP16, repaired | 185 MB | 45 | about 0.9 s (by arithmetic) | reference |
| FP32 | 370 MB | 15 to 20 | 0.60 to 0.71 s | 10 of 11 runs identical (captions, detailed captions, text reading, boxes); one detailed caption ended differently |
| 8-bit | 93 MB | 6.5 to 11 | 0.48 to 0.52 s | Short captions and text reading identical (4 of 4); boxes within 1 unit in 1,000; detailed captions drift |
| 4-bit | 61 MB | 7 to 11 | about 0.5 s | 3 of 5 short captions identical, 2 differ by a word; text reading as good; detailed captions drift |

| Encoder file | Size | Time | Effect on text |
|---|---|---|---|
| FP16 | 82 MB | 0.2 to 0.3 s | reference |
| 8-bit | 41 MB | 0.08 to 0.11 s | One of two short captions changed a word |
| 4-bit | 28 MB | about 0.18 s | Wording drifts a little more |

- The FP32, 8-bit and 4-bit decoder files load as downloaded. Only the FP16 one is malformed.
- Thread count makes no difference to decoder speed (4, 8 or 16 threads).
- **Detailed captions invent things in every variant.** FP16 made up text for the poster; the
  8-bit and 4-bit decoders each named a film or game for a group photo. Short captions did not
  do this on these images. This supports short captions as the default and detailed ones as
  optional.
- Projected pass 2 for 50,000 photos, short captions only, by multiplication: about 9 hours
  with the FP32 decoder, about 7 hours with the 8-bit decoder, about 5.5 hours with the 8-bit
  encoder and decoder. Detailed captions (40 to 100 tokens) roughly double these.
- **The encoder and decoder do not work on DirectML in FP32 either:** the same garbage text as
  in FP16, with no error, and 25 ms per token, which is slower than FP32 on the CPU (15 to 20
  ms) and much slower than 8-bit on the CPU (7 ms). The cause was not investigated (the
  merged decoder's two branches and its empty first-step cache are the likely suspects),
  because there is nothing to gain: the CPU is faster for this part. Only the image encoder
  goes on the GPU.
- Not yet measured: beam search.

Choice for now: **FP32 decoder** as the standard (same text as the reference, no repaired file
needed), **8-bit decoder** for the light profile. The gold set in Phase 4 decides whether the
8-bit one can be the standard too.

## BGE-M3 (caption text embedding)

FP16 file, checksum verified. Dense vector = first token of the last layer, normalised, 1024-d.

| Provider | ms per text | Cosine with CPU |
|---|---|---|
| CPU | 156 to 225 (short query about 165) | 1 |
| DirectML, fixed length | 4.9 (10.7 s to load) | 0.999993 |

FP16 on DirectML is correct for this model. On the CPU a query costs about 165 ms, and
embedding 50,000 captions about 2.5 hours; on DirectML the same captions take minutes, but each
caption length would need its own fixed-shape session, so captions would be padded to a few
fixed lengths.

Bengali and English queries against five English captions written in Florence-2's style
(rooftop woman, night alley, science-fiction poster, woman in a milk bath, web-page screenshot):

| Query | Best caption (score; next) | Correct? |
|---|---|---|
| ছাদে বসে থাকা একজন নারী (a woman sitting on a roof) | rooftop (0.63; 0.54) | Yes |
| রাতে গলিতে হাঁটছে একজন মানুষ (a person walking in an alley at night) | alley (0.76; 0.43) | Yes |
| বিজ্ঞান কল্পকাহিনির পোস্টার (science-fiction poster) | poster (0.68; 0.38) | Yes |
| দুধ ভর্তি বাথটাবে শুয়ে থাকা নারী (woman lying in a bathtub of milk) | bath (0.76; 0.46) | Yes |
| সোনার কানের দুল (gold earring, one detail inside a long caption) | none stands out (0.33; 0.31) | **No** |
| ওয়েবসাইটের স্ক্রিনশট (website screenshot) | rooftop 0.47, web page 0.46 | **No**, by a hair |
| woman with gold earrings (English) | rooftop (0.63; 0.53) | Yes |
| a cat on a sofa (nothing matches) | 0.46 at most | Scores stay low, as they should |

Five captions prove little, but the picture is consistent: **BGE-M3 carries a Bengali
description of a scene to the right English caption with a wide margin**, which is where SigLIP
2 B/16 failed. It is weak when the Bengali query names one small detail of a long caption; the
English version of the same query finds it. Both points support the design: BGE-M3 over
captions is the main Bengali route once pass 2 has run, and the English version of a Bengali
query (Phase 5b) covers the detail case.

## Keyword search (SQLite FTS5) on Bengali words

SQLite 3.53, script `spikes/py/fts_bn2.py`. Five short Bengali texts, nine queries.

| Tokenizer | Result |
|---|---|
| `unicode61` (the default) | **Broken for Bengali.** It treats vowel signs and the hasanta as word breaks, so কাল, কালো, কিল and কুল all match the same three texts. |
| `unicode61 categories 'L* N* Co Mn Mc'` | Words stay whole: কাল, কালো and কুল each match only their own text, and কিল matches nothing. An inflected word needs a prefix query (সৈকত* finds সৈকতে). |
| `trigram` | Also correct, and finds a word inside a compound (বিদ্যালয় inside বিশ্ববিদ্যালয়), which the other two cannot. It indexes every three-character run, so the index is larger, and queries under three characters find nothing. |

Decision: the keyword tables use `unicode61` with the mark categories added, and Bengali query
words are sent as prefix queries. A trigram table stays an option for substring search if the
gold set shows compounds matter.

## Flat search at the size of a 50,000-photo folder

350,000 random unit vectors, exact search, top 100, 16 threads, AVX2, files memory-mapped.
Random vectors measure speed and memory only, not retrieval quality.

| Space | File size f32 | File size f16 | Query f32 | Query f16 | First query after opening (f16) |
|---|---|---|---|---|---|
| 350,000 x 1152 (SigLIP 2 So400m) | 1.61 GB | 0.81 GB | 40.3 ms | 21.5 ms | 118 ms |
| 350,000 x 768 (DINOv2, SigLIP 2 B/16) | 1.08 GB | 0.54 GB | 26.8 ms | 14.4 ms | 73 ms |

- f16 is **faster** than f32, not slower: the scan is limited by memory speed, and f16 reads half
  as much.
- f16 returned the same top result as f32 in 21 of 21 queries, and 99.8 to 100 % of the same
  top 100.
- Opening the files takes about half a second. The first-query figure was taken just after the
  files were written, so it does not include reading from a cold disk.

Decision: **f16 storage, exact flat search.** No approximate index is needed at this size.

## Tauri 2 window

`spikes/tauri-spike` (Tauri 2, no bundler, plain HTML and JavaScript): the page called a Rust
command, received 12 file paths, and loaded 11 images through the asset protocol, including one
with a Bengali file name. The twelfth path was outside the allowed folder and was refused, as
intended. The strict content-security policy did not block anything needed.

## HEIC

Spike: `spikes/heic` (Rust, the `windows` crate, the Windows Imaging Component). No codec is
shipped: Windows decodes with the HEIF Image Extension 1.2.65 and HEVC Video Extension 2.5.48
installed on this laptop.

| File | Result | Decode time |
|---|---|---|
| 12-megapixel HEIC (4032 x 3024) | Decoded correctly | 429 ms (610 ms the first time) |
| HEIC stored sideways with a rotation flag (as a phone held upright writes it) | Came out upright, 2016 x 1512, with no extra code | 172 ms |
| 12-megapixel JPEG through the same route, for comparison | Decoded correctly | 69 ms |
| JPEG with a Bengali file name | Opened and decoded | 31 ms |

- **The Windows-codec route works from Rust.** A HEIC photo costs about six times a JPEG of the
  same size to decode: 50,000 HEIC photos are about 6 hours of decoding on one thread, so
  decoding runs on several threads (not yet measured for HEIC).
- **Caveat:** the two HEIC files were made on this PC with an open-source encoder, because no
  iPhone file was available. iPhone files store the picture as a grid of tiles and often carry
  a depth map, a Live Photo link or 10-bit colour. **Real iPhone HEIC files still need to be
  tested.**
- Not tested: a PC without the extensions. The error path is in the spike (it reports which
  extension is missing), but the message has not been seen for real.

## Photo decoding and thumbnails (the CPU side of indexing)

Spike: `spikes/probe/src/decode.rs`, one 12-megapixel JPEG (4032 x 3024), one thread.

| Step | Time |
|---|---|
| Read file (already in the file cache) | 0.9 ms |
| JPEG decode (`image` crate) | 69 ms |
| Resize to 512 px, Lanczos, `image` crate | 244 ms |
| Resize to 512 px, Lanczos, `fast_image_resize` crate | 15.5 ms |
| Resize to 256 x 256 for the model, bilinear, `fast_image_resize` | 5.1 ms |
| Encode thumbnail as JPEG quality 85 (33 KB) | 5.7 ms |
| Encode thumbnail as lossless WebP (216 KB) | 2.8 ms |

- **Use `fast_image_resize`** (MIT or Apache 2.0): it is 16 times faster than the `image` crate's
  own resize, which would otherwise cost more than the decode.
- **Thumbnails are JPEG quality 85, not WebP.** The pure-Rust WebP encoder only writes lossless
  files, which are six to seven times larger (216 KB against 33 KB; about 11 GB against 1.7 GB
  for 50,000 photos). Lossy WebP would need the C library libwebp; not worth it.
- With the fast resize, the CPU work is about 95 ms per 12-megapixel JPEG on one thread: about
  80 minutes for 50,000 photos on one thread, roughly 10 to 15 minutes on eight. It runs
  beside the GPU work, so pass 1a for 50,000 JPEG photos is bounded by the GPU (20 minutes),
  not by decoding. (The spike's own eight-thread figure of 9 photos per second includes the
  slow resize and is not the number to use.)
- Not measured: reading from a cold or slow disk. See the next section.

## Model load times and the disk

The models folder for these tests is on a **USB hard disk**, not the laptop's SSD.

| Model | First load from the USB disk | Load once the file is in memory |
|---|---|---|
| SigLIP 2 So400m text tower, 1.4 GB | 45 to 58 s | 2 to 4 s |
| SigLIP 2 So400m image tower, 856 MB | 25 s (CPU) | 4 s (DirectML) |
| SigLIP 2 B/16 text tower, 565 MB | n/a | 1 s |
| DINOv2, RF-DETR, B/16 image tower | n/a | 2.5 to 4 s each (DirectML) |

- The long waits were the disk, not ONNX Runtime: the optimisation level makes no difference to
  load time once the file is cached.
- In the product the models live in the app data folder, normally on the system drive. A user
  with a hard disk as system drive waits most of a minute for the first text search, so the
  text tower starts loading in the background at launch and the search box says so.
- The same applies to photos: a 50,000-photo folder on a USB hard disk is read at the disk's
  speed, and no model speed changes that.
- **DirectML needs the full optimisation level.** The So400m text tower at optimisation level 0
  or 1 on DirectML ran without error but gave a different vector (cosine 0.982 against the CPU)
  and was slower at level 0 (46 ms against 10 ms). At level 3 it matches (0.99999). Every
  DirectML session uses level 3, and the self-test covers this.

## CPU timings on an idle machine

Repeated with nothing else running. These are what a PC with no usable GPU gets (i7-11800H).

| Model | CPU ms per item | DirectML ms per item |
|---|---|---|
| RF-DETR Small, FP32 | 397 | 29 |
| DINOv2-base, 224 px (FP32 on CPU, FP16 on DirectML) | 317 | 7.4 |
| SigLIP 2 B/16 image tower (FP32 on CPU, FP16 on DirectML) | 210 | 7.8 |
| SigLIP 2 So400m image tower, FP16 | 1,088 | 24.5 |
| SigLIP 2 B/16 text tower, FP16 | 86 | 3.2 |
| SigLIP 2 So400m text tower, FP16 | 420 to 490 | 10 |
| BGE-M3, FP16 | 187 | 4.9 |

The CPU is 25 to 45 times slower than this GPU for the image models. On a PC with no usable
GPU, the light profile needs about 0.2 s of model time per photo for pass 1a, so about 3
hours for 50,000 photos. Pass 1b (about 400,000 crops through two encoders at about 0.5 s
together, plus the detector) would take about two and a half days. Such PCs need pass 1b to be
optional or limited to fewer objects per photo.

## Downloads

The connection to Hugging Face dropped from about 1 MB/s to about 0.2 MB/s during the session
and the `hf` tool stalled. `spikes/get_models.sh` now downloads with resume, the small and
most-needed files first. This is also a warning for the product: first-run model download has to
resume reliably and show progress, because some users will be on connections like this.

## Model files (sizes from the repositories)

| Model | Repository | FP32 | FP16 |
|---|---|---|---|
| DINOv2-base | `onnx-community/dinov2-base` | 347 MB | 173 MB |
| SigLIP 2 So400m/16-256, image tower | `onnx-community/siglip2-so400m-patch16-256-ONNX` | 1,712 MB | 856 MB |
| SigLIP 2 So400m/16-256, text tower | same | 2,831 MB | 1,416 MB |
| SigLIP 2 B/16-256, image tower | `onnx-community/siglip2-base-patch16-256-ONNX` | 372 MB | 186 MB |
| SigLIP 2 B/16-256, text tower | same | 1,130 MB | 565 MB |
| RF-DETR Small | `onnx-community/rfdetr_small-ONNX` | 115 MB | 58 MB |
| Florence-2-base (4 parts) | `onnx-community/Florence-2-base` | about 1,090 MB | about 545 MB |
| BGE-M3 | `Xenova/bge-m3` | 2,267 MB | 1,134 MB |

First-run download with the variants chosen above (the FP32 detector and the FP32 or 8-bit
Florence-2 decoder), summed from the files on disk: **4.43 GB for the standard profile, 2.62 GB
for the light profile.** Ready-made ONNX exports exist for every default model, so no export of
our own is needed.

The tested files, with repository, commit, size, SHA-256, precision and where each runs, are
listed in `models.toml` at the project root.
