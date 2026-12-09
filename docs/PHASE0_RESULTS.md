# Smriti — Phase 0 results

Started 2026-12-07. Machine: RTX 3050 Ti Laptop (4 GB), i7-11800H, 32 GB RAM, Windows 11.
This file records what was measured. Anything not listed here is still unmeasured.

Status: **part A done, apart from real iPhone HEIC files. Part B: local tests done (see the end of this file); the cloud provider check waits for the user's keys; Gemma image input and CUDA were run afterwards. Every local model now has a correct CPU path and a correct GPU path (last section).** Done: runtime, DINOv2, RF-DETR Small, SigLIP 2 B/16 (image and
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

# Part B: the optional pieces

## Gemma 3 4B as the in-app language model (text only so far)

`spikes/probe/src/llm.rs` runs Gemma 3 4B (4-bit ONNX, the files Dobhashi already uses:
`embed_tokens_q4.onnx` 430 MB and `decoder_model_merged_q4.onnx` about 2.76 GB) on the CPU
through the same `ort` setup, with greedy decoding and the key/value cache.

| Measure | Value |
|---|---|
| Load (files already in the disk cache) | 7.3 s |
| Memory of the process | about 2.7 GB |
| Time to first token, 34 to 41 prompt tokens | 1.7 to 2.1 s |
| Each further token | 225 to 285 ms |

**Bengali query to English: 7 of 7 correct**, 2.5 to 4.9 s each. Examples: "ছাদে বসে থাকা একজন
নারী" gave "A woman sitting on a rooftop."; "দুধ ভর্তি বাথটাবে শুয়ে থাকা নারী" gave "Woman
lying in a milk-filled bathtub"; "সোনার কানের দুল" gave "Golden earrings".

**Query to JSON filters (4 queries): usable, but slow.** Each took 15 to 20 s, because the
instruction is about 110 tokens and the answer about 50. The year, month and place of "২০২৩
সালের ডিসেম্বরে কক্সবাজারে সূর্যাস্তের ছবি" came out right (2023, 12, Cox's Bazar). Three
flaws: the answer was wrapped in a Markdown code fence, "বিকাশ" was left untranslated in one
answer, and "red car" was given kind "photo" although the query does not say so.

Verdict per role:

| Role | Gemma 3 4B on the CPU | Note |
|---|---|---|
| English version of a Bengali query | Works, 3 to 5 s | Too slow and too large (3.2 GB) to be the default for this one job; see the small translation model below |
| Query understanding (dates, places, kind) | Works, 15 to 20 s | Only as an opt-in; dates and camera names are better parsed by rules first |
| Captions, text reading, reranking | Works; about 19 s per caption, 9 to 15 s per yes/no | Too slow for bulk use; Bengali text worse than the dedicated reader. See below |

Gemma is under Google's Gemma terms of use, not Apache or MIT. Those terms must be read before
KorpusTech offers it for download inside the app.

### Gemma with a photo in the prompt

Run on request after the estimate (about 20 s per photo) had argued against it. The vision
encoder is `onnx/vision_encoder_q4f16.onnx` from `onnx-community/gemma-3-4b-it-ONNX` (441 MB).
The photo is squashed to 896 x 896, scaled to -1..1, and becomes 256 tokens that replace the
`<image_soft_token>` placeholders in the prompt embeddings; the decoder stays on the CPU.

| Step | CPU | DirectML |
|---|---|---|
| Vision encoder, one photo | 27 to 31 s | 1.1 s (2.6 s on the first photo) |
| Decoder, 275 to 285 prompt tokens, to the first output token | 8.0 to 9.6 s | not tried (wrong output in Dobhashi) |
| Each further token | 200 to 250 ms | |

With the vision encoder on DirectML the output was the same as on the CPU apart from one
word in a caption, so this file is usable there.

| Task | Result | Time per photo (vision on DirectML) |
|---|---|---|
| One-sentence caption, 2 photos | Both accurate and more detailed than Florence-2's ("A lone figure runs down a rain-slicked, narrow alleyway in a dimly lit urban environment ...") | 18 to 21 s |
| "Does this photo show a woman sitting on a rooftop? yes or no", 2 photos | Yes for the right photo, No for the other | 9 to 15 s |
| Bengali text, large black on white (3 lines) | 2 lines exact, the year "১৪৩১" read as "১৪০৯" | 15 s |
| Bengali text, smaller, on a green sign (6 lines) | 1 line exact; the others had wrong words ("বিকাশ পেমেন্ট" as "বিকাপ permitem", "২৫০" as "৮২0") | 23 s |

So the estimate held: about 19 s per caption, which is about 11 days for 50,000 photos
against 9 hours for Florence-2. The quality is good for captions and for yes/no matching. For
Bengali text it is clearly worse than the dedicated reader below, which got every word of the
same sign. **Verdict:** not a bulk describer and not the Bengali text route on this class of
PC. It could serve as an opt-in "describe this one photo in detail" action, or as a reranker
of the top three or four results if 10 s each is acceptable. Every answer began with a
preamble ("Here's a one-sentence description of the photo:") that the app would have to
strip or prompt away.

A correction to the text tests above: the prompt file's line breaks reached the model as the
two characters backslash and n, because of a mistake in the spike. The answers were right
anyway; the spike is fixed.

## A small Bengali to English translation model

Candidates with a usable licence (the research also ruled out NLLB-200 and BanglaT5, both
non-commercial, and MADLAD-400, 4.9 GB at its smallest):

| Model | Licence | Size as ONNX | Note |
|---|---|---|---|
| opus-mt-bn-en (Marian, Helsinki-NLP) | Apache 2.0 | 152 MB, 8-bit | Tested below. The export is from a small community repository (`fintutto/opus-mt-bn-en`) |
| IndicTrans2 indic-en, distilled 200M (AI4Bharat) | MIT | about 260 MB, 8-bit | Reported as clearly better, but needs AI4Bharat's Python preprocessing (script conversion and language tags) ported to Rust. Not tested |
| M2M100-418M | MIT | about 640 MB | Larger and reported weak on Bengali. Not tested |

`spikes/probe/src/mt.rs` runs opus-mt-bn-en on the CPU (4 threads, greedy decoding):
load 1.3 s, **median 36 ms per query, slowest 91 ms**. On 20 short Bengali queries:

| Result | Count | Examples |
|---|---|---|
| Right | 14 | "A woman sitting on a roof.", "Sunset on the beach", "The groom and bride at the wedding", "Children playing soccer in the field", "Passport photo" |
| Right but misspelt | 1 | "বৃষ্টিতে রিকশা" gave "Ricsha in the Rain" |
| A word lost or wrong | 5 | "অন্ধকার গলিতে" (dark alley) gave "in dark all night"; "চা বাগান" (tea garden) gave "Tea"; "নদীতে নৌকা" gave "The Water Boat"; "বিজ্ঞান কল্পকাহিনির পোস্টার" gave "Science Conclusion ..."; the brand name "বিকাশ" came out as nonsense |

On the seven queries Gemma also saw, Gemma got 7 right and this model 5. The tokenizer was
checked against the original SentencePiece files (20 of 20 identical), so the misses are the
model's, not the port's. Beam search (the model's own default is 4 beams) was not tried.

Two details for the port: the export's `tokenizer.json` has an empty "Precompiled" normaliser
that the Rust `tokenizers` crate refuses to load, and NFKC in its place gives identical
tokens; and the merged decoder returns placeholders for the cross-attention cache after the
first step, so the first step's values are kept.

**Verdict:** good enough as the all-local default for the English version of a Bengali query,
because it costs 36 ms and 152 MB and the Bengali original is still searched beside it, so a
lost word lowers a result rather than removing it. Proper names should pass through
untranslated. IndicTrans2 is the upgrade if these misses matter in the Phase 2 gold set.
The ranking test below was done on 2026-12-09 and changes one part of this verdict: how the
English version is joined with the Bengali original.

### Do the translated queries find the photo? (38 images, 32 queries, 2026-12-09)

32 queries, each aimed at one known image among the 38 (two of them accept more than one
image), each written in English and in Bengali (`spikes/py/rank_queries.tsv`; the first seven
are the queries of the earlier table). The Bengali was translated by opus-mt-bn-en on the CPU
(median 28 ms a query) and by Gemma 3 4B `q4f16` on DirectML (1.2 to 3.1 s a query, median
1.9 s; `spikes/py/rank_tr_opus.txt`, `rank_tr_gemma.txt`). `spikes/py/rank_bn.py` embeds
every form with the SigLIP 2 So400m text encoder and gives the rank of the target image.
Translations had their final full stop removed (see below).

| Query searched | Top result right | In top 3 | Mean rank of the target |
|---|---|---|---|
| English, as written by hand | 32 of 32 | 32 | 1.00 |
| Bengali | 24 of 32 | 27 | 3.56 |
| opus-mt translation alone | 27 of 32 | 30 | 1.38 |
| Gemma translation alone | **32 of 32** | 32 | 1.00 |
| Bengali and opus-mt, rankings joined by reciprocal rank fusion | 26 of 32 | 27 | 2.12 |
| Bengali and Gemma, rankings joined by reciprocal rank fusion | 26 of 32 | 28 | 1.88 |
| Bengali and opus-mt, the higher score for each photo | 27 of 32 | 30 | 1.38 |
| Bengali and Gemma, the higher score for each photo | 32 of 32 | 32 | 1.00 |

- **A translation helps, and a good one removes the gap.** Gemma's English found every photo
  the hand-written English found. opus-mt put four of the eight Bengali misses first and
  moved three more up, and made one right Bengali result worse (the science fiction poster,
  rank 1 to 3). Four of its five misses are translation errors ("উবু হয়ে বসে হাসছে একজন
  নারী" became "A woman laughing at me", "অনুপ্রেরণামূলক উক্তি" became "An Insolable Speech",
  "বিজ্ঞান কল্পকাহিনির পোস্টার" became "Science Conclusion ...", "চকচকে নীল পোশাক" became
  "a brimming blue suit"); the fifth is a correct translation that came second.
- **Joining the two rankings with equal weight is worse than the translation alone.** Where
  Bengali fails it fails badly (ranks 33, 21, 15 of 38), and reciprocal rank fusion gives that
  bad rank the same weight as the good English one: "ছাদে বসে থাকা একজন নারী" is rank 33 in
  Bengali, 1 with Gemma's English and 16 after fusion. So the earlier reasoning, that the
  Bengali original beside the translation means a bad translation "can only lower a result",
  cuts the other way too: a bad Bengali ranking lowers a good translation.
- **Taking the higher of the two scores for each photo never did worse than the translation
  alone** on these queries. In practice it follows the English version, because the scores of
  English queries are higher (0.19 against 0.07 in the earlier table). It was not shown to do
  better than the translation alone either: no query here had a wrong translation and a right
  Bengali ranking that the higher score rescued (the one such case, the science fiction
  poster with opus-mt, stayed at rank 3).
- **A final full stop matters.** Gemma's "A woman sitting on a rooftop." ranks its photo 6th;
  the same words without the full stop rank it 1st. With full stops left in, Gemma alone is
  31 of 32 and opus-mt's mean rank is 1.81 instead of 1.38. The query text given to SigLIP 2
  must be lowercased and stripped of closing punctuation, whatever produced it.

Limits of this test: 38 images from one article, most of them generated pictures; both the
English and the Bengali were written by the same hand while looking at the images, so the
English row is an upper bound, not a typical user; Bengali as a user would really type it
(mixed with English words, misspelt, dialect) was not tried. The gold set in Phase 2 repeats
this on real photos.

Consequences: a Bengali query is searched through its English version, with the Bengali
ranking given less weight than the English one or joined by score, not by equal-weight
reciprocal rank fusion; the weight is set on the gold set. opus-mt stays the all-local
default (27 of 32 against 24 for Bengali alone, at 28 ms), and Gemma or an API is the better
translator where the user has turned one on (32 of 32, at about 2 s on the card).

## Bengali text in images

No current PaddleOCR or RapidOCR model has Bengali characters (their character tables were
checked), Surya's weights are not free for all commercial use, and the Bengali TrOCR
fine-tunes carry no licence. What is left:

| Route | Licence | Size | Note |
|---|---|---|---|
| EasyOCR Bengali recogniser, ONNX from `itextresearch/itext-EasyOCR-bengali`, with the PP-OCRv5 mobile text detector | Apache 2.0 both | 215 MB + 4.8 MB | Tested below. One recogniser covers Bengali, Latin letters and both sets of digits |
| Tesseract with the `ben` data | Apache 2.0 | 1 to 11 MB of data | A C++ library, not ONNX; no detector for text in scenes. Not tested |

`spikes/py/ocr.py` (Python and ONNX Runtime on the CPU, 4 threads) on two rendered test
images, ten lines in three fonts, black on white and white or gold on green:

- Text regions found: 10 of 10 lines (one line as two regions).
- Read exactly: 7 of 10 lines, among them "ঢাকা বিশ্ববিদ্যালয়", "বাংলাদেশ রেলওয়ে - কমলাপুর
  স্টেশন", "প্রজাতন্ত্রের সকল ক্ষমতার মালিক জনগণ" and the mixed line "Open 9 AM to 5 PM,
  শুক্রবার বন্ধ".
- The three misses were single characters: the last digit of "১৪৩১" was dropped, "৳" (not in
  the model's character table) became "ট", and the danda "।" became "|" and "]". No word was
  wrong, so keyword search would have found every word.
- Time: detector about 300 ms per image; recogniser about 300 to 400 ms per line.

The character table must be taken from EasyOCR's `config.py` code point by code point: it
holds the single-code-point forms of ড়, ঢ়, য়, and Unicode normalisation splits each into two,
which shifts every later index.

**Verdict:** a local route for Bengali text exists. **Limits of this test:** rendered text
only. Real photos of signs, banners, handwriting and low-resolution screenshots are untested
and this is an older model, so the answer for real photos waits for the test folder. At 0.3 to
0.4 s per line it must run only on photos the image-type filter marks as containing text, as
already decided for Florence-2's text reading.

### The Rust port, and text in real pictures (2026-12-09)

`spikes/probe/src/ocr.rs` is the port: the same two models through `ort`, the same steps as
`ocr.py` (resize, detector, connected regions of the probability map, one recogniser call and
a CTC decode per region). Run on twelve images: the two rendered Bengali test images and ten
of the 38 article images (screenshots, posters, a phone screen).

| Check | Result |
|---|---|
| Rust on the CPU against Python, the two rendered Bengali images (10 regions) | identical text and boxes |
| Rust on the CPU against Python, the ten article images (140 regions) | same text on large clear lines; boxes differ by 1 to 4 pixels, one region more or less on three images, and small or faint text reads differently |
| Rust on DirectML against Rust on the CPU, all 150 regions | identical text |

The differences from Python are in the pictures given to the models, not in the models: the
JPEG decoder and the resize filter are not the same code as Pillow's, and both test PNGs
match exactly. Text that changes with a one-pixel shift was not being read in either version
(see below), so nothing readable is lost.

**Speed, and one thing DirectML needs.** With the recogniser loaded as downloaded (any
width), DirectML is no faster than the CPU: 300 to 450 ms a line on both. The time is in the
convolutions (286 of 300 ms in a CPU profile; the two LSTM layers take 14 ms), which is work
a card does well, so the cause is the changing input width; padding widths to a multiple of
64 or 128 did not help. Loading the session for one fixed width does:

| Recogniser, per line | CPU | DirectML |
|---|---|---|
| any width (as downloaded) | 300 to 450 ms | 330 to 480 ms |
| fixed width 256 | not measured | 25 ms |
| fixed width 512 | not measured | 48 ms |
| fixed width 1024 | about 880 ms | 94 ms |
| fixed width 2048 | not measured | 200 ms |

Time grows with the width, so one wide session is wasteful on the CPU (a short line pays
for 1024 columns) and the CPU keeps the any-width session. On the card the app loads the
recogniser for a few fixed widths (256, 512, 1024) and pads each line on the right to the
next one. Padding changes a character now and then at the end of a line (the danda that was
read as "]" became "া"), so the padded form is what the gold set is judged on. The detector
takes 25 to 80 ms on DirectML and 60 to 160 ms on the CPU with a different size for every
image. The 53 ms a line in the table of the next section was measured with one line
repeated, that is one width.

**What it reads in real pictures** (Latin text only; there is no real photo with Bengali
text in the sample set):

- Body text in screenshots is read well: "Member-only story", "Artificial Intelligence",
  "Worried About Seedream 5.5", "created one of the most compelling Alimage generators of
  2026." Typical faults are a dropped space and I for l.
- Display type is read badly. A sale poster's "ONLY 48 HOURS LEFT!" in heavy slanted
  capitals came out as "ONII", "48[{0U[;$", "[EFTI", though "50%", "OFF", "SHOP", "NOW",
  "starts", "today" on the same poster are right. A serif headline "YOU DON'T HAVE IT ALL
  FIGURED OUT." gave "HAVEII", "ALI", "FIURED", "0UT".
- Very small text (10 to 15 pixels high) is noise.
- Chinese text on a poster is returned as Bengali and Latin characters, because the model
  has no others, and icons (stars, arrows, a battery) are returned as stray characters.
  Nothing marks these as unreliable: the recogniser's confidence is not used yet.
- Regions: the detector found the text lines in every image with printed text. In the one
  photo of a handwritten note, seen at an angle, it found nothing.

So for keyword search over screenshots and documents it is useful as it is; for posters and
signs it finds some of the words. Two things are needed before its output is stored: a
confidence cut-off per region (the mean of the best probability over the steps), and
dropping regions under about 16 pixels high.

### Bengali text in real photos (26 photos of signs, 2026-12-09)

The sample set has no real photo with Bengali text, so 26 photos of signs, nameplates, plaques
and boards in Bangladesh and West Bengal were taken from Wikimedia Commons at 1600 pixels wide
(`spikes/data/bn_real`, not in the repository; `SOURCES.tsv` there lists each file's page,
author and licence: CC BY-SA or CC0). On 21 of them the Bengali words on the sign were typed
out by eye (`spikes/py/ocr_truth.tsv`, 109 words) and `spikes/py/ocr_words.py` counts the
words the reader returned exactly. The other five have text too small to read by eye or no
Bengali text of their own.

| Detector's longer side | Regions found | Words exactly right |
|---|---|---|
| 960 (as in the spike) | 154 | 59 of 109 |
| 1600 | 210 | 60 of 109 |

The CPU and DirectML gave the same text for every region.

**About half the words come back right, and which half is predictable.**

- **Read fully:** large, clean, printed lettering that fills a good part of the frame. Nine
  photos scored every word: station and road nameplates ("দুর্গাপুর", "কামরাংগীর চর"),
  "ওভারটেকিং নিষেধ -ঢাকা দক্ষিণ সিটি কর্পোরেশন", "বামে রাস্তা", "পার্কিং", "পানীয় জল".
- **Read mostly:** a printed plaque with eight lines scored 20 of 29. Its five straight lines
  in plain type are right to the letter, date included; the curved heading and the line in a
  condensed decorative face are not.
- **Not read:** stencilled letters ("বকুল ঘাট" came back as "রকুল", "ঘট"), brush lettering
  on a cafe wall (4 of 11, and the four are the cafe's name and tagline in plain type at the top), text on a curve (a
  regiment's sign: no regions at all), weathered paint, and small signs in a wide street
  scene.
- **Near misses:** many wrong words are wrong by one letter ("প্রস্বাবখানা" for
  "প্রস্রাবখানা", "খূজম" for "খুলনা"). An exact keyword search does not find those.
- **Other scripts:** Hindi and Urdu on the same nameplate come back as strings of Bengali
  letters and symbols. This is the same noise as the Chinese text above and needs the same
  confidence cut-off.
- **Dense boards:** an information board with about 25 lines of small white text was not
  detected at either size; only its sub-heading was found.

**A larger detector input is not a cure.** At 1600 it finds lines that 960 misses (the office
nameplate went from 5 to 7 of 16) and it also splits and misreads lines that 960 had right, so
the total moves by one word. It costs about 70 ms more per photo for the detector and reads
56 more regions.

**What this means for the app.** The local reader is worth having for clean printed Bengali:
nameplates, printed notices, plaques, and by extension screenshots and scanned pages. It is
not dependable for painted, stencilled, curved or small text, which is much of what Bengali
signs in photos look like. Text it stores can find a photo; a photo it cannot read is found
only through the picture search or an API describer. Three things could raise the score and
are untested: reading each region at two sizes and keeping the more confident one, matching
keywords with one letter of tolerance, and the API describers on the same 26 photos.

**Still open:** handwriting, printed forms and phone screenshots in Bengali; the confidence
cut-off, which needs these photos to set its value.

## Cloud providers (`spikes/api`)

A Rust program with `reqwest` sends one JPEG thumbnail and one fixed prompt (a one-sentence
description, then the visible text) to each provider whose key is set in the environment,
and prints the answer, the time and the token counts:

| Provider | Requests | Default model (changeable by environment variable) |
|---|---|---|
| Anthropic | caption (Messages API, version 2026-10-21, low effort) | `claude-opus-5-5` |
| Gemini | caption (Interactions API); photo, query and unrelated-text embeddings at 768 numbers, with the photo-to-query cosine | `gemini-4-hydrogen`, `gemini-embedding-2` |
| OpenAI | caption (Responses API); Bengali query against an English caption with the text embedding | `gpt-6.2-astra`, `text-embedding-3-small` |

It builds, and with no key set it sends nothing (checked). **No request has been made yet:**
the user runs it with their own keys. The request shapes come from each provider's current
documentation; Gemini's and OpenAI's response layouts are read defensively because their
documentation shows the request only.

## Every local model on the GPU and on the CPU

The requirement: each local model works on the GPU and on the CPU. Three providers were
tested on this laptop (RTX 3050 Ti 4 GB): the CPU, DirectML (Microsoft's ONNX Runtime 1.24.4
DirectML build) and CUDA (Microsoft's ONNX Runtime 1.24.4 GPU build with CUDA 12.9 and cuDNN
9.9 libraries placed beside it; nothing installed system-wide).

**Result: every model has a correct CPU path and a correct GPU path.** Three needed work.

| Model | CPU | DirectML | CUDA |
|---|---|---|---|
| RF-DETR Small, FP32 | correct, 207 to 460 ms | correct, 29 ms | correct, 30 ms |
| RF-DETR Small, FP16 | correct | **wrong** | **wrong** (no detections) |
| DINOv2-base, FP16 | correct, 320 ms | correct, 7.4 ms | correct, 8.2 ms |
| SigLIP 2 B/16 image tower, FP16 | correct, 220 ms | correct, 8.8 ms | correct, 9.9 ms |
| SigLIP 2 B/16 text tower, FP16 | correct, 77 ms | correct, 3.2 ms | correct, 5.2 ms |
| SigLIP 2 So400m image tower, FP16 | correct, 950 ms | correct, 24 ms | correct, 29 ms |
| SigLIP 2 So400m text tower, FP16 | correct, 340 to 380 ms | correct, 10 ms | correct, 9.9 ms |
| BGE-M3, FP16 | correct, 190 ms | correct, 4.9 ms | correct, 8.1 ms |
| Florence-2 image encoder, FP16 | correct, 2,070 ms | correct, 106 ms | correct, 67 ms |
| Florence-2 text encoder, FP32 | correct, 200 ms | correct, 34 to 95 ms | correct, 18 to 40 ms |
| Florence-2 decoder, merged file, FP32 | correct, 15 ms per token | **wrong** | correct, 17 ms per token |
| Florence-2 decoder, two files cut from the merged one | correct, 20 ms per token | **correct**, 23 ms per token | correct, 13 ms per token |
| Translation (opus-mt-bn-en) encoder, FP32 | correct, 3 ms | correct, 4 ms | correct, 3 ms |
| Translation decoder, merged, 8-bit | correct, 36 ms per query | **crashes** | correct, 200 ms per query |
| Translation decoder, merged, FP32 | correct, 56 ms per query | **wrong** | correct, 134 ms per query |
| Translation decoder, separate first-step and cached files, FP32 | correct, 69 ms per query | **correct**, 190 ms per query | not needed |
| Text detector (PP-OCRv5 mobile) | correct, 120 to 160 ms | correct, 21 ms | correct, 18 ms |
| Bengali text recogniser (EasyOCR), per line | correct, 340 ms | correct, 53 ms, identical output | correct, 36 ms |
| Gemma 3 4B image encoder | correct, 27 s | correct, 0.9 to 1.1 s | correct, 0.44 s alone |
| Gemma 3 4B decoder (4-bit), as downloaded | correct, 250 ms per token | **wrong** (empty output) | **correct, 41 ms per token** |
| Gemma 3 4B decoder (`q4`), attention rewritten as plain operators | correct, 195 ms per token | **correct**, 137 to 230 ms per token | not run |
| Gemma 3 4B decoder (`q4f16`), attention rewritten and the residual stream kept in float32 | correct, 273 ms per token | **correct, 99 to 135 ms per token** | not run |

DirectML times for the first eight rows are the earlier fixed-shape measurements; the rest come
from `spikes/py/gpu_sweep.py` and the spikes, with shapes left free, so they are upper bounds.
"Correct" means the output matches the CPU's: cosine 0.9995 or better on the same input for
the encoders, the same text for the decoders, the same box for the detector on a real photo.
(On random noise the detector's boxes come out in a different order on CUDA, which is not an
error.)

### What was wrong on DirectML, and the fix

All three DirectML failures were text decoders, and two had one cause. The ready-made exports
pack two decoders into one "merged" file with a switch (an `If` node): one branch for the
first step and one for later steps that reuse the cache. **On DirectML the cached branch gives
wrong output; the first-step branch and every encoder are right.** This holds at every
optimisation level and for FP32 as well as FP16, so it is not a precision problem.

The fix is to give DirectML the two branches as two files:

- **Translation model:** the community repository `Linguonnx/opus-mt-bn-en-onnx` already has
  `decoder_with_past_model.onnx`; with it DirectML gives the same translations as the CPU.
- **Florence-2:** the upstream `decoder_with_past_model.onnx` is flawed (its input length is
  fixed at 16, and with that relaxed it repeats words on the CPU and GPU alike). So
  `spikes/py/split_merged.py` cuts both branches out of the correct merged file into
  `dec_first.onnx` and `dec_cache.onnx`. With these, the caption, the long description and the
  text reading on DirectML are identical to the CPU's. These two files are derived, so
  KorpusTech hosts them, as agreed for repaired files.

**Gemma's decoder** fails differently on DirectML (no output at all; it has no merged switch).
A second variant was tried and the fault was traced:

- The repository has five decoder variants. Two fit a 4 GB card: the 4-bit one (`q4`, 2.8 GB)
  and `q4f16` (2.4 GB). **Both are wrong on DirectML**: on identical input the logits have a
  cosine of 0.74 with the CPU's on the first step, and `q4f16` returns only NaN on later
  steps. The optimisation level makes no difference. The FP16, 8-bit and FP32 decoders (7.9,
  4.8 and 15 GB) do not fit this card and were not tried.
- Cutting the graph open (`spikes/py/cut_at.py`, `same_decoder.py`) shows where: the layer
  normalisation and the 4-bit matrix multiply (`MatMulNBits`) match the CPU exactly; the
  **`GroupQueryAttention` operator does not**. Already in the first layer its rotated keys
  differ from the CPU's (cosine 0.92 with an empty cache, 0.17 with a cache of 8), and with a
  cache even the stored values differ. All five variants are built on this operator, so no
  downloadable variant can be right on DirectML with ONNX Runtime 1.24.4.
- **The fix: the 34 attention nodes rewritten as plain operators.** `spikes/py/rewrite_gqa.py`
  replaces each `GroupQueryAttention` node by reshapes, the rotation written out with the
  model's own cos/sin tables, two matrix multiplies, a mask and a softmax. The weights are
  untouched (the new graph file is 0.5 MB and points at the same weight files). On the CPU
  the rewritten decoder agrees with the original on all 69 outputs (cosine 1.000000, logits
  within 0.005). **On DirectML it now gives the same text as the CPU**: all 7 Bengali
  translations, all 4 query-to-JSON answers, and a caption and a yes/no answer about a photo.

Getting it to a usable speed on DirectML took three more things, all found by measurement:

1. **A cache of fixed size** (`--static`). With the ordinary growing cache every step has new
   shapes and took 550 to 700 ms. The static variant takes a cache of N slots, writes the new
   keys and values into their slots, and hides the unused ones with the attention mask.
2. **A warm-up step.** DirectML keeps its fast path for the shapes of a session's *first* run.
   After a 35-token prompt, single-token steps took 650 ms each even with every shape fixed;
   after one throw-away single-token run before the prompt they take 150 to 250 ms.
3. **The cache left on the card** between steps (IO binding), so only the logits come back.

| Decoder on DirectML, per token after the first | 128 slots | 256 slots | 512 slots |
|---|---|---|---|
| cache copied to main memory each step | 169 ms | 220 to 250 ms | 354 ms |
| cache kept on the card | 137 ms | 190 to 230 ms | 260 ms |

The CPU does 195 ms per token with the same static file (250 with the original). So for a
short answer DirectML is level with the CPU or a little ahead, and it is clearly ahead on the
prompt: 275 tokens (a photo and a question) are read in 2.7 s. A Bengali query is translated
in 1.4 to 3.3 s on DirectML against 2.5 to 4.9 s on the CPU. The time still grows with the
cache size, which a further rewrite of the attention did not remove; the cause is not found.

Limits: the decoder and Gemma's image encoder do not fit a 4 GB card together on DirectML
either (the run stalled with 3.9 GB in use), so with a photo the image encoder ran on the CPU
(37 s) in that first test; running the two one after the other removes this limit, see below.
The rewritten graph files are derived, so KorpusTech hosts them.

**The `q4f16` decoder, rewritten the same way (2026-12-08).** `rewrite_gqa.py --f16 --static`
alone is not enough: the result is right on the CPU and gives empty output on DirectML, every
logit NaN. Cutting the graph layer by layer showed a second, separate fault. The running sum
that passes from layer to layer (the residual stream) is float16 in this file, and its values
climb towards 65504, the largest float16 number, in the later layers; between layers 28 and
31 it overflows. The CPU does not show this because ONNX Runtime has no float16 kernels for
these operators there and runs them in float32. DirectML really computes in float16.

`spikes/py/residual_f32.py` fixes it without touching the weights: each layer already casts
the stream to float32 for its layer norm and back, so the script makes the 68 additions take
the float32 values from before those casts. The stream stays float32; the weights, the
attention and the MLP stay float16. With that file (`decoder_static_q4f16.onnx`) DirectML
gives the right text for all 7 Bengali translations and all 4 query-to-JSON prompts, the
same answers as the `q4` file, and a correct caption and yes/no answer about a photo.

| Decoder on DirectML, cache kept on the card, per token after the first | 128 slots | 256 slots | 512 slots |
|---|---|---|---|
| `q4`, rewritten | 137 ms | 190 to 230 ms | 260 ms |
| `q4f16`, rewritten, residual stream float32 | 99 to 123 ms | 111 to 135 ms | 169 to 212 ms |

So `q4f16` is the better GPU file: about 1.7 times faster than `q4` on DirectML and about
twice as fast as the CPU's best (195 ms), with a first token after 0.9 to 1.3 s. A Bengali
query is translated in 1.4 to 2.7 s. Its weights are also 0.4 GB smaller (2.4 GB). On the CPU
the same file takes 273 ms per token, slower than `q4`, so the CPU keeps the `q4` file. It
reads its token embeddings from `embed_tokens_q4.onnx` (float32 input), as `q4` does.

It does not fit a 4 GB card *at the same time* as Gemma's image encoder: with both loaded on
DirectML the photo run finished its first answer but took 130 s to the first token, the sign
of memory spilling over.

**Fitting both in 4 GB: one after the other (2026-12-08).** Measured peaks of dedicated card
memory on the 4 GB RTX 3050 Ti:

| On DirectML | Peak card memory |
|---|---|
| decoder (`q4f16`, 512 slots), idle or short prompt | 2.6 GB |
| decoder reading a photo prompt (275 tokens) | 3.0 GB |
| image encoder alone, one 896 x 896 photo | 1.9 GB |

The sum is 4.5 to 4.9 GB, so no setting makes them share the card. (Moving the token
embedding table to the CPU changes nothing: 2623 against 2627 MB.) They do not need to share
it: the image encoder's output for a photo is 256 vectors of 2560 numbers (2.6 MB), and the
decoder only needs those. `llm.rs` now runs the image encoder first for every photo, closes
its session, and only then loads the decoder. DirectML gives the memory back when the
session is closed: the whole run peaks at **3.0 GB**.

With that order all six photo prompts ran with both parts on DirectML: the two captions and
the two yes/no answers are right, and the two read-the-text prompts give the same kind of
output as before (the clean text image read with one wrong digit, the sign partly garbled).
The image encoder takes **1.1 s a photo** on DirectML (load 1.1 s) against 28 to 37 s on the
CPU; the decoder then reads the 275-token prompt in 1.3 to 1.9 s and writes at 196 to 253 ms
per token with 512 slots.

What this means for the app: Gemma's two parts take turns on the card. For a batch (captions
while indexing) the image encoder runs over the photos first and the decoder afterwards. For
one photo while the decoder is already loaded, the decoder has to be closed and loaded again
around the image encoder's turn. The card is also not free for the default models while Gemma
holds 3 GB of it.

**The swap for one photo, as a single run (2026-12-08).** `llm.rs --swap` loads the decoder
first, as a running app would have it, and answers a text prompt. When a prompt with a new
photo comes, it closes the decoder, loads the image encoder, runs it, closes it, loads the
decoder again and repeats the warm-up step. Five prompts in one process (text, photo, text,
a second photo, the first photo again): every answer is right and the peak is **3.07 GB**.

| Step of the swap | Time |
|---|---|
| close the decoder | 0.2 to 0.3 s |
| load the image encoder | 1.0 to 1.1 s |
| run it on one photo | 1.4 to 1.8 s |
| close it | 0.1 to 0.2 s |
| load the decoder again | 5.6 to 6.8 s |
| warm-up step | 0.7 to 1.1 s |
| **whole swap** | **9.2 to 10.8 s** |

One swap took 20.9 s, the first swap of the first run: the image encoder's load was 11.5 s
there instead of 1 s. The likely cause is that its file was not yet in the disk cache; this
was not checked. A repeat of the whole run gave 9.3 and 9.2 s. After the
swap the decoder is as fast as before it (175 to 187 ms per token, 1.4 to 1.8 s to read the
prompt). A photo already seen needs no swap, since its image tokens are kept.

So one photo costs about 10 s on the GPU path, against 28 to 37 s with the image encoder on
the CPU and the decoder left on the card. Loading the decoder is two thirds of the swap.

**A faster swap: the decoder in two parts (2026-12-08).** First, where the decoder's load time
goes. It is about 5 s (4.5 to 6.0) and does not depend on the optimisation level (0 to 3 all
give 5.0 to 5.3 s) or on DirectML's graph fusion (5.2 s with it off). Sampling the card's
memory during a load shows about 1.4 s before anything reaches the card, 2.8 s in which the
2.4 GB of weights go up at about 0.85 GB a second, and about 1.3 s after. A plain read of the
two weight files from the disk cache takes 1.1 s. So the load is bound by the amount of
weights, and no session setting was found that shortens it. The first load of a session is
therefore unchanged.

What can be shortened is the swap, by reloading less. `spikes/py/split_decoder.py` cuts the
decoder at a layer boundary into two graph files over the same weight files: the first has
layers 0 to K-1 and gives out the residual stream as `hidden_states`, the last has the other
layers and the output head. `llm.rs --dec first,last` runs them one after the other, the
stream and the cache staying on the card between them, and `--swap` closes only the last part
for a photo. In two parts the decoder gives the same text at the same speed (147 to 157 ms
per token against 153 to 224 in one file in the same test) and takes 0.17 GB more of the card
(2.79 against 2.62 GB).

| Decoder | Weights reloaded | Swap for one photo | Peak card memory |
|---|---|---|---|
| one file | 2.4 GB | 9.2 to 10.8 s | 3.07 GB |
| cut after layer 20 | 1.29 GB | 5.5 to 6.5 s | 3.30 GB |
| cut after layer 24 | 1.07 GB | 4.5 to 6.5 s | 3.53 GB |
| cut after layer 28 | 0.85 GB | 3.7 to 4.7 s | 3.75 GB |

The same five prompts gave the same answers in every row. The later the cut, the less is
reloaded and the more stays on the card while the image encoder has its turn, so speed is
bought with headroom. Of a swap, about 3 s is the image encoder (load 1.0 to 1.5, run 1.4 to
1.7) whatever the cut; the rest is the reload (0.9 to 1.2 s at 28, 1.4 to 2.5 s at 24) and a
warm-up of 0.2 to 0.5 s. The timings moved by a second or so between runs.

The cut after layer 24 is kept (`decoder_first_q4f16.onnx`, `decoder_last_q4f16.onnx`): it
leaves 0.5 GB of a 4 GB card free at the peak, where the cut at 28 leaves 0.3 GB. On a card
with less free memory than this one (9 MB was in use by other programs during the tests) an
earlier cut or the one-file swap is the fallback.

**The image encoder in half the card memory (2026-12-09).** The encoder's weights are 0.44 GB
but it peaked at 1.9 GB. The cause is its attention: 4096 patches and 16 heads make a table
of 16 x 4096 x 4096 scores, 0.54 GB in float16, and a second one of that size after the
softmax. (That the operator holds both at once is inferred from the sizes, not seen directly.) Turning graph fusion
off changes nothing (1894 MB).

`spikes/py/rewrite_mha.py` replaces the 27 `MultiHeadAttention` nodes by plain operators
(reshape to heads, matrix multiply, softmax, matrix multiply) and splits the queries into
chunks along the sequence, so each chunk makes a smaller table and DirectML reuses the
memory from chunk to chunk. The numbers are the same: on the CPU the rewritten file agrees
with the original with cosine 0.999996, and on DirectML both agree with the CPU equally well
(0.99960 against 0.99962).

| Image encoder on DirectML, one photo | Peak card memory | Time |
|---|---|---|
| as downloaded | 1902 MB | 0.88 s |
| plain operators, 1 chunk | 1460 MB | 0.92 s |
| 4 chunks | 1190 MB | 0.90 s |
| 8 chunks | 1060 MB | 0.91 s |
| **16 chunks** | **1002 MB** | 0.95 s |
| 32 chunks | 983 MB | 1.08 s |
| 64 chunks | 979 MB | 1.31 s |

16 chunks is kept (`vision_encoder_plain_q4f16.onnx`, a 0.35 MB graph over the downloaded
weight file): **1.0 GB instead of 1.9 GB at the same speed.** More chunks gain nothing and
cost time.

What it changes for Gemma as a whole, with the two-part decoder and the same prompts:

| Photo turn with the decoder already loaded | Peak card memory | Turn |
|---|---|---|
| image encoder as downloaded, decoder cut after 24 | 3528 MB | 4.5 to 6.5 s |
| smaller image encoder, cut after 24 | 2895 MB | 5.2 to 5.4 s |
| smaller image encoder, cut after 28 | 2895 MB | 5.0 to 5.1 s |
| smaller image encoder, cut after 31 | 3028 MB | 4.7 to 4.8 s |

The peak falls from 3.5 to 2.9 GB, so 1.2 GB of a 4 GB card stays free instead of 0.5 GB. The
peak is now set by the decoder reading a photo prompt, not by the image encoder's turn, which
is why the cut no longer matters for memory. It does not make the turn shorter: about 3.3 s
of it is loading and running the image encoder whatever the cut (the machine also ran about
a fifth slower in this session than in the earlier one, on every measurement). All six photo
prompts gave right answers of the same kind as before, with a peak of 2884 MB.

Tried and not kept: leaving the whole decoder on the card beside the smaller image encoder,
with no swap at all (`llm.rs --keep`). The first photo turn takes 3.6 s, but the decoder keeps
the extra 0.45 GB it used to read that photo prompt, so at the second photo the two together
pass 4 GB (peak 3890 MB) and the turn takes 8.2 s. The swap of the decoder's last part gives
that memory back each time, so it stays the rule.

On CUDA it is correct and six times faster than the CPU: a Bengali query
is translated in 0.8 s instead of 3 to 5 s, and a caption decodes in 4 s instead of 18 s. With
the decoder in the card's memory, though, the image encoder took 20 s in the same process:
4 GB does not hold both. CUDA remains the faster GPU path for Gemma (41 ms per token against
137 to 230 on DirectML), but it is no longer the only one, and Gemma's image use needs a card
with more than 4 GB on either.

The 8-bit files are CPU files: the 8-bit translation decoder crashes DirectML and is slower
than the CPU on CUDA. The GPU path of a model uses its FP16 or FP32 file.

### Where the GPU is not the faster choice

A GPU path that works is not always the one to use. On this laptop the CPU is as fast or
faster for the step-by-step decoders: Florence-2's decoder (15 ms per token on the CPU, 23 on
DirectML, 13 to 17 on CUDA) and the translation model (36 ms per query on the CPU with the
8-bit file, 134 to 200 ms on either GPU provider). One token at a time is too little work
per call to pay for the trip to the card. So "Auto" picks per model from the start-up
self-test and a short timing, and the Settings screen can show which it chose.

### DirectML or CUDA

| | DirectML | CUDA |
|---|---|---|
| Graphics cards | any vendor (NVIDIA, AMD, Intel) | NVIDIA only |
| Files added to the app | two DLLs, about 30 MB | about 2.4 GB of DLLs (cuBLAS 770 MB, cuDNN 1.1 GB, cuFFT 290 MB, the provider 275 MB) |
| Pass 1 speed (encoders, detector) | the same within a few milliseconds | the same |
| Florence-2 image encoder | 106 ms | 67 ms |
| Decoders correct without repaired files | no (split files needed) | yes |
| Gemma decoder | does not work | works, 6 times the CPU |

CUDA gave no speed gain for pass 1 and a modest one for Florence-2's image encoder, at
eighty times the download and for one vendor only. **DirectML stays the GPU provider**: it
meets the rule for every default model once the decoders are split. CUDA's one clear win is
the optional Gemma model.

**Decision (2026-12-08): DirectML only.** The app ships no CUDA build and offers no optional
NVIDIA pack. Gemma, if turned on, has both paths as well: its decoder runs on DirectML through the
rewritten graph (`rewrite_gqa.py --static`, with the warm-up step and the cache kept on the
card) and on the CPU with the downloaded file. **The GPU rule now has no exception.** On a
4 GB card Gemma's decoder and image encoder cannot be loaded together, so they take turns on
the card: the image encoder first, closed before the decoder loads (peak 3.0 GB).
