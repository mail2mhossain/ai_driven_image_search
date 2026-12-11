# Tuning results (Phase 8)

Every default of search, with the measurement behind it. Measured on the development laptop
(32 GB of memory, RTX 3050 Ti with 4 GB) in
December 2026.

**What these numbers rest on.** The quality measurements use the gold set: 38 pictures and
32 queries, each in English and in Bengali (`eval/gold.tsv`). One query is 3 % of a score, so
a difference of one query is within noise, and nothing here has been checked on a real photo
folder. The speed measurements use made-up vectors at the sizes named, and the 33,929 real
vectors of the generated 50,000-picture folder.

## Summary of the defaults

| Default | Value | Changed in this phase | Evidence |
|---|---|---|---|
| Vector search | exact scan of 16-bit floats | no | 162 ms at 1,000,000 vectors |
| Smaller vectors (8-bit, 1-bit) | not used | no | nothing to gain at these times |
| Graph index | not built | no | the exact scan is fast enough |
| Object vectors in the text ranking | left out | no | 3 fewer English queries right with them |
| Object cap | 8 a picture | no | no test picture has more than 6 |
| Picture model, standard profile | SigLIP 2 So400m | no | alone: 32 and 27 right, against 30 and 26 for B/16 |
| Fusion | by rank, pictures 1, captions 0.3, keywords 0.3 | no | see "List weights" |
| Lowest caption score that counts | 0.55 | **new** | English 29 to 30, Bengali 26 to 28 |
| Lowest picture score that counts | 0.02 standard, 0.04 light | **new** | 38 pictures returned for an absent query down to 5.6 |
| Instance model | DINOv2-base | no | DINOv3 not compared: see "Not done" |

## Exact search at 350,000 and 1,000,000 vectors

`smriti-cli bench-vectors <pictures> 8 <size>`: one search for the best 400 over made-up
vectors, the median of 11 searches after the first.

| Vectors | Size of each | File | First search | Later searches |
|---|---|---|---|---|
| 350,000 | 1152 (standard) | 812 MB | 107 ms | 54 ms |
| 1,000,000 | 1152 (standard) | 2320 MB | 301 ms | 162 ms |
| 350,000 | 768 (light) | 543 MB | 79 ms | 47 ms |
| 1,000,000 | 768 (light) | 1552 MB | 229 ms | 130 ms |

350,000 vectors is a 50,000-picture folder with seven vectors a picture; 1,000,000 is about
three such folders searched together. The query encoder takes 416 ms on the standard profile
and 118 ms on the light one, so even at 1,000,000 vectors the scan is the smaller part of a
query. **Decision: the exact scan stays, and no graph index is built.**

Not measured: a file larger than the memory left free, where the first search reads from
disk. The 2.3 GB file was written just before it was read, so "first search" here is not a
cold disk.

## Smaller vectors with a second look

`smriti-cli bench-quant <folder> sem`: each vector cut to 8 bits a number (one scale per
position) or to 1 bit a number (above or below the mean of its position); the small vectors
are scanned for a shortlist and only the shortlist is scored with the full vectors. Share of
the true best ten still in the best ten, 200 stored pictures as queries:

| Shortlist | 33,929 vectors, 8-bit | 33,929 vectors, 1-bit | 670 vectors, 8-bit | 670 vectors, 1-bit |
|---|---|---|---|---|
| 10 | 0.737 | 0.810 | 0.868 | 0.850 |
| 20 | 0.937 | 0.971 | 0.991 | 0.979 |
| 40 | 0.993 | 0.998 | 1.000 | 1.000 |
| 100 | 1.000 | 1.000 | 1.000 | 1.000 |
| 400 | 1.000 | 1.000 | 1.000 | 1.000 |

With a shortlist of 100 or more nothing is lost on these vectors. The 33,929 vectors are of
generated pictures, many of them near copies of each other, which makes the best ten easy to
swap at short shortlists. One scan of the 33,929 vectors in plain loops: 11 ms as 32-bit
floats, 14 ms as 8-bit, 5 ms as 1-bit; the app's own scan of 16-bit floats takes 7 ms.

**Decision: not adopted.** The 1-bit shortlist would keep the results and cut the file to a
sixteenth, but the scan it would speed up is already 54 ms at 50,000 pictures. It is the
thing to build if folders of several hundred thousand pictures become common. Not measured:
recall at 350,000 or 1,000,000 real vectors (no such index exists here), and text queries
against the small vectors.

## Object vectors in text search

`smriti-cli eval-weights <folder>`, last rows. "First" is the number of queries whose right
picture came first.

| Picture list | English first | Bengali first |
|---|---|---|
| Whole pictures only, with captions and keywords | 29 | 26 |
| Whole pictures and objects, with captions and keywords | 29 | 25 |
| Whole pictures only, alone | 32 | 27 |
| Whole pictures and objects, alone | 29 | 25 |

**Decision: object vectors stay out of the text ranking.** They are still used to draw the
box on a result and for search by image.

**Object cap.** `smriti-cli objects <folders>`: of the 38 gold pictures, 11 have no object,
16 have one, 7 two, 2 three and 2 five; the event test folder has one picture with six. No
picture reaches the cap of 8, so nothing here says whether 8 is too many or too few. It
stays at 8. A real folder with group photographs is what would test it.

## The two picture models

`smriti-cli eval-floors <folder> short`, on the same folder indexed with each profile.

| | Standard (So400m, 1152) | Light (B/16, 768) |
|---|---|---|
| Pictures alone, English first | 32 | 30 |
| Pictures alone, Bengali first | 27 | 26 |
| With captions and keywords, no floors, English / Bengali | 29 / 26 | 29 / 26 |
| With the defaults, English / Bengali | 30 / 28 | 28 / 26 |
| Search by image, the picture itself and a smaller copy | 38 / 38 | 38 / 38 |
| Query encoder | 416 ms | 118 ms |
| Median text query in the gold run | 1010 ms | 427 ms |

So400m is ahead by two English queries and one Bengali one when the picture list stands
alone, and costs 0.3 s more a query. **Decision: So400m stays the standard profile's model
and B/16 the light one's.** The gap is small enough that the light profile is a real
choice on a PC where queries feel slow.

## Similarity floors

`smriti-cli eval-scores <folder>` prints the scores behind the results: of the pictures that
answer a query, of the others, and of the best picture for 16 queries about things no gold
picture shows (`eval/absent.tsv`).

Picture list, English queries (cosine similarity):

| | Standard | Light |
|---|---|---|
| Pictures that answer the query: lowest / 10 % / median | 0.021 / 0.091 / 0.130 | 0.043 / 0.113 / 0.137 |
| Other pictures: median / 90 % / highest | -0.002 / 0.045 / 0.106 | 0.030 / 0.065 / 0.134 |
| Best picture for an absent query: lowest / median / highest | 0.008 / 0.036 / 0.079 | 0.029 / 0.050 / 0.089 |

Caption list (BGE-M3, the same in both profiles):

| | English | Bengali |
|---|---|---|
| Captions of pictures that answer the query: lowest / 10 % / median | 0.365 / 0.584 / 0.759 | 0.295 / 0.525 / 0.680 |
| Other captions: median / 90 % / highest | 0.463 / 0.565 / 0.834 | 0.438 / 0.554 / 0.697 |
| Best caption for an absent query: lowest / median / highest | 0.512 / 0.574 / 0.657 | 0.397 / 0.489 / 0.601 |

What the spreads say. No score separates "this picture answers the query" from "the best
of a folder that has no answer": a right picture can score 0.04 and the best wrong one 0.08.
So the app cannot say "nothing matches" from the scores, and no floor is high enough to try.
A low floor can only remove what is certainly unrelated.

The grid (`smriti-cli eval-floors <folder>`, standard profile, default weights):

| Picture floor | Caption floor | English first | Bengali first | Pictures returned for an absent query |
|---|---|---|---|---|
| none | none | 29 | 26 | 38.0 |
| none | 0.5 | 30 | 27 | 13.9 |
| none | 0.55 | 30 | 28 | 11.3 |
| none | 0.6 | 30 | 27 | 10.8 |
| 0.02 | none | 29 | 26 | 38.0 |
| 0.02 | 0.5 | 30 | 27 | 9.0 |
| 0.02 | 0.55 | 30 | 28 | 5.6 |
| 0.02 | 0.6 | 30 | 27 | 4.8 |

Without a floor the caption list holds every described picture, however far its caption is
from the query, and rank fusion gives each of them a share; that is what pulled right
pictures down. **Adopted: a caption counts from 0.55, a picture from 0.02 (standard) or 0.04
(light).** On the light profile the same floors gave 28 and 26 against 29 and 26 without
them: one English query worse, within noise, with 4.0 pictures instead of 38 for an absent
query.

The picture floor was measured with English words. A Bengali query that could not be put
into English (the translation model is not installed) scores lower, down to -0.04 for a
right picture, so it is not cut. An API embedding space has its own scores and is not cut
either.

## List weights

`smriti-cli eval-weights <folder>`: fusion by rank, the picture list at 1, no floors.
English first / Bengali first:

| | Keywords 0 | 0.15 | 0.3 | 0.5 | 1 |
|---|---|---|---|---|---|
| Captions 0 | 32 / 27 | 31 / 27 | 31 / 27 | 30 / 27 | 29 / 27 |
| Captions 0.15 | 30 / 27 | 29 / 27 | 29 / 27 | 28 / 27 | 27 / 27 |
| Captions 0.3 | 30 / 26 | 29 / 26 | 29 / 26 | 28 / 26 | 27 / 26 |
| Captions 0.5 | 30 / 26 | 29 / 26 | 29 / 26 | 28 / 26 | 27 / 26 |
| Captions 1 | 28 / 27 | 28 / 27 | 28 / 27 | 28 / 27 | 27 / 27 |

Fusion by score at the default weights: 30 / 27.

By type of query, the picture list alone against the old default (captions 0.3, keywords
0.3, no floors), both languages together: scene 37 of 40 both ways, object 10 of 10 against
8, text 7 of 8 against 6, kind 5 of 6 against 4.

On this set every added list lowers the score, for every type of query: SigLIP 2 already
puts the right picture first for all 32 English queries, so the other lists can only
disturb it. Since Phase 5b a Bengali query is also searched in English, so captions no
longer help Bengali here either (they did in Phase 4: 24 to 27).

**Decision: the weights stay at 1, 0.3 and 0.3, and no weights per type of query.** The
set has 4 queries about words in a picture, none about a file name, a place or a person's
name written in a caption, and those are what the caption and keyword lists are for. Taking
them out on this evidence would fit the app to 38 pictures. With the floors the defaults
score 30 and 28, two English queries below the picture list alone and one Bengali query
above it. **This is the default with the weakest evidence, and it is to be measured again
on a real folder.**

## Similar shots

Added after Phase 8. Pictures taken at most 120 seconds apart whose whole-picture DINOv2
vectors have a cosine of 0.75 or more are put into one set (`crates/core/src/similar.rs`).
A set can grow through a chain: the first picture like the second, the second like the third.

How the threshold was chosen:

| Pairs | Cosine |
|---|---|
| 561 pairs of unrelated real photos (the events test folder) | highest 0.62; 4 pairs at 0.5 or more |
| 12 real photos, each with 7 simulated repeat shots: shifted 3% and 8%, panned 15% and 30%, zoomed, tilted 5 degrees, mirrored | of the 322 pairs at 0.6 or more, 320 are at 0.75 or more and 313 at 0.8 or more |

With no time window at all, a threshold of 0.8 gave exactly the 12 sets and joined no two
different photos. 0.75 sits in the empty stretch between the two groups, and the 120-second
window is a second guard.

What this does not show: the repeat shots are simulated from one file each. In real repeat
shots people and things move between pictures, which lowers the cosine, so real sets may be
split more often than here. No real burst photos were available to measure.

Cost: each picture is compared only with those taken in the 120 seconds before it (at most
48), so the work grows with the folder and not with its square. On the 94-picture folder the
step took under 0.1 s.

```
smriti-cli similar-shots <folder> [threshold] [window seconds, 0 = ignore time]
```

## Not done

- **DINOv2-base against DINOv3 ViT-B.** DINOv3 is under Meta's own licence and its files are
  behind a form that asks for contact details. The licence has to be read and accepted by
  KorpusTech before the files are downloaded, so nothing was fetched or measured.
- **A real photo folder.** Every quality number above comes from 38 pictures.
- **Recall of the smaller vectors at 350,000 and 1,000,000 real vectors.**

## How to run the measurements again

```
smriti-cli bench-vectors 43750 8 1152        exact search at 350,000 vectors
smriti-cli bench-quant <folder> sem          8-bit and 1-bit vectors with a second look
smriti-cli objects <folder>[,<folder>]       objects per picture
smriti-cli eval-weights <folder>             grid of list weights, objects in the ranking
smriti-cli eval-scores <folder>              the scores behind the floors
smriti-cli eval-floors <folder>              grid of floors
smriti-cli eval-floors <folder> short        the defaults, no floors, pictures alone
smriti-cli eval <folder>                     the gold set with the defaults
```

Add `--light` for the light profile, on a folder indexed with it.
