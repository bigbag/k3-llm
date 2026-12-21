# v1.11 — shared KV tiles for verification

Compare the local v1.10 kernel with the shared KV tile on one 32 GiB K3. Use `qwen2`, FP16 KV, SDK 0.2.7, SPINE 0.7.5, eight A100 workers and host cores 0–7. This is a test cycle, not a release.

## Synthetic depth

Median milliseconds for 16 committed tokens after one warm-up and three timed trials. M1 uses 16 greedy calls. M4 uses four verifier calls with all guesses correct. The time excludes draft construction. This is **not** a benchmark of document ingestion, retrieval or real NextN acceptance.

| Attention span | M1 original | M1 shared | M4 original | M4 shared | M4 time saved |
|---:|---:|---:|---:|---:|---:|
| 512 | 837.8 | 839.3 | 393.8 | 394.9 | −0.27% |
| 8192 | 939.2 | 940.6 | 470.6 | 465.0 | 1.20% |
| 32768 | 1142.4 | 1145.0 | 605.3 | 564.4 | 6.75% |
| 65536 | 1394.1 | 1396.5 | 766.3 | 686.9 | 10.37% |

The temporary driver used a 65536-slot allocation with the greedy head. For each span, clear KV and set the position to span minus 32. Reset recurrent state before each pass. Append one seed outside the timer. Save the greedy continuation on the first M1 pass. Require four commits for each M4 call. Check the winner and position after each call. The normal `depth` command does not run this driver.

The [original](data/original.depth) and [matched final](data/aligned.depth) runs had NextN disabled. Both reported 827943168 state bytes and 4047296 bytes of device graph scratch. The new kernel uses more of each worker's existing 384 KiB local allocation, not an extra KV cache. The [prototype](data/tile.depth) used the same tiling. The [first integrated measurement](data/retained.depth) loaded the NextN weights and state. Exclude it from the comparison.

## Real tokens

`K3_NEXTN=1 ./k3.sh check qwen2 8192` gave 42 exact [logit comparisons](data/final.check). The test placed the 384-token boundary at different rows in a four-row draft. It checked acceptance of one to four rows and compared the next decode with the SDK.

The [control](data/cached.base.csv) and [final worker](data/cached.final.csv) used NextN, 8192 slots and the same text prefix. Repeat `The pump is working. ` 800 times. Append a newline and the Python or compass request from the `sustained` group. Alternate the two requests with `cache_prompt` enabled and a 48-token limit. The [worker log](data/cached.final.log) shows seven hits on 3968 cached tokens. All eight answers, counts and stops matched. After warm-up, Python took 1921 vs 1914 ms and prose took 2913 vs 2902 ms. These gains were below 0.4%. The synthetic result does not imply a 10% gain for chat.
