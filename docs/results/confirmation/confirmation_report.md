# Locked confirmation, Tier A (docs/confirmation_claims.md)

595 SnapUGC videos never used before; frozen models applied unchanged (SHA-256 de324ab9bb96...).

| Claim | Verdict |
|---|---|
| A1 CLIP image > metadata | **confirmed** |
| A2 scene labels > metadata | **confirmed** |
| A3 sound adds to vision | **inconclusive** |
| A4 words add nothing beyond metadata | **refuted** |
| A5 hook directions replicate | **confirmed** |

## Frozen models vs metadata

| feature_set | spearman | spearman_lo | spearman_hi | gain_vs_baseline | gain_lo | gain_hi |
|---|---|---|---|---|---|---|
| metadata | 0.128 | 0.047 | 0.208 | 0.000 | 0.000 | 0.000 |
| scene_labels | 0.386 | 0.308 | 0.456 | 0.258 | 0.160 | 0.361 |
| clip_image | 0.538 | 0.474 | 0.596 | 0.410 | 0.319 | 0.500 |
| onscreen_text | 0.204 | 0.125 | 0.281 | 0.077 | -0.025 | 0.172 |
| title_meaning | 0.226 | 0.142 | 0.309 | 0.098 | 0.021 | 0.179 |
| audio_ast | 0.349 | 0.274 | 0.420 | 0.221 | 0.123 | 0.315 |

## Does sound add to vision?

| feature_set | spearman | spearman_lo | spearman_hi | gain_vs_baseline | gain_lo | gain_hi |
|---|---|---|---|---|---|---|
| clip_image | 0.538 | 0.474 | 0.596 | 0.000 | 0.000 | 0.000 |
| avg(clip_image,audio_ast) | 0.524 | 0.455 | 0.585 | -0.014 | -0.051 | 0.022 |

## Hook directions: 15/17 as predicted (one-sided sign test p = 0.0012)

| feature | predicted | rho | as_predicted |
|---|---|---|---|
| meme_hook | + | 0.352 | True |
| ocr_has_text_hook | + | 0.183 | True |
| ocr_words_hook | + | 0.201 | True |
| sports_hook | + | 0.222 | True |
| loud_first1s | + | 0.148 | True |
| tag_speech_hook | + | 0.088 | True |
| tag_laughter_hook | + | 0.086 | True |
| visual_change_hook | + | 0.142 | True |
| silence_frac_first2s | - | -0.155 | True |
| time_to_speech_s | - | -0.139 | True |
| face_closeup_hook | - | -0.127 | True |
| dark_hook | - | -0.098 | True |
| nature_hook | - | -0.097 | True |
| food_hook | - | -0.076 | True |
| indoors_hook | - | 0.018 | False |
| tag_singing_hook | - | -0.075 | True |
| dancing_hook | - | 0.019 | False |
