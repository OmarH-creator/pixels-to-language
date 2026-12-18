# Phase 2 model comparison

Our attention LSTM matched the human bird descriptions more closely than BLIP. Our U-Net came closer to the original colors than Zhang's model or leaving the photos gray. These results apply to the CUB-200-2011 test photos.

## Image captioning

We compared our LSTM with attention against [BLIP Base](https://huggingface.co/Salesforce/blip-image-captioning-base) on 5,794 test photos. Both used the same [scoring code](src/evaluation/caption_metrics.py) and human captions. We used the team's [reported LSTM results](https://github.com/OmarH-creator/pixels-to-language/blob/ee91834f2c928e7d66718dbed637da5095648d00/README.md) and ran BLIP without extra training.

| Method | BLEU-4 ↑ | ROUGE-L ↑ | Different captions |
|---|---:|---:|---:|
| Our LSTM with attention | 0.500 | 0.616 | 718 |
| BLIP Base | 0.053 | 0.314 | 1,708 |
| Same sentence for every photo | 0.606 | 0.717 | 1 |

Higher scores mean more overlap with the human descriptions. BLEU-4 checks groups of up to four words. ROUGE-L checks how many words appear in the same order, allowing gaps. Neither score is an accuracy percentage.

**Why the scores differ.** Our LSTM trained on bird descriptions, so it could learn the wording people use for beaks, feathers and wings. BLIP sometimes described the whole scene. For example, on one black-footed albatross photo, BLIP wrote “a bird flying over the ocean with a bird in the background”. A human described the bird's dark gray color, curved beak and long wings.

**What the scores miss.** One fixed sentence scored higher than both models even though it ignored the photo. Many human descriptions use similar phrases. BLIP also produced more varied captions. We recommend the LSTM for matching the bird descriptions, but these scores alone cannot tell us whether every detail is correct.

## Image colorization

We ran our U-Net and [Zhang's ECCV16 model](https://github.com/richzhang/colorization) on the same 5,790 test photos. We left out four originally grayscale photos because they had no true colors to check.

We averaged the red, green and blue channels to make one gray input for both models. We also scored the gray image itself to see whether adding color helped. We compared each result with the original 288 × 288 RGB photo using pixel values from 0 to 1, then averaged the scores across photos.

| Method | PSNR in dB ↑ | MAE ↓ |
|---|---:|---:|
| Our U-Net | **24.61** | **0.0489** |
| Zhang ECCV16 | 21.67 | 0.0646 |
| Grayscale input | 23.61 | 0.0584 |

Higher PSNR means the result is closer to the original image. Lower MAE means a smaller average error in the color values. U-Net improved both scores over grayscale. Zhang scored worse than leaving the images gray on both measures.

**Why the scores may differ.** U-Net trained on bird photos using the same method to make gray inputs. We used Zhang's pretrained model without extra training on these birds. This may have helped U-Net. We did not test the effect of training data separately.

**What the scores miss.** A gray photo can have several realistic color versions. The scores reward matching the original, and a large background can hide errors on a small beak. In the horned puffin example, U-Net missed the orange beak and Zhang added yellow to the white face.

We recommend U-Net because it had the lowest color error and highest PSNR. Use the scores above for the comparison. The earlier runs used different grayscale methods and calculated PSNR differently.
