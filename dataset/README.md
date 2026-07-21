# Dataset Information

This project was trained on a custom and crowdsourced multilingual speech dataset containing 873 audio recordings.

## Class Distribution

| Language | Samples | Dataset Share |
|---|---:|---:|
| Urdu | 285 | 32.65% |
| English | 262 | 30.01% |
| Urdu-English Code-Switched Mix | 233 | 26.69% |
| Arabic | 93 | 10.65% |
| **Total** | **873** | **100%** |

## Availability

The raw audio dataset is not included in this public repository because it contains human voice recordings and may involve privacy, speaker consent, licensing, and repository-size considerations.

The dataset may be made available for academic review upon reasonable request, subject to contributor consent and source-license restrictions.

## Audio Format

The processing pipeline converts audio recordings to:

- WAV format
- Mono channel
- 16,000 Hz sampling rate

## Naming Convention

Audio filenames begin with a class prefix:

- `ur-` for Urdu
- `en-` for English
- `ue-` or `mix-` for Urdu-English Code-Switched Mix
- `ar-` for Arabic