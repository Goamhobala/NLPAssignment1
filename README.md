# NLP Assignment 1

## BPE

A Python tool to perform byte-pair encoding on a latin-script text data in the `.jsonl` format.

The tool expects data in this format:

```json
{text: "Maolah kako tisowanan!", ... other fields},
{text: "O Pangcah kiso?", ... other fields},
...
```

## Flags

**Example Usage:**

```python
python3 bpe.py --train_file "data/xho/train.jsonl" --output_file "test.jsonl" --vocab_size 1000 --cached_bpe_path="./data/xho/bpe_cached.json" --output_format "jsonl" --encode_file "data/xho/train.jsonl"
```

- `--train_file`: path to training file
- `--output_file`: path to output the tokenised text
- `--vocab_size`: the target vocabulary size, default is 1000
- `--cache_trained_bpe`: default to true
- `--cached_bpe_path`: path to cache the trained bpe merges.
- `--encode_file`: path to the file to be encoded
- `--output_format`: either as a `jsonl` that reflects the original format, or `txt` as a wall of text

## Languages

- IsiXhosa
- Oromo

### IsiXhosa

IsiXhosa is an agglutinative (can concatenate affixes (subwords) with a root to form words) Nguni language belonging to the Niger-Congo language family, spoken in South Africa

- SVO (subject verb object e.g. I eat food)
- Vowel length: not indicated in writing
- Tonal: but not indicated in writing
- Agglutinative: On the prefix and suffix sides

### Oromo

Oromo is an Afro-Asiatic macrolanguage with a standard Latin-script writing system (Qubee) spoken in Ethiopia.

- SOV
- Gemination (length of the consonant sound, which often indicates different meanings) is orthographic (indicated in the writing system), so like "k" vs "kk" (p.g. 14, GSWO)
- Vowel length: "a" vs "aa"
- Agglutinative, but more on the suffix side

### References

- Reference: https://www.semanticscholar.org/paper/A-grammatical-sketch-of-written-Oromo-Griefenow-Mewis/d645671ded77737e15f4049f6bd40752052c741c (GSWO)
- Download Link: https://annas-archive.gl/md5/2245637b516f1f77f4a6c0e0c25b0eb9

## Requirements.txt

requirements.txt can be created from

```bash
uv export --format requirements-txt --output-file requirements.txt

```
