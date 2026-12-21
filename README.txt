counts_v2.json.gz   token, word, character and byte counts per sentence, FLORES+ devtest and dev, seven tokenizers
count_tokens.py     builds the counts file (the Llama and Gemma tokenizers need a Hugging Face login)
cost_ratios.py      cost ratios with bootstrap intervals, rank agreement, Latin-script ranks
rank_shifts.py      rank shifts, words-per-sentence statistics, one row per language, premium threshold and top-k overlap
grammar_index.py    Grambank index and its correlations, with cut-off sensitivity; downloads Grambank, Glottolog and WALS
second_corpus.py    words-per-sentence ratio on NTREX-128 against FLORES+; downloads NTREX-128
output/             output of the analysis scripts

python cost_ratios.py counts_v2.json.gz
python rank_shifts.py counts_v2.json.gz
python grammar_index.py counts_v2.json.gz
python second_corpus.py counts_v2.json.gz

FLORES+ commit 678db6d442be1fba659c835c24dffb50e079ce38
WALS release 2020.6 (tag v2020.6 of cldf-datasets/wals)
Grambank and Glottolog: master branch on 20 December 2026
NTREX-128: main branch of MicrosoftTranslator/NTREX on 20 December 2026

Code under the MIT licence (LICENSE). Derived data (counts_v2.json.gz, output/) under CC BY 4.0. FLORES+ is CC BY-SA 4.0, NTREX-128 CC BY-SA 4.0, Grambank, Glottolog and WALS CC BY 4.0.
