# How P-Accept finds comparable papers

**The new search found cited papers more often in the 40-paper shortlist.** The improvement in the first ten results remains uncertain. We tested the catalog ranking before downloading PDFs. PDF availability, duplicate checks and the final relevance audit can change which ten papers reach evaluation.

## What changed

The earlier search matched the draft against accepted titles, keywords and subject areas by TF-IDF cosine similarity. For [ICLR 2026 and 2027](../DATA_SOURCES.md#offline-peer-search-indexes), the new [search](../src/p_accept/peer_search.py) also uses terms derived from accepted abstracts.

- **60% keyword match.** BM25 rewards distinctive words and phrases, emphasizes titles and limits the benefit of repeating a term.
- **40% topic match.** Sentence cues group the first 3,000 characters of each abstract by research problem, method and evaluation. A projection learned from terms that occur together in accepted abstracts compares those parts with weights of 55%, 30% and 15%. Missing query parts drop out.

Search runs locally. Catalogs without an index use BM25 alone. Peer selection stays separate from the acceptance calculation.

## What we measured

We searched using each ICLR 2027 draft's title and abstract. A **hit** means at least one paper cited in the draft appeared among the first ten or forty results. The bibliography supplied the test labels only. For example, retrieving one of three cited papers counts as a hit and gives that query 33% recall.

The confirmation sample contained 300 new drafts with 357 identified citations to 243 accepted ICLR 2027 papers. Each row counts drafts with a hit. The middle rows isolate what each addition contributed.

| Search method | First 10 · primary | First 40 · secondary |
|---|---:|---:|
| Previous TF-IDF search | 73 (24.3%) | 129 (43.0%) |
| BM25 on the same metadata | 75 (25.0%) | 128 (42.7%) |
| BM25 with abstract terms | 81 (27.0%) | 156 (52.0%) |
| Full hybrid search | **86 (28.7%)** | **165 (55.0%)** |

For the first ten, 33 drafts gained a hit and 20 lost one. The difference was **+4.3 percentage points** (95% interval −0.3 to +9.3). At forty, the difference was **+12.0 points** (+7.3 to +16.7). We calculated the 95% intervals using 10,000 paired bootstrap samples of whole queries. Abstract terms accounted for most of the shortlist gain. The extra benefit of the topic projection alone remains uncertain.

### Sampling and limits

We matched unique accepted titles of at least seven words in extracted reference sections after normalizing punctuation and case. We excluded self-matches, duplicate titles, near-identical candidate and catalog titles, and citations whose full title already appeared in the query. Each draft needed at least one detectable citation.

For same-year tests we excluded all queries in the accepted catalog. These drafts can include withdrawals and other outcomes besides rejection. The test favors longer titles and work already available as preprints. A citation may point to a dataset or a baseline. We did not test author judgments of comparability, acceptance accuracy or transfer to ICML or ACL.

Two earlier exploratory samples shared 18 drafts. With 2026 peers, 55 of 150 drafts had a hit in the first ten under the old search and 70 under the hybrid. The 2027 catalog test improved from 22 to 28 of 100. We excluded both sets before selecting the 300 confirmation queries with a new seed. [Aggregate counts, recall and intervals](../results/v43/search.json) are available for all three samples.

## Reproduce offline

Use Bash from the repository root with the project dependencies installed and commit `a5103de` available locally. The [evaluation script](../experiments/evaluate_peer_search.py) needs the archived [query metadata and text](../DATA_SOURCES.md#offline-peer-search-indexes) under `data/raw/iclr_pool`. The bundled indexes are ready to use. Keep the temporary directory private because it contains paper IDs and matches.

```bash
pool="$PWD/data/raw/iclr_pool"
work=$(mktemp -d)
export P_ACCEPT_PRESETS_DIR="$PWD/data/presets"
mkdir "$work/old"
git archive a5103de src/p_accept | tar -x -C "$work/old"

evaluate_search() {
  local source=$1 sample=$2 year=$3
  shift 3
  PYTHONPATH="$source" python experiments/evaluate_peer_search.py \
    --pool "$pool" --out "$work/$sample" --ref-year "$year" "$@"
}

old="$work/old/src"
evaluate_search "$old" prior 2026 --freeze --size 150
evaluate_search "$old" same 2027 --freeze --size 100
evaluate_search "$old" confirm 2027 --freeze --size 300 --seed 43028 \
  --exclude "$work/prior/queries.json" --exclude "$work/same/queries.json"

for sample in prior same confirm
do
  year=2027
  if [[ $sample == prior ]]
  then
    year=2026
  fi
  evaluate_search "$old" "$sample" "$year" --run baseline
  evaluate_search src "$sample" "$year" --run hybrid --compare baseline
  evaluate_search src "$sample" "$year" --run bm25_metadata --ablation metadata --compare baseline
  evaluate_search src "$sample" "$year" --run bm25_terms --ablation terms --compare baseline
done
```
