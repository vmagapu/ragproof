+++
id = "0001"
title = "ragproof v0.2: find out why an answer was missed, and compare fixes fairly"
tier = "T3"
+++

## Intent

Say a support bot searches your policy documents. A customer asks "Can I return an opened box?" and the bot gets it wrong. The policy does cover it. So what broke? Perhaps the rule was cut in half between two chunks, the pieces of text that get searched. Perhaps the right chunk came 14th and the bot only read the first 5. Each cause needs a different fix, and ragproof v0.1 only says "missed".

v0.2 names the cause of every miss. It then runs the same questions against several setups, such as different chunk sizes, and says which one is really better, or that there is no clear winner.

## Limits

- No required dependencies, and no network access except through the embedder you supply.
- Python 3.10 or later.
- The same documents, questions and settings always give the same result.

## Assumptions

- A question is labeled with a quote from the document that answers it, not a chunk ID. IDs change whenever the chunk size does.
- Setups are compared on the same number of words, not the same number of chunks. In our [test](spikes/0001-fair-comparison.py), 400-word chunks looked best by top 5 (79%), but found only 50% of answers within 600 words. 200-word chunks found 68%.
- The default budget is 1,000 words.
- Splitting by heading and paragraph is an option, not the default. It did not beat plain splitting in our test.
- The index is one SQLite file. It is rebuilt in full when documents change.
- Intervals come from evalgate, as an optional install.

## Acceptance criteria

- AC1: Every miss gets one cause: not in the documents, split across chunks, removed by a filter, or ranked too low, with its rank.
- AC2: Questions are labeled by quote. Differences in spacing and line breaks do not matter.
- AC3: Every setup in a comparison gets the same word budget.
- AC4: A comparison shows each setup's change from a chosen baseline with a 95% interval, widened for the number of setups tried. It names a winner only when the interval excludes zero.
- AC5: Structural splitting never mixes two sections, and cuts a paragraph or table row only if it alone exceeds the limit. Each table chunk repeats the header row.
- AC6: Every chunk records its headings and its exact position in the source.
- AC7: A saved index gives the same results as a fresh one. Loading fails if the embedder differs, and warns if documents changed.
- AC8: Metadata filters apply before ranking, so a filtered search still fills its budget.
- AC9: Hybrid results keep their BM25 and vector scores, and the refusal floor names which one it uses.
- AC10: `index`, `search` and `compare` work as commands, and exit with an error when something could not be measured.

## Failure cases

- **The questions are too easy.** People write them using the document's own words, so scores look high. The README must say to use real user questions.
- **Too few questions.** Most differences will then be "no clear winner". That is the honest answer, and the fix is more questions.
- **A mistyped quote looks like a missing document.** The report shows the quote, so a person can check it.

## Out of scope

Checking each claim in an answer, document versions by date, reranking, Postgres, partial index updates, and PDF or HTML files.
