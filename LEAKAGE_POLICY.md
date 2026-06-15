# Leakage Policy

This project treats leakage prevention as part of the experimental protocol, not as a post-hoc note.

## Never Used As Model Inputs

- subject id;
- book/session id;
- run id;
- row index;
- item id;
- raw text string;
- character count;
- raw reading duration;
- eye sample count;
- labels derived from test data.

## Split Rules

The blocked protocol groups all subject repetitions of the same `item_id` into the same split. The leakage audit JSON must show zero overlap between train, validation, and test item sets.

## Negative Sampling Rules

Pairwise and retrieval negatives are sampled only from the same split, same book, exact same character length, and different text item. Samples without such a candidate are dropped from pair/retrieval evaluation rather than relaxed to an easier negative.

## Label Rules

Semantic-load thresholds are fitted only on training data and then applied unchanged to validation and test data. Text/BERT vectors are not used as input to predict the semantic-load label.
