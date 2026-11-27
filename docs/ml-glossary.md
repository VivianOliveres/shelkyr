# ML glossary

For human readers. Nothing loaded into an agent's context refers to this file.

| word | meaning |
|---|---|
| train / tuning / eval set | the set that fits the model / the set every design decision is made on / the set scored once for the reported number |
| gold | the reference labels a model is trained on or scored against |
| annotator | whatever produces labels: a human, or one model with one prompt version |
| positive rate | the share of truly positive items in a set, from its labels |
| base rate | the positive rate of production data |
| predicted positive rate | the share of items a model predicts positive; it needs no labels |
| threshold | the score at or above which an item is predicted positive |
| precision | among the items predicted positive, the share that are truly positive |
| recall | among the truly positive items, the share that were predicted positive |
| F1 | the harmonic mean of precision and recall: high only when both are high |
| ROC-AUC | the probability that a random positive scores above a random negative. 0.5 is random, 1 is perfect; it stays flattering when positives are rare |
| PR-AUC | how well a score ranks positives above negatives, over all thresholds. A random score gets about the positive rate |
| kappa | Cohen's kappa: agreement between two sets of labels, corrected for chance. 0 is chance, 1 is identical |
| calibration | whether a predicted probability of 0.8 is right about 80% of the time |
| confidence interval (bootstrap) | the range the metric takes when the eval set is resampled with replacement many times |
| baseline | the score of a trivial model (always the majority class, or a linear model on simple features) that any real model must beat |
| sample weight | how many production items one row of a subsampled set stands for |

## Detection and root cause analysis

The project's own terms (incident, t0, detection window, replay clock, pollution, ...) are
in the glossary of `CLAUDE.md`. These are the general ones.

| word | meaning |
|---|---|
| point / contextual / collective anomaly | one abnormal value / a value abnormal only in its context (time of day, load) / a sequence abnormal as a whole though each point looks fine |
| change point | the moment a series changes regime (its level or variance), as opposed to one outlying value |
| residual | what remains of a series once trend and seasonality are removed; where anomalies are usually looked for |
| robust z-score | the distance of a value from the median, in units of the median absolute deviation (MAD); outliers do not distort it the way they distort a mean and a standard deviation |
| point adjustment | counting a whole labelled anomaly segment as found when one point in it is flagged; it inflates scores and is not used here |
| log template | a log line with its variable parts masked; counting templates over time turns logs into series |
| golden signals | latency, traffic, errors, saturation: the four series that describe a service from its users' side |
| symptom / cause | what is visibly broken / why; one layer's cause is the next layer's symptom |
| dependency graph | which component calls or runs on which; here it can be rebuilt from the traces |
| top-k accuracy (AC@k) | the share of incidents whose true root cause is among the first k candidates |
| MRR | mean reciprocal rank: the average of 1 / rank of the first correct candidate |
| MTTD / MTTR | mean time to detect / to resolve |
| backtest | running the system on past data it is not allowed to have seen ahead of time |
