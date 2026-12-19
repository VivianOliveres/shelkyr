"""Scoring of replay runs against the labelled incidents: the ONE definition of the metrics.

`scoring.detection` is the pure core (no IO, no label reader); `scoring.labels` is the only
reader of the labels; `scoring.replay_run` is step 6 of a replay; `scoring.experiment_result`
pools the runs of an experiment into its result (`scoring.aggregate`); `scoring.day_roles` is
the role of each dataset day and the eval guard; `scoring.calibrate_nab`
reports the weight at which a random detector would score 0 on the day scenarios.
`scoring.root_cause` is the pure core of the explainer's score (its closed lists, its
candidate), `scoring.supplied_trigger` the stage of a trigger supplied at t0,
`scoring.explainer_result` the explainer's result there (`just score-explainer`),
`scoring.end_to_end` the stage of the detector's detections and `scoring.end_to_end_result`
the result there (`just score-end-to-end`). The
replayer's publishing code reaches none but the pure core
(`tests/unit/test_replayer_labels_guard.py`).
"""
