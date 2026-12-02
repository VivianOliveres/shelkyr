"""Scoring of replay runs against the labelled incidents: the ONE definition of the metrics.

`scoring.detection` is the pure core (no IO, no label reader); `scoring.labels` is the only
reader of the labels; `scoring.replay_run` is step 6 of a replay; `scoring.experiment_result`
pools the runs of an experiment into its result (`scoring.aggregate`); `scoring.day_roles` is
the role of each dataset day and the eval guard; `scoring.calibrate_nab`
reports the weight at which a random detector would score 0 on the day scenarios. The
replayer's publishing code reaches none but the pure core
(`tests/unit/test_replayer_labels_guard.py`).
"""
