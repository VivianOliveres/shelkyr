"""Root-cause explainers: given a trigger time and the instant they may read up to, ranked
candidates (`scoring.supplied_trigger.Explainer`). Components under test: no module of this
package reaches the label reader or the exclusions (`tests/unit/test_replayer_labels_guard.py`);
what one is fitted on arrives as values, from the scoring side.
"""
