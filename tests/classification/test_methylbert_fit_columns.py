"""MethylBert must declare every column its data preparation reads."""

import unittest
from unittest.mock import patch


class TestMethylBertRequiredFitColumns(unittest.TestCase):
    def _classifier(self):
        from syto.classification.classifiers.methylbert import MethylBert

        # __init__ loads a foundation model; only required_fit_columns is under
        # test, so build the object without running it.
        clf = MethylBert.__new__(MethylBert)
        clf.num_grg_labels = 50
        return clf

    def test_ctype_column_is_declared_alongside_a_custom_grg_column(self):
        """prepare_methylbert_list() reads dmr_ctype_label whatever grg_label_column is.

        With grg_label_column pointing elsewhere (a block cluster, say), the
        columnar loader would otherwise project the ctype column away and the
        fit would die during data preparation.
        """
        cols = self._classifier().required_fit_columns(
            {"training": {"grg_label_column": "cluster_label"}}
        )
        self.assertIn("cluster_label", cols)
        self.assertIn("dmr_ctype_label", cols)
        for col in ("input_ids", "methylation_ids", "original_label"):
            self.assertIn(col, cols)

    def test_default_grg_column_is_not_duplicated(self):
        cols = self._classifier().required_fit_columns({"training": {}})
        self.assertEqual(cols.count("dmr_ctype_label"), 2)  # same name, deduped later
        from syto.classification.fit_data import resolve_fit_columns

        resolved = resolve_fit_columns(cols, cols + ["split"])
        self.assertEqual(resolved.count("dmr_ctype_label"), 1)


if __name__ == "__main__":
    unittest.main()


class _StopAfterPrep(Exception):
    pass


class TestMethylBertBinaryMode(unittest.TestCase):
    """Two classes means "on-target vs not" only for hard labels."""

    def _is_binary_for(self, soft_labels, binary_on_target=None):
        import pandas as pd
        from syto.classification.classifiers.methylbert import MethylBert

        clf = MethylBert.__new__(MethylBert)
        clf.num_labels, clf.soft_labels, clf.seq_len = 2, soft_labels, 150
        if binary_on_target is not None:
            clf.binary_on_target = binary_on_target
        with patch(
            "syto.classification.classifiers.methylbert.prepare_methylbert_list",
            side_effect=_StopAfterPrep,
        ) as prep:
            with self.assertRaises(_StopAfterPrep):
                MethylBert.fit_classificaton.__wrapped__(
                    clf, train_df=pd.DataFrame(), track_with_mlflow=False
                )
        return prep.call_args.kwargs["is_binary"]

    def test_two_class_soft_labels_are_not_binarized(self):
        self.assertFalse(self._is_binary_for(soft_labels=True))

    def test_two_class_hard_labels_keep_binary_mode(self):
        self.assertTrue(self._is_binary_for(soft_labels=False))
        self.assertTrue(self._is_binary_for(soft_labels=False, binary_on_target=True))

    def test_binary_on_target_false_trains_on_the_label_itself(self):
        self.assertFalse(self._is_binary_for(soft_labels=False, binary_on_target=False))

    def test_plain_two_class_labels_reach_the_chunks(self):
        import pandas as pd
        from syto.classification.classifiers.methylbert import prepare_methylbert_list

        df = pd.DataFrame(
            {
                "input_ids": ["ACGTACGTAC"],
                "methylation_ids": ["2120222122"],
                "label": [1],
                "original_label": [1],
                "dmr_label": [5],
                "dmr_ctype_label": [0],
            }
        )
        rows = prepare_methylbert_list(df, "dmr_label", is_binary=False)
        self.assertEqual(rows[1][rows[0].index("ctype")], 1)

    def test_load_forwards_binary_on_target(self):
        from syto.classification.classifiers.methylbert import MethylBert

        with patch.object(MethylBert, "__init__", return_value=None) as init:
            MethylBert.load("p", num_labels=2, binary_on_target=False)
        self.assertFalse(init.call_args.kwargs["binary_on_target"])

    def test_two_class_soft_labels_reach_the_chunks(self):
        import pandas as pd
        from syto.classification.classifiers.methylbert import prepare_methylbert_list

        df = pd.DataFrame(
            {
                "input_ids": ["ACGTACGTAC"],
                "methylation_ids": ["2120222122"],
                "soft_label": [[0.3, 0.7]],
                "original_label": [1],
                "dmr_label": [5],
                "dmr_ctype_label": [0],
            }
        )
        rows = prepare_methylbert_list(df, "dmr_label", soft_labels=True)
        header = rows[0]
        self.assertEqual(rows[1][header.index("ctype")], [0.3, 0.7])
        self.assertEqual(rows[1][header.index("grg_label")], 5)
