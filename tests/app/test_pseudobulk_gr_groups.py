"""The pseudobulk pipeline must generate over the configured GR groups."""

import logging
import unittest

import pandas as pd

from syto.app.pseudobulk_pipeline import PseudoBulkPipeline


def _pipeline(config, grg_label_column="dmr_ctype_label"):
    pipeline = PseudoBulkPipeline.__new__(PseudoBulkPipeline)
    pipeline.config = {
        "substitution_method": "uniform_number",
        "grg_sampling_method": "uniform_multinomial",
        **config,
    }
    pipeline.labels_dict = {0: "N", 1: "T"}
    pipeline.class_label_column = "original_label"
    pipeline.grg_label_column = grg_label_column
    pipeline.logger = logging.getLogger("t")
    return pipeline


class TestGrGroupsMapping(unittest.TestCase):
    def test_default_is_one_group_per_cell_type(self):
        params = _pipeline({})._build_parameters()
        self.assertEqual(params.gr_groups_mapping, {"N_grg": 0, "T_grg": 1})

    def test_names_are_indexed_by_position(self):
        params = _pipeline({"gr_groups": ["N__0", "N__1", "T__0"]})._build_parameters()
        self.assertEqual(params.gr_groups_mapping, {"N__0": 0, "N__1": 1, "T__0": 2})

    def test_count_names_groups_by_index(self):
        params = _pipeline({"gr_groups": 14})._build_parameters()
        self.assertEqual(len(params.gr_groups_mapping), 14)
        self.assertEqual(params.gr_groups_mapping["13"], 13)

    def test_rejects_duplicates_and_bad_types(self):
        for bad in (["a", "a"], [], 0, True, "14"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                _pipeline({"gr_groups": bad})._build_parameters()


class TestFilterKeepsGroupingColumns(unittest.TestCase):
    def test_custom_grg_column_survives_filtering(self):
        df = pd.DataFrame(
            {
                "input_ids": ["ACG"],
                "methylation_ids": ["212"],
                "original_label": [1],
                "dmr_group_label": [7],
                "NCPGS": [1],
                "prediction_0": [0.2],
                "prediction_1": [0.8],
                "unused": [0],
            }
        )
        splits = {"train": df}
        _pipeline({}, grg_label_column="dmr_group_label")._filter_split_columns(splits)
        self.assertIn("dmr_group_label", splits["train"].columns)
        self.assertNotIn("unused", splits["train"].columns)
        self.assertFalse(splits["train"].columns.duplicated().any())


if __name__ == "__main__":
    unittest.main()
