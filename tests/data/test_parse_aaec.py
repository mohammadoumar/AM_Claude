import pytest
from argmining.data.parse_aaec import parse_ann_file, parse_essay_pair, load_split

ANN_CONTENT = """\
T1\tMajorClaim 0 50\twe should prioritize cooperation in education
T2\tClaim 51 110\tcooperation builds interpersonal skills
T3\tPremise 111 200\tteam work teaches listening and compromise
R1\tsupports Arg1:T2 Arg2:T1
R2\tsupports Arg1:T3 Arg2:T2
"""

TXT_CONTENT = "we should prioritize cooperation in education. cooperation builds interpersonal skills. team work teaches listening and compromise."


def test_parse_ann_components(tmp_path):
    ann_file = tmp_path / "essay001.ann"
    ann_file.write_text(ANN_CONTENT)
    components, relations = parse_ann_file(ann_file)
    assert len(components) == 3
    assert components[0]["id"] == "T1"
    assert components[0]["type"] == "MajorClaim"
    assert components[1]["type"] == "Claim"
    assert components[2]["type"] == "Premise"


def test_parse_ann_relations(tmp_path):
    ann_file = tmp_path / "essay001.ann"
    ann_file.write_text(ANN_CONTENT)
    components, relations = parse_ann_file(ann_file)
    assert len(relations) == 2
    assert relations[0]["source"] == "T2"
    assert relations[0]["target"] == "T1"
    assert relations[0]["type"] == "Support"


def test_parse_essay_pair(tmp_path):
    ann_file = tmp_path / "essay001.ann"
    txt_file = tmp_path / "essay001.txt"
    ann_file.write_text(ANN_CONTENT)
    txt_file.write_text(TXT_CONTENT)
    essay = parse_essay_pair(txt_file, ann_file, essay_id="essay001")
    assert essay["essay_id"] == "essay001"
    assert len(essay["arguments"]) == 3
    assert len(essay["relations"]) == 2
    # arguments are 1-indexed
    assert essay["arguments"][0]["id"] == 1
    assert essay["arguments"][0]["type"] == "MajorClaim"
    # relations use integer indices
    assert essay["relations"][0]["source"] == 2  # T2 → index 2
    assert essay["relations"][0]["target"] == 1  # T1 → index 1


def test_load_split_from_txt_ann(tmp_path):
    # Create a split file and corresponding .txt/.ann files
    ann_content = "T1\tMajorClaim 0 20\tcooperation is key\nR1\tsupports Arg1:T1 Arg2:T1\n"
    txt_content = "cooperation is key in education."
    (tmp_path / "essay001.ann").write_text(ann_content)
    (tmp_path / "essay001.txt").write_text(txt_content)
    split_file = tmp_path / "split.txt"
    split_file.write_text("essay001\n")
    essays = load_split(tmp_path, split_file)
    assert len(essays) == 1
    assert essays[0]["essay_id"] == "essay001"
    assert len(essays[0]["arguments"]) == 1


def test_load_split_warns_on_missing(tmp_path, caplog):
    import logging
    split_file = tmp_path / "split.txt"
    split_file.write_text("missing_essay\n")
    with caplog.at_level(logging.WARNING):
        essays = load_split(tmp_path, split_file)
    assert len(essays) == 0
    assert "missing_essay" in caplog.text
