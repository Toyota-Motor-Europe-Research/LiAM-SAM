"""Regression coverage for NumPy-valued detector results in public exports."""
import json
import numpy as np
import pytest
from liam_sam.benchmarks.common import export_bdd, export_mot
from liam_sam.benchmarks.bdd100k.normalize_annotations import normalize_frames


def state(category):
    index, track = np.int64(0), np.int64(73)
    return {'frame_names': {index: 'video-0000001.jpg'}, 'detections': {'matched': {
        'bboxes': {index: {track: np.array([1.125, 2.25, 8.5, 11.75], dtype=np.float32)}},
        'scores': {index: {track: np.float64(0.875)}}, 'categories': {index: {track: category}}}}}


@pytest.mark.parametrize('dtype', [np.int64, np.int32, np.uint8])
def test_bdd_exports_numpy_categories_ids_indices_and_coordinates(tmp_path, dtype):
    path = tmp_path / 'video.json'
    export_bdd(state(dtype(4)), path, 'video')
    frame = json.loads(path.read_text())[0]
    label = frame['labels'][0]
    assert frame['frameIndex'] == frame['index'] == 0
    assert frame['name'] == 'video-0000001.jpg'
    assert type(frame['frameIndex']) is int and type(frame['index']) is int
    assert type(label['category_id']) is int and label['category_id'] == 4
    assert label['category'] == 'bus' and label['id'] == '0'
    assert label['box2d'] == {'x1': 1.125, 'y1': 2.25, 'x2': 8.5, 'y2': 11.75}


def test_bdd_numpy_propagation_rows_remain_omitted(tmp_path):
    path = tmp_path / 'video.json'
    export_bdd(state(np.int64(-1)), path, 'video')
    assert json.loads(path.read_text())[0]['labels'] == []


def test_bdd_numpy_invalid_class_remains_rejected(tmp_path):
    with pytest.raises(ValueError, match='Unknown BDD checkpoint class ID'):
        export_bdd(state(np.int64(8)), tmp_path / 'video.json', 'video')


def test_mot_numpy_fields_preserve_exact_numeric_output(tmp_path):
    path = tmp_path / 'video.txt'
    export_mot(state(np.int64(4)), path)
    assert path.read_text() == '1,73,1.125,2.250,7.375,9.500,0.875000,-1,-1,-1'


def test_normalization_json_boundary_preserves_boxes_and_ids():
    original = json.loads('[{"name":"video-0000001.jpg","frameIndex":0,"labels":[{"id":"73","category":"bus","attributes":{"crowd":true},"box2d":{"x1":1.125,"y1":2.25,"x2":8.5,"y2":11.75}}]}]')
    normalized = normalize_frames(original)
    encoded = json.loads(json.dumps(normalized))
    assert encoded[0]['index'] == encoded[0]['frameIndex'] == 0
    assert encoded[0]['labels'][0]['box2d'] == original[0]['labels'][0]['box2d']
    assert encoded[0]['labels'][0]['id'] == '73'
    assert encoded[0]['labels'][0]['attributes']['Crowd'] is True
    assert 'Crowd' not in original[0]['labels'][0]['attributes']
