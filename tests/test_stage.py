import pytest

from data import stage
from data.stage import classify_hr_source

WRIST = {"source_type": "local", "device_type": 10}
COROS = {"source_type": "bluetooth_low_energy", "device_type": 1}
ANT = {"source_type": "antplus", "device_type": "heart_rate"}


@pytest.mark.parametrize(
    ("devices", "has_hr", "expected"),
    [
        ([WRIST], True, "wrist"),
        ([WRIST, COROS], True, "external"),
        ([ANT], True, "external"),
        ([WRIST, COROS], False, "none"),
        ([], True, "unknown"),
    ],
)
def test_classify_hr_source(devices, has_hr, expected):
    assert classify_hr_source(devices, has_hr)[0] == expected


def test_external_sensor_description_names_the_link():
    assert classify_hr_source([COROS], True)[1] == "bluetooth_low_energy:heart_rate"


class _Field:
    def __init__(self, def_num, raw_value):
        self.def_num, self.raw_value = def_num, raw_value


class _Msg:
    def __init__(self, *fields):
        self.fields = list(fields)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [(30, 3.0), (100, 10.0), (10, 1.0), (None, None), (0, None), (255, None)],
)
def test_session_rpe_reads_field_193_as_rpe_times_ten(raw, expected):
    msg = _Msg(_Field(192, 50), _Field(stage.SESSION_WORKOUT_RPE, raw))
    assert stage.session_rpe([msg]) == expected


def test_session_rpe_missing_when_not_rated():
    assert stage.session_rpe([_Msg(_Field(192, 50))]) is None
    assert stage.session_rpe([]) is None
