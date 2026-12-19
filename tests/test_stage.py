import pytest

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
