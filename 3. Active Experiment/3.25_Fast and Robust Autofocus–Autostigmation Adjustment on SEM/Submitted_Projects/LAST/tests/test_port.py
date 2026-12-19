from last.search_port import SearchPort


def test_saved_score_and_logical_center_do_not_charge_or_relocate():
    acquired = []
    events = []

    def scan(target):
        acquired.append(target)
        return 3.0

    def log(kind, target):
        events.append((kind, target))

    port = SearchPort(scan, 1.0, "history", log, float)
    assert port.value("measure__tenengrad", (0, 0, 0)) == 1.0
    assert port.value("measure__tenengrad", (1, 0, 0)) == 3.0
    port.move((2, 0, 0))
    assert port.value("measure__tenengrad", (1, 0, 0)) == 3.0
    assert events == [("reset_read", (0, 0, 0)), ("saved_score", (1, 0, 0))]
    assert acquired == [(1, 0, 0)]


def test_fresh_arm_reacquires_a_setting_after_reset_read():
    acquired = []

    def scan(target):
        acquired.append(target)
        return 5.0

    port = SearchPort(scan, 1.0, "fresh", lambda *_: None, float)
    assert port.value("measure__tenengrad", (0, 0, 0)) == 1.0
    assert port.value("measure__tenengrad", (0, 0, 0)) == 5.0
    assert acquired == [(0, 0, 0)]
