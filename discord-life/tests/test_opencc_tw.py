"""OpenCC 轉換：繁中裡的「台」「吃」不能讓整句被當成簡體，s2twp 不能把「支持」改成「支援」。"""
from companion.behavior.postprocess import _ToTW, has_simplified
from companion.state.weather import _tw


def conv(t):
    return _ToTW().convert(t)


def test_traditional_with_tai_untouched():
    for t in ["去台北 我支持你", "我吃飯了 支持你", "颱風天 台灣好熱", "人很凶 支持", "唇膏用完了"]:
        assert conv(t) == t


def test_has_simplified_ignores_tw_chars():
    conv("x")   # 初始化
    assert not has_simplified("去台北 我吃飯")
    assert has_simplified("我们去台北")


def test_real_simplified_still_converted_but_keeps_tai_and_zhichi():
    assert conv("后來 我们去台北 支持你") == "後來 我們去台北 支持你"
    assert conv("这个视频") == "這個影片"
    out = conv("我们都支持你 台湾加油")
    assert "支持" in out and "支援" not in out and "臺" not in out and "我們" in out


def test_genuine_zhiyuan_kept():
    assert "支援" in conv("我们需要支援")


def test_place_names():
    assert _tw("台湾") == "台灣"
    assert _tw("东京都") == "東京都"
